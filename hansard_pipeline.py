# HANSARD PARLIAMENTARY DEBATE ANNOTATION PIPELINE
"""
This is the comprehensive script, combining all components of the automated 
text annotation pipeline. This module combines multiple classification models
to extract and categorize political statements for Discourse Network Analysis.

The pipeline performs the following operations:
1. Parses raw Hansard text files and extracts speaker-statement pairs
2. Filters for relevant policy statements using SetFit classification
3. Classifies statements by concept, agreement, and right attributes
4. Outputs structured data suitable for DNA

"""

import pandas as pd
import torch
import pickle
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import re
from pathlib import Path
import unicodedata
from setfit import SetFitModel
import numpy as np
from datetime import datetime
import os


# SPEAKER/ORGANIZATION NAME IDENTIFICATION

def is_probable_speaker_line(line: str) -> bool:
    """
    Determines whether a line represents a speaker.
    
    """
    # Exclude lines containing sentence punctuation 
    if re.search(r'[.,:;?!]', line):
        return False
    
    # Exclude excessively long lines 
    if len(line) > 100:
        return False
    
    # Check for proper name pattern: Title-case words
    if re.match(r'^[A-Z][A-Za-z\.]*(?:\s+[A-Z][A-Za-z\'-]+)+', line):
        return True
    
    return False


def normalize_speaker_line(line: str):
    """
    Extracts speaker name and political affiliation from a speaker line.
    
    """
    line = line.strip()
    
    # Extract content within parentheses
    paren_matches = re.findall(r'\(([^)]+)\)', line)
    organization = "unknown"
    
    if paren_matches:
        # Known UK political party abbreviations
        known_parties = ["Lab", "Con", "SNP", "LD", "PC", "Green", "DUP", "SF", "Alliance", "Plaid", "UKIP"]
        
        # Search parenthetical content for party affiliations
        for content in reversed(paren_matches):
            if content in known_parties:
                organization = content
                break
    
    # Extract clean name
    name_only = re.sub(r'\s*\([^)]+\)', '', line).strip()
    
    return name_only, organization


def clean_person(name: str) -> str:
    """
    Cleans extracted person names.

    """
    name = name.strip()
    
    # Validate proper name format (at least two capitalized words)
    if not re.match(r'^[A-Z][a-z]+(\s[A-Z][a-z]+)+', name):
        return None
    
    # Filter out common parliamentary procedure terms
    parliamentary_terms = ["THE BILL", "ORDER", "SECOND"]
    if name.upper() in parliamentary_terms:
        return None
    
    return name


# TEXT PRE-PROCESSING FUNCTIONS

def clean_text(text: str) -> str:
    """
    Standardizes and cleans parliamentary speech text.

    """
    # Normalize Unicode characters
    text = unicodedata.normalize('NFC', text)
    
    # Replace smart quotes and dashes with standard equivalents
    text = text.replace(''', "'").replace(''', "'")
    text = text.replace('–', '-').replace('—', '-').replace('…', '...')
    
    # Remove zero-width characters and other Unicode control characters
    text = re.sub(r'[\u200B-\u200D\uFEFF]', '', text)
    
    # Replace non-ASCII characters with spaces 
    text = re.sub(r'[^\x00-\x7F]+', ' ', text)
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    # Ensure proper spacing after sentence punctuation
    text = re.sub(r'([.!?])([A-Za-z])', r'\1 \2', text)
    
    # Remove parliamentary interruption markers
    text = re.sub(r'\[Interruption.*?\]', '', text, flags=re.IGNORECASE)
    
    # Remove timestamp patterns (HH:MM:SS format)
    text = re.sub(r'\d{1,2}:\d{2}:\d{2}', '', text)
    
    return text


def is_relevant_statement(text: str) -> bool:
    """
    Filters statements to identify substantive policy discourse.
    
    Excludes short fragments, pure questions, and procedural language
    to focus on meaningful political statements suitable for analysis.
    
    """
    text = text.strip()
    words = text.split()
    
    # Exclude very short statements 
    if len(words) < 6:
        return False
    
    # Exclude points of order 
    if text.endswith('?'):
        return False
    
    # Exclude statements beginning with common parliamentary procedure phrases
    procedural_phrases = [
        "will the", "does the", "can the", "shall the",
        "may i", "i must", "i beg", "i rise", "i thank"
    ]
    
    text_lower = text.lower()
    if any(text_lower.startswith(phrase) for phrase in procedural_phrases):
        return False
    
    return True


# HANSARD DOCUMENT PARSER

def parse_hansard(input_txt_path: str):
    """
    Parses raw Hansard text files into structured speaker-statement pairs.
    
    """
    path = Path(input_txt_path)
    
    # Handle potential encoding issues in parliamentary documents
    raw_text = path.read_text(encoding='utf-8')
    raw_bytes = raw_text.encode('latin-1', errors='ignore')
    text = raw_bytes.decode('utf-8', errors='ignore')
    
    def delimiter_sub(match):
        """Insert speaker delimiters for probable speaker lines."""
        line = match.group(1)
        if is_probable_speaker_line(line):
            return f'\n===SPEAKER==={line}\n'
        else:
            return f'\n{line}\n'
    
    # Insert delimiters before probable speaker lines
    text = re.sub(r'\n([A-Z][^\n]{1,100}?)\n', delimiter_sub, text)
    
    # Split text by speaker delimiters
    chunks = text.split('===SPEAKER===')[1:]  # Skip first empty chunk
    
    entries = []
    
    for chunk in chunks:
        lines = chunk.strip().split('\n')
        if not lines:
            continue
        
        # First line is the speaker, remaining lines are their speech
        speaker_line = lines[0].strip()
        speaker_name, organization = normalize_speaker_line(speaker_line)
        speaker_name = clean_person(speaker_name)
        
        if not speaker_name:
            continue
        
        # Combine all speech lines for this speaker
        speech_lines = lines[1:]
        speech = " ".join([line.strip() for line in speech_lines if line.strip()])
        speech = clean_text(speech)
        
        # Apply substantive content filter
        if not is_relevant_statement(speech):
            continue
        
        entries.append({
            "person": speaker_name, 
            "organization": organization, 
            "text": speech
        })
    
    return pd.DataFrame(entries)


# MODEL LOADING AND MANAGEMENT

def load_models():
    """
    Loads all required classification models for the annotation pipeline.
    
    The pipeline uses multiple specialized models:
    - SetFit relevance classifier: Filters policy-relevant statements
    - Concept classifier: Hybrid SetFit+BERT model for concept classification
    - Agreement classifier: Determines stance (support/oppose)
    - Rights classifier: Hybrid SetFit+BERT model for rights categorization

    """
    models = {}
    
    def safe_load_setfit(path, name):
        """Safely load SetFit model with error handling."""
        if path is None or not os.path.exists(path):
            raise FileNotFoundError(f"Model path not found: {path} ({name})")
        print(f"Loading {name} from {path}...")
        return SetFitModel.from_pretrained(path)
    
    # Load relevance filter model
    models['relevance_model'] = safe_load_setfit(
        "setfit_relevance_classifier", 
        "SetFit relevance model"
    )
    
    # Load concept classification model
    concept_path = "concept_classifier"
    if not os.path.exists(concept_path):
        raise FileNotFoundError(f"Concept classifier folder not found: {concept_path}")
    
    print(f"Loading concept classifier from {concept_path}...")
    models['concept_tokenizer'] = AutoTokenizer.from_pretrained(concept_path)
    models['concept_model'] = AutoModelForSequenceClassification.from_pretrained(concept_path)
    
    # Load concept labels mapping
    labels_file = Path(concept_path) / "labels.txt"
    with open(labels_file, "r", encoding="utf-8") as f:
        models['concept_map'] = {
            int(line.split("\t")[0]): line.strip().split("\t")[1] 
            for line in f
        }
    
    # Load agreement classification model
    agreement_path = "agreement_classifier"
    if not os.path.exists(agreement_path):
        raise FileNotFoundError(f"Agreement classifier folder not found: {agreement_path}")
    
    models['agreement_tokenizer'] = AutoTokenizer.from_pretrained(agreement_path)
    models['agreement_model'] = AutoModelForSequenceClassification.from_pretrained(agreement_path)
    models['agreement_map'] = {0: 0, 1: 1}  # Binary agreement classification
    
    # Load hybrid rights classification models
    models['right_setfit'] = safe_load_setfit(
        "right_classifier/setfit_model", 
        "Rights SetFit model"
    )
    
    bert_model_path = "right_classifier/bert_model"
    bert_tokenizer_path = "right_classifier/tokenizer"
    models['right_bert_model'] = AutoModelForSequenceClassification.from_pretrained(
        bert_model_path, local_files_only=True
    )
    models['right_bert_tokenizer'] = AutoTokenizer.from_pretrained(
        bert_tokenizer_path, local_files_only=True
    )
    
    # Load rights label encoder
    label_encoder_file = Path("right_classifier/label_encoder.pkl")
    with open(label_encoder_file, 'rb') as f:
        models['right_label_encoder'] = pickle.load(f)
    
    print("All models loaded successfully!")
    return models


# CLASSIFICATION FUNCTIONS

def classify_text(texts, tokenizer, model, label_map=None):
    """
    Applies classification tasks on text.
    
    """
    encodings = tokenizer(
        texts, 
        truncation=True, 
        padding=True, 
        return_tensors="pt", 
        max_length=256
    )
    
    with torch.no_grad():
        outputs = model(**encodings)
        predictions = torch.argmax(outputs.logits, axis=1).cpu().numpy()
    
    # Apply label mapping if provided
    if label_map:
        predictions = [label_map[i] for i in predictions]
    
    return predictions


def predict_rights_hybrid(texts, models):
    """
    Applies hybrid SetFit+BERT classification for right.
    
    """
    if isinstance(texts, str):
        texts = [texts]
    
    # Get SetFit predictions
    setfit_predictions = models['right_setfit'].predict(texts)
    
    # Get BERT predictions
    encodings = models['right_bert_tokenizer'](
        texts, 
        truncation=True, 
        padding=True, 
        return_tensors="pt", 
        max_length=128
    )
    
    with torch.no_grad():
        outputs = models['right_bert_model'](**encodings)
        bert_predictions = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
    
    # Use BERT prediction when models disagree
    final_predictions = [
        setfit_pred if setfit_pred == bert_pred else bert_pred 
        for setfit_pred, bert_pred in zip(setfit_predictions, bert_predictions)
    ]
    
    final_predictions = np.array(final_predictions)
    
    # Convert numerical predictions back to category labels
    predicted_labels = models['right_label_encoder'].inverse_transform(final_predictions)
    
    return predicted_labels.tolist()


# MAIN ANNOTATION PIPELINE

def annotate_hansard(df, models, document_title, output_csv_path=None):
    """
    Applies the complete annotation pipeline to parsed Hansard data.
    
    """
    print("Applying relevance filter...")
    relevance_predictions = models['relevance_model'].predict(df['text'].tolist())
    df = df[pd.Series(relevance_predictions == 1, index=df.index)].reset_index(drop=True)
    
    if df.empty:
        print("Warning: No relevant statements identified by relevance filter.")
        return df
    
    print(f"Relevance filtering complete: {len(df)} statements retained")
    
    print("Classifying policy concepts...")
    df['concept'] = classify_text(
        df['text'].tolist(), 
        models['concept_tokenizer'], 
        models['concept_model'], 
        models['concept_map']
    )
    
    # Remove statements without valid concept classifications
    df = df[
        df['concept'].notnull() & 
        (df['concept'] != "NULL") & 
        (df['concept'] != "NONE")
    ].reset_index(drop=True)
    
    print(f"Concept classification complete: {len(df)} statements with valid concepts")
    
    print("Classifying agreement stance...")
    df['agreement'] = classify_text(
        df['text'].tolist(), 
        models['agreement_tokenizer'], 
        models['agreement_model'], 
        models['agreement_map']
    )
    
    print("Classifying rights perspectives...")
    df['right'] = predict_rights_hybrid(df['text'].tolist(), models)
    
    # Add document metadata
    df["document_title"] = document_title
    
    # Reorder columns for DNA analysis format
    dna_columns = ["person", "organization", "concept", "agreement", "right", "text", "document_title"]
    df = df[dna_columns]
    
    # Save annotated results
    if output_csv_path is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_csv_path = f"annotated_hansard_{timestamp}.csv"
    
    df.to_csv(output_csv_path, index=False, encoding="utf-8")
    print(f"Annotation complete: {len(df)} statements saved to {output_csv_path}")
    
    return df


# MAIN PIPELINE FUNCTION

def annotate_hansard_with_relevance(input_txt_path, output_csv_path=None, document_title="Hansard_Debate"):
    """
    This is the main function encompassing the pipeline, which may be called upon as a module.
    
    """
    print("Starting Hansard annotation pipeline...")
    print("Stage 1: Parsing document structure...")
    
    df = parse_hansard(input_txt_path)
    
    if df.empty:
        print("Warning: No valid speeches extracted from document.")
        return df
    
    print(f"Document parsing complete: {len(df)} speeches extracted")
    print("Stage 2: Loading classification models...")
    
    models = load_models()
    
    print("Stage 3: Applying annotation pipeline...")
    return annotate_hansard(df, models, document_title, output_csv_path)