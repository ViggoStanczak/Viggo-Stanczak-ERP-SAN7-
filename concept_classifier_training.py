# HYBRID SETFIT + WEIGHTED DISTILBERT RELEVANCE AND CONCEPT CLASSIFIER
"""
Training script for hybrid classification pipeline with two-stage approach:
1. SetFit relevance classifier
2. Weighted DistilBERT concept classifier

Features class balancing, filler filtering, and weighted loss for handling
class imbalance.
"""

import os
import random
import pandas as pd
import numpy as np
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_recall_fscore_support
from sklearn.utils import resample
import torch
import matplotlib.pyplot as plt
import seaborn as sns
import re

from setfit import SetFitModel, SetFitTrainer
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

# HELPER FUNCTIONS

def is_filler(text: str) -> bool:
    """Identifies procedural parliamentary language for filtering."""
    text = text.strip().lower()
    filler_patterns = [
        r"^will the (hon|member).*give way\??$",
        r"^point of order",
        r"^the question is that",
        r"^thank you mr speaker",
        r"^i thank the (hon|member)"
    ]
    return any(re.match(p, text) for p in filler_patterns)

def simple_augment(text):
    """Basic text augmentation by swapping word positions."""
    words = text.split()
    if len(words) > 3:
        idx = random.sample(range(len(words)), k=2)
        words[idx[0]], words[idx[1]] = words[idx[1]], words[idx[0]]
    return " ".join(words)

# LOAD AND PREPARE TRAINING DATA

CSV_PATH = "training_data.csv"
df = pd.read_csv(CSV_PATH)
df = df[['text', 'concept']].dropna()
df['text'] = df['text'].astype(str).str.strip()
df['concept'] = df['concept'].astype(str).str.strip().str.upper()

# Create relevance labels for SetFit training
df['is_relevant'] = df['concept'].apply(lambda x: 0 if x == "NOT_RELEVANT" else 1)

# TRAIN SETFIT RELEVANCE CLASSIFIER

train_sf, test_sf = train_test_split(df[['text','is_relevant']], test_size=0.2, random_state=42)

train_ds_sf = Dataset.from_pandas(train_sf.rename(columns={'text':'text','is_relevant':'label'}))
test_ds_sf  = Dataset.from_pandas(test_sf.rename(columns={'text':'text','is_relevant':'label'}))

setfit_model = SetFitModel.from_pretrained("sentence-transformers/paraphrase-MiniLM-L6-v2")

sf_trainer = SetFitTrainer(
    model=setfit_model,
    train_dataset=train_ds_sf,
    eval_dataset=test_ds_sf,
    metric="accuracy",
    batch_size=16,
    num_iterations=30,
    num_epochs=4
)

print("Training SetFit relevance classifier...")
sf_trainer.train()
print("SetFit metrics:", sf_trainer.evaluate())

# Save SetFit model
sf_model_dir = "setfit_relevance_classifier"
os.makedirs(sf_model_dir, exist_ok=True)
setfit_model.save_pretrained(sf_model_dir)

# FILTER RELEVANT DATA AND REMOVE FILLER

relevance_preds = setfit_model.predict(df['text'].tolist())
df['is_relevant_pred'] = relevance_preds
relevant_df = df[df['is_relevant_pred'] == 1].copy()
relevant_df = relevant_df[~relevant_df['text'].apply(is_filler)].reset_index(drop=True)
print(f"Kept {len(relevant_df)} relevant statements after filtering filler.")

# STRATIFIED SPLIT TO PRESERVE ALL CLASSES

train_df, test_df = [], []
for lab in relevant_df['concept'].unique():
    subset = relevant_df[relevant_df['concept'] == lab]
    if len(subset) <= 1:
        train_df.append(subset)
    else:
        tr, te = train_test_split(subset, test_size=0.2, random_state=42, shuffle=True)
        train_df.append(tr)
        test_df.append(te)

train_df = pd.concat(train_df).reset_index(drop=True)
test_df = pd.concat(test_df).reset_index(drop=True)

# CLASS BALANCING WITH AUGMENTATION

MIN_PER_CLASS = 25
balanced_list = []

for lab, grp in train_df.groupby("concept"):
    if len(grp) < MIN_PER_CLASS:
        # Oversample minority classes
        up = resample(grp, replace=True, n_samples=MIN_PER_CLASS, random_state=42)
        up_aug = up.copy()
        up_aug["text"] = up_aug["text"].apply(simple_augment)
        balanced_list.append(pd.concat([up, up_aug]))
    else:
        balanced_list.append(grp)

train_df_bal = pd.concat(balanced_list).sample(frac=1, random_state=42).reset_index(drop=True)

# PREPARE LABELS AND TOKENIZATION

label_list = sorted(pd.concat([train_df_bal['concept'], test_df['concept']]).unique())
label2id = {lab: i for i, lab in enumerate(label_list)}
id2label = {i: lab for lab, i in label2id.items()}

train_df_bal["labels"] = train_df_bal["concept"].map(label2id)
test_df["labels"] = test_df["concept"].map(label2id)

BASE_MODEL = "distilbert-base-uncased"
MAX_LEN = 180
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)

def tokenize(batch):
    return tokenizer(batch['text'], truncation=True, padding="max_length", max_length=MAX_LEN)

train_ds = Dataset.from_pandas(train_df_bal[["text","labels"]]).map(tokenize, batched=True, remove_columns=["text"])
test_ds  = Dataset.from_pandas(test_df[["text","labels"]]).map(tokenize, batched=True, remove_columns=["text"])
train_ds.set_format(type="torch", columns=["input_ids","attention_mask","labels"])
test_ds.set_format(type="torch", columns=["input_ids","attention_mask","labels"])

# CALCULATE CLASS WEIGHTS FOR LOSS FUNCTION

num_labels = len(label_list)
train_labels_np = np.array(train_df_bal["labels"])
counts = np.bincount(train_labels_np, minlength=num_labels)
weights_np = len(train_labels_np) / (num_labels * np.clip(counts, 1, None))
class_weights = torch.tensor(weights_np, dtype=torch.float)

# Load base model
model = AutoModelForSequenceClassification.from_pretrained(
    BASE_MODEL,
    num_labels=num_labels,
    id2label=id2label,
    label2id=label2id,
)

# CUSTOM TRAINER WITH WEIGHTED LOSS

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights.to(logits.device))
        loss = loss_fct(logits, labels)
        return (loss, outputs) if return_outputs else loss

# TRAINING CONFIGURATION

training_args = TrainingArguments(
    output_dir="./concept_bert_results",
    learning_rate=3e-5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    num_train_epochs=6,
    gradient_accumulation_steps=2,
    weight_decay=0.01,
    logging_dir="./logs",
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    report_to="none",
    use_cpu=True
)

def compute_metrics(p):
    """Calculate evaluation metrics."""
    preds = np.argmax(p.predictions, axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        p.label_ids, preds, average="macro", zero_division=0
    )
    acc = accuracy_score(p.label_ids, preds)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# TRAIN AND EVALUATE MODEL

print("Training Weighted DistilBERT concept classifier...")
trainer.train()
eval_out = trainer.evaluate()
print("Eval metrics:", eval_out)

# GENERATE EVALUATION REPORTS

predictions = trainer.predict(test_ds)
y_true = predictions.label_ids
y_pred = np.argmax(predictions.predictions, axis=1)

print("\nClassification Report:\n")
print(classification_report(
    y_true, y_pred, target_names=label_list, zero_division=0
))

# Confusion matrix visualization
cm = confusion_matrix(y_true, y_pred, labels=list(range(num_labels)))
plt.figure(figsize=(12,10))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=label_list, yticklabels=label_list)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Concept Classifier - Confusion Matrix")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# Normalized confusion matrix
cm_norm = confusion_matrix(y_true, y_pred, labels=list(range(num_labels)), normalize="true")
plt.figure(figsize=(12,10))
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Reds", xticklabels=label_list, yticklabels=label_list)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Concept Classifier - Normalized Confusion Matrix")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.show()

# SAVE TRAINED MODELS

# Save BERT concept classifier
bert_model_dir = "concept_classifier"
os.makedirs(bert_model_dir, exist_ok=True)
model.save_pretrained(bert_model_dir)
tokenizer.save_pretrained(bert_model_dir)

# Save label mapping
with open(os.path.join(bert_model_dir,"labels.txt"), "w", encoding="utf-8") as f:
    for i in range(num_labels):
        f.write(f"{i}\t{id2label[i]}\n")

print(f"SetFit relevance classifier saved to: {sf_model_dir}")
print(f"BERT concept classifier saved to: {bert_model_dir}")
print("Both models training completed successfully!")