"""

This module implements a BERT-based binary classification model to detect agreement
stance.

"""

import pandas as pd
import numpy as np
import torch
import evaluate
from sklearn.model_selection import train_test_split
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments
)


class TextDataset(torch.utils.data.Dataset):
    """Custom dataset class for tokenized text data."""
    
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels
    
    def __len__(self):
        return len(self.labels)
    
    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item


def load_and_prepare_data(filepath, test_size=0.2, random_state=42):
    """
    Load dataset and split into training and testing sets.
 
    """
    df = pd.read_csv(filepath)
    
    # Extract text and labels
    X = df['text'].tolist()
    y = df['agreement'].tolist()
    
    # Stratified split to maintain class balance
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def create_datasets(X_train, X_test, y_train, y_test, model_name, max_length=256):
    """
    Tokenize text data and create PyTorch datasets.
    
    """
    # Initialize tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Tokenize datasets
    train_encodings = tokenizer(
        X_train, 
        truncation=True, 
        padding=True, 
        max_length=max_length
    )
    test_encodings = tokenizer(
        X_test, 
        truncation=True, 
        padding=True, 
        max_length=max_length
    )
    
    # Create PyTorch datasets
    train_dataset = TextDataset(train_encodings, y_train)
    test_dataset = TextDataset(test_encodings, y_test)
    
    return train_dataset, test_dataset, tokenizer


def setup_metrics():
    """Initialize evaluation metrics for model performance assessment."""
    return {
        'accuracy': evaluate.load("accuracy"),
        'f1': evaluate.load("f1"),
        'precision': evaluate.load("precision"),
        'recall': evaluate.load("recall")
    }


def compute_metrics(eval_pred):
    """
    Compute evaluation metrics for model predictions.
    
    """
    metrics = setup_metrics()
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    
    return {
        "accuracy": metrics['accuracy'].compute(predictions=predictions, references=labels)["accuracy"],
        "f1": metrics['f1'].compute(predictions=predictions, references=labels)["f1"],
        "precision": metrics['precision'].compute(predictions=predictions, references=labels)["precision"],
        "recall": metrics['recall'].compute(predictions=predictions, references=labels)["recall"]
    }


def setup_training_arguments(output_dir="./results", num_epochs=3, batch_size=16):
    """
    Configure training parameters for the model.
    
    """
    return TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_steps=50,
        weight_decay=0.01,
        logging_dir="./logs",
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=3e-5,
        report_to="none",
        use_cpu=True,
    )


def main():
    """Main execution function for training the text classification model."""
    
    # Configuration
    MODEL_NAME = "bert-base-uncased"
    DATA_FILE = "training_data.csv"
    OUTPUT_DIR = "agreement_model"
    
    # Step 1: Load training data from CSV file
    print("Loading training data from CSV...")
    df = pd.read_csv(DATA_FILE)
    print(f"Dataset loaded: {len(df)} total samples")
    print(f"Columns: {list(df.columns)}")
    
    # Step 2: Prepare and split data
    print("Preparing and splitting dataset...")
    X_train, X_test, y_train, y_test = load_and_prepare_data(DATA_FILE)
    print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")
    
    # Step 3: Create datasets
    print("Creating tokenized datasets...")
    train_dataset, test_dataset, tokenizer = create_datasets(
        X_train, X_test, y_train, y_test, MODEL_NAME
    )
    
    # Step 4: Load pre-trained model
    print("Loading pre-trained model...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    
    # Step 5: Setup training configuration
    training_args = setup_training_arguments()
    
    # Step 6: Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics
    )
    
    # Step 7: Train model
    print("Starting model training...")
    trainer.train()
    
    # Step 8: Evaluate model
    print("Evaluating model performance...")
    results = trainer.evaluate()
    print("Evaluation Results:")
    for metric, value in results.items():
        print(f"  {metric}: {value:.4f}")
    
    # Step 9: Save model and tokenizer
    print(f"Saving model to {OUTPUT_DIR}...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Training completed successfully!")


if __name__ == "__main__":
    main()