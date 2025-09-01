# HYBRID SETFIT + BERT RIGHTS CLASSIFIER WITH AUGMENTATION
"""
Training script for right attribute classification. Built using SetFit and
distillBERT models. Includes data augmentation for rare classes and soft class 
weighting to handle imbalanced classes.
"""

import pandas as pd
import numpy as np
from datasets import Dataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import random
import pickle

from setfit import SetFitModel, SetFitTrainer
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from torch.nn import CrossEntropyLoss

# DATA LOADING AND AUGMENTATION

df = pd.read_csv("training_data_ORIG.csv")
df = df.dropna(subset=["text", "right"]).reset_index(drop=True)

def augment_samples(df, target_class, n_new=30):
    """Generate synthetic samples for underrepresented classes."""
    base_texts = df[df['right'] == target_class]['text'].tolist()
    if not base_texts:
        return pd.DataFrame(columns=df.columns)

    augmented = []
    for i in range(n_new):
        text = random.choice(base_texts)
        # Basic paraphrasing for augmentation
        text_aug = text.replace("workers", "employees") \
                       .replace("rights", "entitlements") \
                       .replace("law", "legislation")
        augmented.append({
            "text": text_aug,
            "right": target_class
        })
    return pd.DataFrame(augmented)

# Add synthetic examples for minority classes
df_equal_aug = augment_samples(df, "EQUAL", n_new=40)
df_security_aug = augment_samples(df, "SECURITY", n_new=40)

df = pd.concat([df, df_equal_aug, df_security_aug], ignore_index=True)

# TRAIN/TEST SPLIT AND LABEL ENCODING

train_texts, val_texts, train_labels, val_labels = train_test_split(
    df["text"], df["right"], test_size=0.2, stratify=df["right"], random_state=42
)

# Create HuggingFace datasets
train_ds = Dataset.from_pandas(pd.DataFrame({"text": train_texts, "label": train_labels}))
val_ds   = Dataset.from_pandas(pd.DataFrame({"text": val_texts, "label": val_labels}))

# Encode string labels to integers
label_encoder = LabelEncoder()
label_encoder.fit(df["right"])
labels_list = list(label_encoder.classes_)

train_ds = train_ds.map(lambda e: {"label": label_encoder.transform([e["label"]])[0]})
val_ds   = val_ds.map(lambda e: {"label": label_encoder.transform([e["label"]])[0]})

# SETFIT MODEL TRAINING

setfit_model = SetFitModel.from_pretrained("sentence-transformers/paraphrase-MiniLM-L6-v2")
trainer = SetFitTrainer(
    model=setfit_model,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    metric="f1_macro"
)
trainer.train()

# BERT MODEL TRAINING WITH WEIGHTED LOSS

tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=128)

train_ds_tok = train_ds.map(tokenize_function, batched=True)
val_ds_tok   = val_ds.map(tokenize_function, batched=True)

train_ds_tok.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
val_ds_tok.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

bert_model = AutoModelForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=len(labels_list),
    id2label={i: label for i, label in enumerate(labels_list)},
    label2id={label: i for i, label in enumerate(labels_list)}
)

# Calculate soft class weights to handle imbalance
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_labels),
    y=train_labels
)
class_weights = np.sqrt(class_weights)  # Soften the weighting
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float)

class WeightedTrainer(Trainer):
    """Custom trainer with weighted cross-entropy loss."""
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        loss_fct = CrossEntropyLoss(weight=class_weights_tensor.to(logits.device))
        loss = loss_fct(logits.view(-1, len(labels_list)), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    save_strategy="no",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=50,
    use_cpu=True
)

bert_trainer = WeightedTrainer(
    model=bert_model,
    args=training_args,
    train_dataset=train_ds_tok,
    eval_dataset=val_ds_tok,
    tokenizer=tokenizer
)
bert_trainer.train()

# HYBRID ENSEMBLE PREDICTIONS

# Get SetFit predictions
setfit_preds = trainer.model.predict(val_texts.tolist())

# Get BERT predictions
bert_preds_raw = bert_trainer.predict(val_ds_tok)
bert_preds = np.argmax(bert_preds_raw.predictions, axis=1)

# Ensemble strategy: agree -> keep, disagree -> use BERT
final_preds = []
for s, b in zip(setfit_preds, bert_preds):
    final_preds.append(s if s == b else b)
final_preds = np.array(final_preds)

# CONVERT PREDICTIONS TO STRING LABELS

def map_to_labels(preds):
    """Convert numeric predictions back to string labels."""
    mapped = []
    for p in preds:
        if isinstance(p, int) or isinstance(p, np.integer):
            mapped.append(label_encoder.inverse_transform([p])[0])
        else:
            mapped.append(str(p))
    return mapped

final_preds_str = map_to_labels(final_preds)
val_labels_str  = map_to_labels(val_labels)

# EVALUATION AND VISUALIZATION

all_labels = list(label_encoder.classes_)

# Normalized confusion matrix
cm = confusion_matrix(val_labels_str, final_preds_str, labels=all_labels)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
cm_norm = np.nan_to_num(cm_norm)

plt.figure(figsize=(10, 8))
sns.heatmap(cm_norm, annot=True, fmt=".2f", xticklabels=all_labels, yticklabels=all_labels, cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Normalized Confusion Matrix (Hybrid SetFit + BERT)")
plt.show()

# Classification report
print("Classification Report (Hybrid SetFit + BERT)")
print(classification_report(
    val_labels_str,
    final_preds_str,
    labels=all_labels,
    target_names=all_labels,
    zero_division=0
))

# SAVE TRAINED MODELS AND COMPONENTS

setfit_model.save_pretrained("right_classifier/setfit_model")
bert_model.save_pretrained("right_classifier/bert_model") 
tokenizer.save_pretrained("right_classifier/tokenizer")

# Save label encoder and class weights
with open("right_classifier/label_encoder.pkl", 'wb') as f:
    pickle.dump(label_encoder, f)
torch.save(class_weights_tensor, "right_classifier/class_weights.pt")

print("Right classifier models saved!")