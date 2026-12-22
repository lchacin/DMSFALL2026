!pip install -q pymongo transformers datasets accelerate

import pandas as pd
import numpy as np
from pymongo import MongoClient
from datasets import Dataset
from sklearn.metrics import mean_squared_error, mean_absolute_error
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer
)

# 1. CONFIGURATION
MONGO_URI = "mongodb+srv://GuestUser:nyuguest123@luis-chacin-dms-project.zntanfb.mongodb.net/"
DB_NAME = "MarketSentiment"
COLLECTION_NAME = "financial_tweets_sentiment"

TEXT_FIELD = "tweet"
SCORE_FIELD = "sentiment_score"
MODEL_NAME = "distilbert-base-uncased"
OUTPUT_DIR = "./my_tweet_sentiment_model"

# 2. FETCH DATA FROM MONGODB
print("Connecting to MongoDB...")
client = MongoClient(MONGO_URI)
cursor = client[DB_NAME][COLLECTION_NAME].find(
    {TEXT_FIELD: {"$exists": True}, SCORE_FIELD: {"$exists": True}},
    {"_id": 0, TEXT_FIELD: 1, SCORE_FIELD: 1}
)
df = pd.DataFrame(list(cursor)).dropna()
client.close()

df = df.rename(columns={TEXT_FIELD: "text", SCORE_FIELD: "label"})
df["label"] = df["label"].astype(float)
print(f"Loaded {len(df)} records.")

dataset = Dataset.from_pandas(df, preserve_index=False).train_test_split(test_size=0.2, seed=42)

# 3. TOKENIZATION (max_length=64 is plenty for tweets and doubles speed)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=64)

tokenized_datasets = dataset.map(tokenize_function, batched=True)

# 4. METRICS & MODEL SETUP
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = predictions.squeeze()
    rmse = np.sqrt(mean_squared_error(labels, predictions))
    mae = mean_absolute_error(labels, predictions)
    return {"rmse": rmse, "mae": mae}

model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=1)

training_args = TrainingArguments(
    output_dir="./training_checkpoints",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=32,  # Larger batch size for GPU speed
    per_device_eval_batch_size=32,
    num_train_epochs=3,
    weight_decay=0.01,
    fp16=True,                       # Enables fast mixed-precision on T4 GPU
    load_best_model_at_end=True,
    metric_for_best_model="rmse",
    greater_is_better=False,
    logging_steps=50
)

# 5. TRAIN & SAVE
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    compute_metrics=compute_metrics,
)

trainer.train()
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("Done! Model saved.")
