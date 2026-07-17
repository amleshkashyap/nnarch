# WARNING: majority of the code and comments are generated via some LLM

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

# 1. Load your custom data (e.g., CSV file with "text" and "label" columns)
dataset = load_dataset("csv", data_files={"train": "train.csv", "test": "test.csv"})

# 2. Convert text to numbers using a pre-trained model's tokenizer
model_name = "distilbert/distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True)

tokenized_datasets = dataset.map(tokenize_function, batched=True)

# 3. Load the model for classification
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

# 4. Set the rules for training
training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=8,
    num_train_epochs=3,
)

# 5. Start the training loop
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
)

trainer.train()
