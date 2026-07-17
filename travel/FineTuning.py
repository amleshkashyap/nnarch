# WARNING: majority of the code and comments are generated via some LLM

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)

DEFAULT_MODEL = "C:/Users/amlesh/Downloads/models/text2text/flan-t5-large"

class FineTuning:
    def __init__(self, modelPath = DEFAULT_MODEL, labels = 2, dataset = None):
        self.modelPath = modelPath
        self.labels = labels
        self.tokenizer = AutoTokenizer.from_pretrained(modelPath)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.modelPath,
            num_labels = self.labels
        )
        self.dataset = dataset
        self.tokenizedDatasets = None
        self.trainingArgs = None
        self.trainer = None
        pass

    def getDataset(self):
        if self.dataset is None:
            # 1. Load your custom data (e.g., CSV file with "text" and "label" columns)
            self.dataset = load_dataset(
                "csv",
                data_files = {
                    "train": "train.csv",
                    "test": "test.csv"
                }
            )
        return self.dataset

    def tokenizeFunction(self, examples):
        return self.tokenizer(
            examples["text"],
            padding = "max_length",
            truncation = True
        )

    def getTokenizedDataset(self):
        if self.tokenizedDatasets is None:
            if self.dataset is None:
                self.getDataset()
            self.tokenizedDatasets = self.dataset.map(
                self.tokenizeFunction,
                batched = True
            )
        return self.tokenizedDatasets

    def buildTrainingArgs(self):
        if self.trainingArgs is None:
            self.trainingArgs = TrainingArguments(
                output_dir = "./results",
                evaluation_strategy = "epoch",
                learning_rate = 2e-5,
                per_device_train_batch_size = 8,
                num_train_epochs = 3,
            )
        return self.trainingArgs

    def buildTrainer(self):
        if self.trainer is None:
            if self.trainingArgs is None:
                self.buildTrainingArgs()
            if self.tokenizedDatasets is None:
                self.getTokenizedDataset()

            self.trainer = Trainer(
                model = self.model,
                args = self.trainingArgs,
                train_dataset = self.tokenizedDatasets["train"],
                eval_dataset = self.tokenizedDatasets["test"],
            )
        return self.trainer

if __name__ == "__main__":
    ft = FineTuning()
    trainer = ft.buildTrainer()
    trainer.train()
