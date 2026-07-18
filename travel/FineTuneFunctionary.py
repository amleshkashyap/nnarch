import os
import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, BitsAndBytesConfig
from trl import DPOTrainer, DPOConfig

MODEL_ID = "C:/Users/amlesh/Downloads/models/text2text/functionary-small-v2.5"

class FineTuneFunctionary:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.loraConfig = None
        self.trainingArgs = None
        self.dpoTrainer = None
        self.trainDataset = None

    def prepareAll(self):
        self.prepareModelAndTokenizer()
        self.prepareLoraConfig()
        self.prepareTrainingArgs()

    def getModel(self):
        return self.model

    def getTokenizer(self):
        return self.tokenizer

    def getDpoTrainer(self):
        return self.dpoTrainer

    # ==========================================
    # 1. DATA PREPARATION & FORMATTING
    # ==========================================
    def loadAndFormatData(self, inputDir):
        formattedData = {
            "prompt": [],
            "chosen": [],
            "rejected": []
        }

        filenames = set(os.listdir(inputDir))
        genericPrompt = "Generate a high quality response based on target guidelines."
        for filename in filenames:
            if filename.lower().endswith(('.txt')):
                negativeBlogPath = filename.split('.txt')[0] + 'Neg.txt'
                if negativeBlogPath not in filenames:
                    continue
                negativeBlogPath = os.path.join(inputDir, negativeBlogPath)
                blogPath = os.path.join(inputDir, filename)
                try:
                    with open(blogPath, "r", encoding = "utf-8") as f:
                        content = f.read().strip()
                        f.close()
                    with open(negativeBlogPath, "r", encoding = "utf-8") as f:
                        negativeContent = f.read().strip()
                    formattedData["prompt"].append(genericPrompt)
                    formattedData["chosen"].append(content)
                    formattedData["rejected"].append(negativeContent)
                except Exception as e:
                    print(f"Exception: {e}")
                    continue

        # Constructing a Hugging Face Dataset
        dataset = Dataset.from_dict(formattedData)
        return dataset

    def prepareModelAndTokenizer(self):
        # ==========================================
        # 2. MODEL & TOKENIZER INITIALIZATION
        # ==========================================
        # Load tokenizer with remote code allowed for Functionary
        self.tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            trust_remote_code = True
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token

        # Quantization configuration for consumer GPUs (QLoRA)
        self.bnbConfig = BitsAndBytesConfig(
            load_in_4bit = True,
            bnb_4bit_quant_type = "nf4",
            bnb_4bit_compute_dtype = torch.bfloat16,
            bnb_4bit_use_double_quant = True
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            quantization_config = self.bnbConfig,
            device_map = "auto",
            trust_remote_code = True
        )
        self.model = prepare_model_for_kbit_training(self.model)

    def prepareLoraConfig(self):
        # ==========================================
        # 3. PEFT (LoRA) CONFIGURATION
        # ==========================================
        self.loraConfig = LoraConfig(
            r = 16,
            lora_alpha = 32,
            target_modules = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout = 0.05,
            bias = "none",
            task_type = "CAUSAL_LM"
        )

    def prepareTrainingArgs(self):
        # ==========================================
        # 4. TRAINING ARGUMENTS & DPO RUNNER
        # ==========================================
        self.trainingArgs = DPOConfig(
            output_dir = "./functionary_dpo_output",
            per_device_train_batch_size = 2,
            gradient_accumulation_steps = 4,
            learning_rate = 5e-5,
            logging_steps = 10,
            num_train_epochs = 3,
            beta = 0.1,
            bf16 = True,  # Set to False and use fp16=True if your GPU doesn't support bfloat16
            optim = "paged_adamw_8bit",
            remove_unused_columns = False,
            save_strategy = "epoch",
            max_prompt_length = 512,
            max_length = 1024
        )

    def prepareTrainer(self, dataset):
        # Initialize data (Replace with load_and_format_data('your_file.csv'))
        self.trainDataset = dataset

        self.dpoTrainer = DPOTrainer(
            model = self.model,
            args = self.trainingArgs,
            train_dataset = self.trainDataset,
            peft_config = self.loraConfig,
        )


if __name__ == "__main__":
    fineTune = FineTuneFunctionary()
    fineTune.prepareAll()

    tokenizer = fineTune.getTokenizer()
    model = fineTune.getModel()
    dataset = fineTune.loadAndFormatData('samples/')
    fineTune.prepareTrainer(dataset)
    trainer = fineTune.getDpoTrainer()
    trainer.train()

    # Save final aligned weights
    trainer.model.save_pretrained("./final_functionary_aligned")
    tokenizer.save_pretrained("./final_functionary_aligned")
    print("Fine-tuning completed successfully!")