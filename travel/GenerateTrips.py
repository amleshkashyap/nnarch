# WARNING: majority of the code and comments are generated via some LLM
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL_ID = "C:/Users/amlesh/Downloads/models/text2text/functionary-small-v2.5"
ADAPTER_ID = "final_functionary_aligned/"

class GenerateTrips:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torchDtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)
        self.baseModel = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_ID,
            device_map = self.device,
            torch_dtype = self.torchDtype,
            load_in_4bit = True,
            temperature = 0.1
        )

        # Load the DPO adapters on top of the base model
        self.model = PeftModel.from_pretrained(
            self.baseModel,
            ADAPTER_ID,
            torch_dtype = self.torchDtype,
            load_in_4bit = True,
            temperature = 0.1
        )

    def generateTrips(self, prompt):
        inputs = self.tokenizer(
            prompt,
            return_tensors = "pt"
        ).to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens = 4000
        )

        result = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens = True
        )
        return result

    def generateTripsFromBaseModel(self, prompt):
        inputs = self.tokenizer(
            prompt,
            return_tensors = "pt"
        ).to(self.device)

        outputs = self.baseModel.generate(
            **inputs,
            max_new_tokens = 4000
        )

        result = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens = True
        )
        return result

if __name__ == "__main__":
    # use the same prompt I used for training
    PROMPT = "Generate a high quality trip for Madrid."
    start = time.perf_counter()
    inference = GenerateTrips()
    end = time.perf_counter()
    runtime = end - start
    print(f"Time To Load The Models: {runtime:.6f} seconds")

    start = time.perf_counter()
    result = inference.generateTripsFromBaseModel(PROMPT)
    end = time.perf_counter()
    runtime = end - start
    print(f"Runtime For Base Model: {runtime:.6f} seconds")
    with open("baseoutMadrid.txt", "w") as text_file:
        text_file.write(result)
        text_file.close()

    print("FT MODEL")
    start = time.perf_counter()
    result = inference.generateTrips(PROMPT)
    end = time.perf_counter()
    runtime = end - start
    print(f"Runtime For FT Model: {runtime:.6f} seconds")
    with open("outputMadrid.txt", "w") as text_file:
        text_file.write(result)
        text_file.close()