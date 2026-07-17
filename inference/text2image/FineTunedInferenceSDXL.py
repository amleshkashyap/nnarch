# WARNING: majority of the code and comments are generated via some LLM
# THIS IS NOT FULLY TESTED

import time
import torch
from diffusers import StableDiffusionXLPipeline

# Update as required
MODEL_ID = "C:/Users/amlesh/Downloads/models/sdxl"

class TextToImageInferenceFineTunedSDXL:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torchDtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype = self.torchDtype,
            variant = "fp16"
        ).to(self.device)

        # 2. Load your newly trained LoRA weights
        self.pipe.load_lora_weights(
            "sdxl_lora_output",
            weight_name = "pytorch_lora_weights.safetensors"
        )

    def generate(self, prompt):
        image = self.pipe(prompt).images[0]
        image.save("batmobile.png")


if __name__ == "__main__":
    inference = TextToImageInferenceFineTunedSDXL()
    PROMPT = "A professional photograph of a flying batmobil in the style of highly detailed cyberpunk"
    start = time.perf_counter()
    inference.generate(PROMPT)
    end = time.perf_counter()
    runtime = end - start
    print(f"Runtime For Summarization: {runtime:.6f} seconds")