# WARNING: majority of the code and comments are generated via some LLM
import time
import torch
from diffusers import StableDiffusionXLPipeline

# Update as required
MODEL_ID = "C:/Users/amlesh/Downloads/models/sdxl"

class TextToImageInference:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torchDtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            MODEL_ID,
            torch_dtype = self.torchDtype,
            variant = "fp16"
        ).to(self.device)

    def generate(self, prompt, name):
        image = self.pipe(prompt).images[0]
        image.save(name)

if __name__ == "__main__":
    inference = TextToImageInference()
    PROMPT = "A professional photograph of a flying batmobil in the style of highly detailed cyberpunk"
    NAME = "batmobile.png"
    start = time.perf_counter()
    inference.generate(PROMPT, NAME)
    end = time.perf_counter()
    runtime = end - start
    print(f"Runtime For Summarization: {runtime:.6f} seconds")