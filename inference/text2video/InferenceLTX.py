# WARNING: majority of the code and comments are generated via some LLM
# THIS SCRIPT IS NOT TESTED DUE TO xformers
import time
from diffusers import DiffusionPipeline
import torch

# Update as required
MODEL_ID = "Lightricks/LTX-Video"

class TextToVideoInferenceLTX:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torchDtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.pipe = DiffusionPipeline.from_pretrained(
            MODEL_ID,
            dtype = self.torchDtype,
            device_map = self.device,
        )
        self.pipe.to(self.device)

    def generate(self, prompt):
        video = self.pipe(prompt).images[0]


if __name__ == "__main__":
    inference = TextToVideoInferenceLTX()
    prompt = "A man with short gray hair plays a red electric guitar."
    start = time.perf_counter()
    inference.generate(prompt)
    end = time.perf_counter()
    runtime = end - start
    print(f"Runtime: {runtime:.6f} seconds")