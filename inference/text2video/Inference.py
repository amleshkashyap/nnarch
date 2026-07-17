# WARNING: majority of the code and comments are generated via some LLM
# THIS SCRIPT IS NOT TESTED DUE TO xformers
import time

import torch
from diffusers import DiffusionPipeline, DPMSolverMultistepScheduler
from diffusers.utils import export_to_video

# Update as required
MODEL_ID = "C:/Users/amlesh/Downloads/models/text2video/alibaba_text-to-video-ms-1.7b"

class TextToVideoInference:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torchDtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.pipe = DiffusionPipeline.from_pretrained(
            MODEL_ID,
            dtype = self.torchDtype,
            variant = "fp16"
        )
        self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(self.pipe.scheduler.config)

        # Offloads sub-models to 20GB system RAM (Intel Iris pool)
        self.pipe.enable_model_cpu_offload()
        self.pipe.enable_xformers_memory_efficient_attention()
        self.pipe.enable_vae_slicing()

    def generate(self, prompt, name):
        videoFrames = self.pipe(
            prompt,
            num_inference_steps = 25,
            height = 256,
            width = 448
        ).frames

        export_to_video(
            videoFrames,
            output_video_path = name
        )

if __name__ == "__main__":
    PROMPT = "A majestic shot of a futuristic spaceship"
    NAME = "output.mp4"
    inference = TextToVideoInference()
    start = time.perf_counter()
    inference.generate(PROMPT, NAME)
    end = time.perf_counter()
    runtime = end - start
    print(f"Runtime: {runtime:.6f} seconds")