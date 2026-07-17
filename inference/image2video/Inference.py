# WARNING: majority of the code and comments are generated via some LLM
# THIS SCRIPT IS NOT TESTED DUE TO xformers

import torch
from diffusers import StableVideoDiffusionPipeline
from diffusers.utils import load_image, export_to_video

# Update as required
MODEL_ID = "C:/Users/amlesh/Downloads/models/image2video/stable-video-diffusion-img2vid-xt"

class ImageToVideoInference:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.pipe = StableVideoDiffusionPipeline.from_pretrained(
            MODEL_ID,
            dtype = self.torch_dtype,
            variant = "fp16",
        )
        self.pipe.to(self.device)

    def generateVideo(self, image):
        image = image.resize((1024, 576))
        # Generate the video frames
        generator = torch.manual_seed(42)
        frames = self.pipe(
            image,
            decode_chunk_size = 8,
            generator = generator,
            motion_bucket_id = 127,
            fps = 6,
            num_frames = 25
        ).frames[0]

        export_to_video(
            frames,
            "generated_video.mp4",
            fps = 6
        )

if __name__ == "__main__":
    image = load_image("https://huggingface.co")
    inference = ImageToVideoInference()
    inference.generateVideo(image)