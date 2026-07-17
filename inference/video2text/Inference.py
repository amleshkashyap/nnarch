# WARNING: majority of the code and comments are generated via some LLM
# THIS IS NOT FULLY TESTED

import time
import torch
from transformers import LlavaNextVideoProcessor, LlavaNextVideoForConditionalGeneration
from decord import VideoReader, cpu

# Update as required
MODEL_ID = "C:/Users/amlesh/Downloads/models/video2text/LLaVA-NeXT-Video-7B"

class VideoToTextInference:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torchDtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.processor = LlavaNextVideoProcessor.from_pretrained(MODEL_ID)
        self.model = LlavaNextVideoForConditionalGeneration.from_pretrained(
            MODEL_ID,
            dtype = self.torchDtype,
            device_map = self.device
        )

    def generateCaption(self, videoPath, prompt):
        vr = VideoReader(
            videoPath,
            num_threads = 1
        )
        total_frames = len(vr)

        # The model works best with a fixed number of frames (e.g., 8, 16, or 32)
        numFramesToSample = 32
        indices = [int(i * total_frames / numFramesToSample) for i in range(numFramesToSample)]
        frames = vr.get_batch(indices).asnumpy()

        # 3. Define your prompt and format with chat template
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "video"},
                    {"type": "text", "text": prompt}
                ],
            }
        ]

        convo = self.processor.apply_chat_template(
            conversation,
            add_generation_prompt = True
        )

        # 4. Process inputs and generate text
        inputs = self.processor(
            text = convo,
            videos = list(frames),
            return_tensors = "pt",
            padding = True
        ).to(self.device)

        output = self.model.generate(
            **inputs,
            max_new_tokens = 100
        )
        response = self.processor.decode(
            output[0][inputs.input_ids.shape[1]:],
            skip_special_tokens = True
        )

        print("Generated Description:")
        print(response)
        return response

if __name__ == "__main__":
    VIDEO = "ORL_to_Tampa__one_minute.mpeg"
    PROMPT = "Describe the actions taking place in this video in detail."
    inference = VideoToTextInference()
    startTime = time.perf_counter()
    result = inference.generateCaption(VIDEO, PROMPT)
    endTime = time.perf_counter()
    runtime = endTime - startTime
    print(f"Runtime: {runtime:.6f} seconds")
    with open("output.txt", "w") as text_file:
        text_file.write(result)