# WARNING: majority of the code and comments are generated via some LLM

import time
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

# Update as required
MODEL_ID = "C:/Users/amlesh/Downloads/models/audio2text/whisper-large-v3-turbo"

class AudioToTextInference:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            MODEL_ID,
            torch_dtype = self.torch_dtype,
            low_cpu_mem_usage = True,
            use_safetensors = True
        )
        self.model.to(self.device)
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.pipeline = None

    def generationPipeline(self):
        if self.pipeline is None:
            self.pipeline = pipeline(
            "automatic-speech-recognition",
            model = self.model,
            tokenizer = self.processor.tokenizer,
            feature_extractor = self.processor.feature_extractor,
            torch_dtype = self.torch_dtype,
            device = self.device,
            return_timestamps=True
        )
        return self.pipeline


if __name__ == "__main__":
    inference = AudioToTextInference()
    generator = inference.generationPipeline()
    start_time = time.perf_counter()
    result = generator("openmindaudio-blues-love-song-midnight-coffee-kinda-love-538463.mp3")
    end_time = time.perf_counter()
    runtime = end_time - start_time
    print(f"Runtime: {runtime:.6f} seconds")
    print(result["text"])
    with open("output.txt", "w") as text_file:
        text_file.write(result["text"])