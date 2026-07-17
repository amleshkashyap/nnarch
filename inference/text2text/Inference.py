# WARNING: majority of the code and comments are generated via some LLM

import os
import time
import torch
import threading
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "debug"

# Update as required
MODEL_ID = "C:/Users/amlesh/Downloads/models/text2text/qwen-2.5-1.5B"

class TextToTextInference:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torchDtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.generator = pipeline(
            task = "text-generation",
            model = MODEL_ID,
            tokenizer = MODEL_ID, # usually included in the same folder
            device_map = self.device           # automatically utilizes local GPU if available
        )
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            device_map = self.device,
            torch_dtype = self.torchDtype
        )

    def simpleInference(self, prompt):
        output = self.generator(prompt, max_new_tokens=50)
        return output[0]['generated_text']

    def apiBased(self, prompt):
        inputs = self.tokenizer(
            prompt,
            return_tensors = "pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens = 10000
            )

        # Decode response
        response = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens = True
        )
        return response

    def streamingBased(self, prompt):
        inputs = self.tokenizer(
            prompt,
            return_tensors = "pt"
        ).to(self.device)

        # skip_prompt=True prevents the initial user prompt from printing out in the stream
        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt = True,
            skip_special_tokens = True
        )

        generation_kwargs = dict(
            **inputs,
            streamer = streamer,
            max_new_tokens = 15000,
            do_sample = True,
            temperature = 0.3
        )

        # Threading is required so the streamer loop can consume tokens simultaneously
        thread = threading.Thread(
            target = self.model.generate,
            kwargs = generation_kwargs
        )
        fullResult = ""
        thread.start()

        print(f"Prompt: {prompt}\n\nResponse: ", end="")
        for new_text in streamer:
            print(
                new_text,
                end = "",
                flush = True
            )
            fullResult += new_text

        thread.join()
        print("\n")
        return fullResult


if __name__ == "__main__":
    inference = TextToTextInference()

    # Simple Inference
    PROMPT = "Explain quantum computing in one simple sentence."
    start = time.perf_counter()
    result = inference.simpleInference(PROMPT)
    end = time.perf_counter()
    runtime = end - start
    print(f"Runtime For Simple Generation: {runtime:.6f} seconds")
    with open("outputSimple.txt", "w") as text_file:
        text_file.write(result)

    # API Based Inference
    start = time.perf_counter()
    result = inference.apiBased(PROMPT)
    end = time.perf_counter()
    runtime = end - start
    print(f"Runtime For API Based Generation: {runtime:.6f} seconds")
    with open("outputApi.txt", "w") as text_file:
        text_file.write(result)

    # Stream Outputs
    start = time.perf_counter()
    result = inference.streamingBased(PROMPT)
    end = time.perf_counter()
    runtime = end - start
    print(f"Runtime For Streaming Based Generation: {runtime:.6f} seconds")
    with open("outputStreaming.txt", "w") as text_file:
        text_file.write(result)