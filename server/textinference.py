import os
import time
import torch
import threading
import re
import uuid
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer

import torch._dynamo
torch._dynamo.config.suppress_errors = True


os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_VERBOSITY"] = "debug"

# Update as required
MODEL_ID = "C:/Users/amlesh/Downloads/models/text2text/qwen-2.5-1.5B/"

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
            torch_dtype = self.torchDtype,
            attn_implementation = "sdpa"
        )

    def simpleInference(self, prompt):
        output = self.generator(prompt, max_new_tokens = 50)
        return output[0]['generated_text']

    def _split_reasoning(self, raw_text: str) -> tuple[str | None, str]:
        """Extracts <think>...</think> blocks if present."""
        match = re.search(r"<think>(.*?)</think>\s*(.*)", raw_text, flags = re.DOTALL)
        if match:
            reasoning = match.group(1).strip()
            content = match.group(2).strip()
            return reasoning, content
        return None, raw_text.strip()

    def apiInference(self, msgs, temperature, maxNewTokens):
        inputs = self.tokenizer.apply_chat_template(
            msgs,
            tokenize = True,
            add_generation_prompt = True,
            return_dict = True,
            return_tensors = "pt"
        ).to(self.device)

        prompt_tokens = inputs["input_ids"].shape[-1]

        output = self.model.generate(
            **inputs,
            temperature = temperature,
            max_new_tokens = maxNewTokens,
            # cache_implementation = "static"
        )

        generated_ids = output[0][prompt_tokens:]
        completion_tokens = len(generated_ids)

        last_token_id = generated_ids[-1].item() if completion_tokens > 0 else None
        eos_ids = self.model.generation_config.eos_token_id
        if isinstance(eos_ids, int):
            eos_ids = [eos_ids]

        if last_token_id in (eos_ids or []):
            finish_reason = "stop"
        elif completion_tokens >= maxNewTokens:
            finish_reason = "length"
        else:
            finish_reason = "stop"

        raw_reply = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        reasoning_content, content = self._split_reasoning(raw_reply)

        message_payload = {
            "role": "assistant",
            "content": content,
        }

        if reasoning_content is not None:
            message_payload["reasoning_content"] = reasoning_content

            # 6. Return OpenAI-compliant response schema
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "qwen2",
            "choices": [
                {
                    "index": 0,
                    "message": message_payload,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }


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
    print(result)
    end = time.perf_counter()
    runtime = end - start
    print(f"Runtime For Simple Generation: {runtime:.6f} seconds")
    with open("outputSimple.txt", "w") as text_file:
        text_file.write(result)

    # API Based Inference
    start = time.perf_counter()
    result = inference.apiBased(PROMPT)
    print(result)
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