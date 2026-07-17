# WARNING: majority of the code and comments are generated via some LLM

import time
import torch
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration

# Update as required
MODEL_ID = "C:/Users/amlesh/Downloads/models/image2text/llama-joycaption-beta-one-hf-llava"

class ImageToTextInference:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torchDtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.processor = AutoProcessor.from_pretrained(MODEL_ID)
        self.llava_model = LlavaForConditionalGeneration.from_pretrained(
            MODEL_ID,
            torch_dtype = "bfloat16",
            device_map = 0
        )
        self.llava_model.eval()

    def generateCaption(self, image, prompt):
        with torch.no_grad():
            image = Image.open(image)
            messages = [
                {
                    "role": "system",
                    "content": "You are a helpful image captioner.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ]

            # WARNING: HF's handling of chat's on Llava models is very fragile.  This specific combination of processor.apply_chat_template(), and processor() works
            # but if using other combinations always inspect the final input_ids to ensure they are correct.  Often times you will end up with multiple <bos> tokens
            # if not careful, which can make the model perform poorly.
            convo_string = self.processor.apply_chat_template(
                messages,
                tokenize = False,
                add_generation_prompt = True
            )
            assert isinstance(convo_string, str)

            # Process the inputs
            inputs = self.processor(
                text = [convo_string],
                images = [image],
                return_tensors = "pt"
            ).to(self.device)
            inputs['pixel_values'] = inputs['pixel_values'].to(torch.bfloat16)

            # Generate the captions
            generate_ids = self.llava_model.generate(
                **inputs,
                max_new_tokens = 512,
                do_sample = True,
                suppress_tokens = None,
                use_cache = True,
                temperature = 0.6,
                top_k = None,
                top_p = 0.9,
            )[0]

            # Trim off the prompt
            generate_ids = generate_ids[inputs['input_ids'].shape[1]:]

            # Decode the caption
            caption = self.processor.tokenizer.decode(
                generate_ids,
                skip_special_tokens = True,
                clean_up_tokenization_spaces = False
            )
            caption = caption.strip()
            return caption

if __name__ == "__main__":
    IMAGE_PATH = "batmobile.png"
    PROMPT = "Write a long descriptive caption for this image in a formal tone."
    inference = ImageToTextInference()
    start_time = time.perf_counter()
    result = inference.generateCaption(IMAGE_PATH, PROMPT)
    end_time = time.perf_counter()
    runtime = end_time - start_time
    print(f"Runtime: {runtime:.6f} seconds")
    with open("output.txt", "w") as text_file:
        text_file.write(result)