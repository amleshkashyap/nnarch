# WARNING: majority of the code and comments are generated via some LLM

import os
import torch
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from transformers import (
    AutoProcessor,
    Blip2Processor,
    Blip2ForConditionalGeneration, LlavaForConditionalGeneration
)
from huggingface_hub import hf_hub_download
import onnxruntime as ort

MODEL_DIR = "C:/Users/amlesh/Downloads/"
JOYCAPTION_MODEL = MODEL_DIR + "llama-joycaption-beta-one-hf-llava"
BLIP_MODEL = "Salesforce/blip2-opt-2.7b"
WD14_MODEL = "SmilingWolf/wd-v1-4-moat-tagger-v2"

class Captioner:
    def __init__(self):
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.torchDtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.joyCaptionProcessor = AutoProcessor.from_pretrained(JOYCAPTION_MODEL)
        self.joyCaptionModel = LlavaForConditionalGeneration.from_pretrained(
            JOYCAPTION_MODEL,
            dtype="bfloat16",
            device_map=0
        )

        self.blipProcessor = Blip2Processor.from_pretrained(BLIP_MODEL)
        self.blipModel = Blip2ForConditionalGeneration.from_pretrained(
            BLIP_MODEL,
            torch_dtype = self.torchDtype
        ).to(self.device)

        self.wd14Model = hf_hub_download(
            repo_id = WD14_MODEL,
            filename = "model.onnx"
        )
        self.wd14Tags = hf_hub_download(
            repo_id = WD14_MODEL,
            filename = "selected_tags.csv"
        )



    def joyCaption(self, inputDir):
        INPUT_DIR = inputDir

        for filename in os.listdir(INPUT_DIR):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                img_path = os.path.join(INPUT_DIR, filename)
                image = Image.open(img_path).convert("RGB")

                # Craft prompt requesting deep descriptive context for SDXL training
                prompt = "Write a descriptive caption for this image, suitable for training a text-to-image AI model."
                messages = [{
                    "role": "user",
                    "content": "<|image|> " + prompt
                }]
                text = self.joyCaptionProcessor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

                inputs = self.joyCaptionProcessor(
                    images = [image],
                    text = text,
                    return_tensors = "pt"
                ).to("cuda", torch.float16)

                # Generate text
                with torch.no_grad():
                    outputs = self.joyCaptionModel.generate(**inputs, max_new_tokens=300)

                caption = self.joyCaptionProcessor.decode(
                    outputs[0],
                    skip_special_tokens=True
                ).strip()

                # Save to a matching .txt file
                txt_path = os.path.splitext(img_path)[0] + ".txt"
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(caption)
                print(f"Written to: {txt_path}")

        print("JoyCaption complete! Every image now has a rich, descriptive .txt file.")


    def blip(self, inputDir):
        INPUT_DIR = inputDir
        for filename in os.listdir(INPUT_DIR):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                img_path = os.path.join(INPUT_DIR, filename)
                image = Image.open(img_path).convert("RGB")

                inputs = self.blipProcessor(
                    images = image,
                    return_tensors = "pt"
                ).to(self.device, self.torchDtype)

                with torch.no_grad():
                    generated_ids = self.blipModel.generate(
                        **inputs,
                        max_new_tokens = 100
                    )

                caption = self.blipProcessor.batch_decode(
                    generated_ids,
                    skip_special_tokens = True
                )[0].strip()

                # Write out to .txt sidecar file
                txt_path = os.path.splitext(img_path)[0] + ".txt"
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(caption)

        print("BLIP-2 processing complete!")

    def wd14(self, inputDir):
        INPUT_DIR = inputDir
        df = pd.read_csv(self.wd14Tags)
        tag_names = df["name"].tolist()

        # 3. Spin up the ONNX execution session
        session = ort.InferenceSession(
            self.wd14Model,
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        )

        for filename in os.listdir(INPUT_DIR):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
                img_path = os.path.join(INPUT_DIR, filename)

                # OpenCV Image Preprocessing (Resize to 448x448 matching WD14 requirements)
                img = cv2.imread(img_path)
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(
                    img,
                    (448, 448),
                    interpolation = cv2.INTER_AREA
                )
                img = img.astype(np.float32)
                img = np.expand_dims(img, axis=0)  # Shape to [1, 448, 448, 3]

                # Run ONNX inference
                input_name = session.get_inputs()[0].name
                probs = session.run(None, {input_name: img})[0][0]

                # Filter tags with greater than 35% probability confidence
                matched_tags = [tag_names[i] for i, score in enumerate(probs) if score > 0.35]

                # Join into a comma-separated format
                caption = ", ".join(matched_tags).replace("_", " ")

                txt_path = os.path.splitext(img_path)[0] + ".txt"
                with open(txt_path, "w", encoding="utf-8") as f:
                    f.write(caption)

        print("WD14 tagging complete! Data parsed cleanly into tags format.")

if __name__ == "__main__":
    inputDir = "C:/Users/amlesh/Documents/ImageGen/HeritageSites/CroppedImages"
    captioner = Captioner()
    captioner.joyCaption(inputDir)