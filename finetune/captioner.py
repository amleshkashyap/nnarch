# WARNING: majority of the code and comments are generated via some LLM

import os
import torch
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForVision2Seq,
    Blip2Processor,
    Blip2ForConditionalGeneration, LlavaForConditionalGeneration
)
from huggingface_hub import hf_hub_download
import onnxruntime as ort

MODEL_DIR = "C:/Users/amlesh/Downloads"


def joyCaption(inputDir):
    # 1. Setup paths
    INPUT_DIR = inputDir
    # MODEL_ID = "fancyfeast/joy-caption-alpha-two"  # Current state-of-the-art JoyCaption model
    MODEL_ID = MODEL_DIR + "/llama-joycaption-beta-one-hf-llava/"

    # 2. Load model and processor on GPU
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    llava_model = LlavaForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype="bfloat16",
        device_map=0
    )
    # model = AutoModelForVision2Seq.from_pretrained(
    #     MODEL_ID,
    #     torch_dtype=torch.float16
    # ).to("cuda")

    # 3. Process the dataset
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
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

            inputs = processor(
                images = [image],
                text = text,
                return_tensors = "pt"
            ).to("cuda", torch.float16)

            # Generate text
            with torch.no_grad():
                outputs = llava_model.generate(**inputs, max_new_tokens=300)

            caption = processor.decode(
                outputs[0],
                skip_special_tokens=True
            ).strip()

            # Save to a matching .txt file
            txt_path = os.path.splitext(img_path)[0] + ".txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(caption)
            print(f"Written to: {txt_path}")

    print("JoyCaption complete! Every image now has a rich, descriptive .txt file.")


def blip(inputDir):

    # 1. Setup paths
    INPUT_DIR = inputDir
    MODEL_ID = "Salesforce/blip2-opt-2.7b"

    # 2. Load processor and opt-in to FP16 to save memory
    processor = Blip2Processor.from_pretrained(MODEL_ID)
    model = Blip2ForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16
    ).to("cuda")

    # 3. Process loop
    for filename in os.listdir(INPUT_DIR):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
            img_path = os.path.join(INPUT_DIR, filename)
            image = Image.open(img_path).convert("RGB")

            # Generate caption natively without an explicit prompt
            inputs = processor(
                images = image,
                return_tensors = "pt"
            ).to("cuda", torch.float16)

            with torch.no_grad():
                generated_ids = model.generate(**inputs, max_new_tokens=100)

            caption = processor.batch_decode(
                generated_ids,
                skip_special_tokens = True
            )[0].strip()

            # Write out to .txt sidecar file
            txt_path = os.path.splitext(img_path)[0] + ".txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(caption)

    print("BLIP-2 processing complete!")

def wd14(inputDir):
    # 1. Setup paths & fetch the model/tags from Hugging Face
    INPUT_DIR = inputDir
    MODEL_ID = "SmilingWolf/wd-v1-4-moat-tagger-v2"
    model_path = hf_hub_download(
        repo_id = MODEL_ID,
        filename="model.onnx"
    )
    tags_path = hf_hub_download(
        repo_id = MODEL_ID,
        filename="selected_tags.csv"
    )

    # 2. Load the CSV tag index
    df = pd.read_csv(tags_path)
    tag_names = df["name"].tolist()

    # 3. Spin up the ONNX execution session
    session = ort.InferenceSession(
        model_path,
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    )

    for filename in os.listdir(INPUT_DIR):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
            img_path = os.path.join(INPUT_DIR, filename)

            # OpenCV Image Preprocessing (Resize to 448x448 matching WD14 requirements)
            img = cv2.imread(img_path)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (448, 448), interpolation=cv2.INTER_AREA)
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
    joyCaption(inputDir)