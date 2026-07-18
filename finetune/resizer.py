# WARNING: majority of the code and comments are generated via some LLM

import os
from PIL import Image

def resizeAndCrop(inputDir, outputDir, targetSize, sampler):
    for filename in os.listdir(inputDir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.webp')):
            img = Image.open(os.path.join(inputDir, filename))
            width, height = img.size

            # Calculate a center-focal square crop without stretching
            minDim = min(width, height)
            left = (width - minDim) / 2
            top = (height - minDim) / 2
            right = (width + minDim) / 2
            bottom = (height + minDim) / 2

            # Crop and resize
            imgCropped = img.crop((left, top, right, bottom))
            if sampler == "lanczos":
                imgSampler = Image.Resampling.LANCZOS
            else:
                imgSampler = Image.Resampling.BICUBIC
            img_resized = imgCropped.resize((targetSize, targetSize), imgSampler)

            img_resized.save(os.path.join(outputDir, filename))
            print(f"Saved to: {outputDir}/{filename}")
    print("Done! All images cropped.")

if __name__ == "__main__":
    inputDir = "C:/Users/amlesh/Documents/ImageGen/HeritageSites/AllImages"
    outputDir = "C:/Users/amlesh/Documents/ImageGen/HeritageSites/CroppedImages"
    os.makedirs(
        outputDir,
        exist_ok = True
    )
    resizeAndCrop(
        inputDir,
        outputDir,
        1024,
        'lanczos'
    )