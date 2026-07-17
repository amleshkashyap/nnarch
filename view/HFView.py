# WARNING: majority of the code and comments are generated via some LLM

from transformers import AutoModel
import os

# Set the path to the directory containing your safetensors and config.json
model_dir = "C:/Users/amlesh/Downloads/models/text2text/qwen-2.5-1.5B"

# PyCharm will load the model into memory
model = AutoModel.from_pretrained(model_dir)

# Print the model architecture
print(model)

print(model.config)