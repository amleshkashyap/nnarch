# WARNING: majority of the code and comments are generated via some LLM

import torch
from safetensors.torch import load_file

# Define path to your .safetensors file
model_path = "C:/Users/amlesh/Downloads/models/ComfyUI/pruned-emaonly-fp16-v1-5.safetensors"

# Load the tensors into a dictionary
tensors = load_file(model_path)

# View all the tensor keys (names of layers/weights)
print("--- Tensor Keys ---")
for key in tensors.keys():
    print(key)

# View the shape and data of a specific tensor
# Replace 'your_tensor_key_here' with an actual key from your printed list
sample_key = list(tensors.keys())[0]
print(f"\n--- Details for {sample_key} ---")
print("Shape:", tensors[sample_key].shape)
print("Data Type:", tensors[sample_key].dtype)
print("First 5 values:\n", tensors[sample_key][:5])
with open("pruned_sdxl_weights.txt", "w") as file:
    file.write(str(tensors))