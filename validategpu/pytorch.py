# WARNING: majority of the code and comments are generated via some LLM

import torch
# 1. Verify if PyTorch can see the GPU
gpu_available = torch.cuda.is_available()
print(f"Is GPU available? {gpu_available}")

if gpu_available:
    # 2. Get GPU name and target the device
    count = 0
    while count < 200:
        device_name = torch.cuda.get_device_name(0)
        print(f"Using GPU: {device_name}")
        device = torch.device("cuda")

        # 3. Create tensors and push them to GPU
        a = torch.randn(5000, 5000, device=device)
        b = torch.randn(5000, 5000, device=device)

        # 4. Perform matrix multiplication
        c = torch.matmul(a, b)

        # 5. Verify the device of the result
        print(f"Result is on device: {c.device}")
        count = count + 1
else:
    print("GPU is not accessible. Running on CPU.")
