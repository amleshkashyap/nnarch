# WARNING: majority of the code and comments are generated via some LLM

from transformers import pipeline

# 1. Initialize the pipeline and specify device=0 (which targets your primary GPU)
# Note: For PyTorch backends, the device parameter can also be "cuda:0"
classifier = pipeline(
    "sentiment-analysis",
    model = "distilbert-base-uncased-finetuned-sst-2-english",
    device = 0
)

# 2. Run inference
result = classifier("I love using my GPU for machine learning inference!")

# 3. Print the result (if the script runs without 'CUDA not available' errors, your GPU is active)
print("Inference successful!")
print(result)
