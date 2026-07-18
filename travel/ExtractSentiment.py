# WARNING: majority of the code and comments are generated via some LLM

import os
import time

import torch
from transformers import AutoModelForSequenceClassification
from transformers import AutoTokenizer, AutoConfig, pipeline
import numpy as np
from scipy.special import softmax

SENTIMENT_MODEL = "C:/Users/amlesh/Downloads/models/text2text/twitter-xlm-roberta-base-sentiment"
SENTIMENT_MODEL = "C:/Users/amlesh/Downloads/models/text2text/deberta-v3-large-sentiment"

class ExtractSentiment:
    def __init__(self, device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(SENTIMENT_MODEL)
        self.config = AutoConfig.from_pretrained(SENTIMENT_MODEL)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            SENTIMENT_MODEL,
            device_map = "auto",
            torch_dtype = torch.bfloat16,
            load_in_4bit = True
        ).to(device)
        self.sentimentAnalyzer = pipeline(
            "sentiment-analysis",
            model = self.model,
            tokenizer = self.tokenizer,
            max_length = 512,
            truncation = True
        )
        self.debertaSentimentClassifier = pipeline(
            "text-classification",
            model = SENTIMENT_MODEL
        )

    # Preprocess text (username and link placeholders)
    def preprocess(self, text):
        new_text = []
        for t in text.split(" "):
            t = '@user' if t.startswith('@') and len(t) > 1 else t
            t = 'http' if t.startswith('http') else t
            new_text.append(t)
        return " ".join(new_text)

    def analyze(self, content):
        return self.sentimentAnalyzer(content)

    def deepAnalyze(self, content):
        encodedInput = self.tokenizer(
            content,
            max_length = 512,
            truncation = True,
            return_tensors = 'pt'
        ).to(self.device)
        output = self.model(**encodedInput)
        scores = output[0][0].float().detach().cpu().numpy()
        scores = softmax(scores)
        return self.getSentimentScores(scores)

    def getSentimentScores(self, scores):
        ranking = np.argsort(scores)
        ranking = ranking[::-1]
        response = {}
        for i in range(scores.shape[0]):
            l = self.config.id2label[ranking[i]]
            s = scores[ranking[i]]
            # print(f"{i + 1}) {l} {np.round(float(s), 4)}")
            response[l] = np.round(float(s), 4)
        return response

    def debertaClassifier(self, content):
        return self.debertaSentimentClassifier(content)

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = ExtractSentiment(device)
    for filename in os.listdir("samples"):
        if filename.lower().endswith(('.txt')):
            txtPath = os.path.join("samples", filename)
            text = ""
            try:
                with open(txtPath, "r", encoding="utf-8") as f:
                    text = f.read()
                    f.close()
                text = extractor.preprocess(text)
                start = time.perf_counter()
                # print(extractor.analyze(text))
                end = time.perf_counter()
                runtime = end - start
                print(f"{txtPath}: Analysis Runtime: {runtime:.6f} seconds")
                start = time.perf_counter()
                # print(extractor.deepAnalyze(text))
                print(extractor.debertaSentimentClassifier(text))
                end = time.perf_counter()
                runtime = end - start
                print(f"{txtPath}: Deep Analysis Runtime: {runtime:.6f} seconds")
            except Exception as e:
                print(f"{txtPath}: Exception: {e}")