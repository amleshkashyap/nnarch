import os
import threading

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from textinference import TextToTextInference

COLLECTION = os.getenv("COLLECTION", "governance-documents")
lock = threading.RLock()
app = FastAPI(
    title = "Local Model Server",
    version = "1.0.0"
)

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    temperature: float
    max_tokens: int
    top_p: float
    stream: bool

inference = TextToTextInference()
@app.get("/health")
def health():
    return {
        "ok": True,
        "collection": COLLECTION,
    }

@app.post("/chat/completions")
def chat(req: ChatRequest):
    messages = req.messages
    temp = req.temperature
    if not temp:
        temp = 0
    max_tokens = req.max_tokens
    if not max_tokens:
        max_tokens = 1000

    response = inference.apiInference(
        messages,
        temp,
        max_tokens
    )
    return response