import os
import time
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODELS_DIR = os.environ.get("MODELS_DIR", "models")
AVAILABLE = ["roberta", "bert", "distilbert", "electra", "minilm"]
FALLBACK_LABELS = ["World", "Sports", "Business", "Sci/Tech"]

app = FastAPI(title="DSC311 News Topic Classifier", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_cache = {}


def load_model(name):
    if name in _cache:
        return _cache[name]
    path = os.path.join(MODELS_DIR, name)
    if not os.path.isdir(path):
        raise HTTPException(status_code=400, detail="model folder not found: " + path)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path)
    model.eval()
    _cache[name] = (tok, model)
    return _cache[name]


@app.on_event("startup")
def _preload():
    try:
        load_model("roberta")
    except Exception as e:
        print("preload skipped:", e)
        
def labels_of(model):
    id2label = getattr(model.config, "id2label", None)
    if id2label and len(id2label) == 4:
        return [id2label[i] for i in range(4)]
    return FALLBACK_LABELS


class PredictRequest(BaseModel):
    text: str
    model_name: str = "roberta"


class PredictResponse(BaseModel):
    model: str
    label: str
    confidence: float
    latency_ms: float


@app.get("/")
def index():
    here = os.path.dirname(os.path.abspath(__file__))
    return FileResponse(os.path.join(here, "index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "models": AVAILABLE, "loaded": sorted(_cache.keys())}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if req.model_name not in AVAILABLE:
        raise HTTPException(
            status_code=400,
            detail="unknown model_name, choose one of " + str(AVAILABLE),
        )
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="text is empty")
    tok, model = load_model(req.model_name)
    t0 = time.time()
    with torch.no_grad():
        batch = tok(req.text, return_tensors="pt", truncation=True, max_length=64)
        probs = torch.softmax(model(**batch).logits, dim=-1)[0]
    latency_ms = (time.time() - t0) * 1000
    idx = int(probs.argmax())
    return PredictResponse(
        model=req.model_name,
        label=labels_of(model)[idx],
        confidence=round(float(probs[idx]), 4),
        latency_ms=round(latency_ms, 2),
    )
