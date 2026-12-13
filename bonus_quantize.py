import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = os.environ.get("MODEL_DIR", "models/roberta")
DATA_DIR = os.environ.get("DATA_DIR", "data")
MAX_LEN = 64
BATCH = 32
N_TIMING = 30

torch.set_num_threads(os.cpu_count() or 1)

tok = AutoTokenizer.from_pretrained(MODEL_DIR)
fp32 = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).eval()
int8 = torch.ao.quantization.quantize_dynamic(
    copy.deepcopy(fp32), {torch.nn.Linear}, dtype=torch.qint8
).eval()

test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
y = test["label"].tolist()


def size_mb(model):
    path = "/tmp/_m.pt"
    torch.save(model.state_dict(), path)
    mb = os.path.getsize(path) / 1e6
    os.remove(path)
    return round(mb, 2)


def evaluate(model):
    preds = []
    for i in range(0, len(test), BATCH):
        b = tok(list(test["text"][i:i + BATCH]), return_tensors="pt",
                padding=True, truncation=True, max_length=MAX_LEN)
        with torch.no_grad():
            preds += model(**b).logits.argmax(-1).tolist()
    acc = accuracy_score(y, preds)
    p, r, f1, _ = precision_recall_fscore_support(y, preds, average="macro", zero_division=0)
    return round(acc, 4), round(p, 4), round(r, 4), round(f1, 4)


def latency(model):
    texts = test["text"].tolist()[:N_TIMING]
    with torch.no_grad():
        for t in texts[:2]:
            model(**tok(t, return_tensors="pt", truncation=True, max_length=MAX_LEN))
        t0 = time.time()
        for t in texts:
            model(**tok(t, return_tensors="pt", truncation=True, max_length=MAX_LEN))
    return round((time.time() - t0) / len(texts) * 1000, 2)


rows = []
for name, model in [("roberta fp32", fp32), ("roberta int8", int8)]:
    acc, p, r, f1 = evaluate(model)
    rows.append(dict(model=name, size_mb=size_mb(model), accuracy=acc,
                     precision=p, recall=r, f1_macro=f1,
                     cpu_ms_per_sample=latency(model)))
    print(rows[-1])

print(json.dumps(rows, indent=2))
