import time, json, random, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
SEED = 42
random.seed(SEED); np.random.seed(SEED)
LABELS = ["billing", "bug", "how-to"]
df = pd.read_csv("messages.csv")
train, test = train_test_split(df, test_size=0.2, stratify=df.label, random_state=SEED)
challenge = pd.read_csv("data/challenge.csv")

def evaluate(name, predict_fn, cost_per_call=0.0, cost_fn=None, reset=None):
    predict_fn(test.text.iloc[0])                      # warm-up, not timed
    if reset: reset()                                  # empty caches so every test item is paid for
    start_cost = cost_fn() if cost_fn else 0.0
    preds, lat = [], []
    for text in test.text:
        t = time.perf_counter(); preds.append(predict_fn(text)); lat.append((time.perf_counter()-t)*1000)
    per_call = (cost_fn()-start_cost)/len(test) if cost_fn else cost_per_call
    ch = [predict_fn(t) for t in challenge.text]
    return {"model": name,
        "accuracy": round(accuracy_score(test.label, preds), 4),
        "macro_f1": round(f1_score(test.label, preds, average="macro"), 4),
        "ms_per_item": round(float(np.mean(lat)), 4), "p95_ms": round(float(np.percentile(lat, 95)), 4),
        "usd_per_1k": round(per_call*1000, 4),
        "challenge_accuracy": round(accuracy_score(challenge.label, ch), 4),
        "challenge_f1": round(f1_score(challenge.label, ch, average="macro"), 4),
        "cm": confusion_matrix(test.label, preds, labels=LABELS).tolist(),
        "challenge_cm": confusion_matrix(challenge.label, ch, labels=LABELS).tolist(),
        "errors": [[x, y, p] for x, y, p in zip(test.text, test.label, preds) if y != p][:6]}
