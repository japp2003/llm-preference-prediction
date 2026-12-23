"""PRIMER INTENTO (log loss 1.0782): un único resumen de todo el texto. Ver transformer.py.

Se conserva porque diagnostico.py lo usa para explicar por qué aprendía tan poco.

Es autocontenido: se pega entero en una celda.
  MODE="train"   necesita internet (descarga el modelo) y guarda modelo/
  MODE="predict" sin internet; usa modelo/ y escribe submission.csv
"""
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

MODE = "train"
SMOKE = True  # prueba rápida con 400 filas; poner False para entrenar de verdad
BASE_MODEL = "microsoft/deberta-v3-base"
MAX_LEN = 1024
BATCH = 4
ACCUM = 4  # equivale a un batch de 16 sin más memoria
EPOCHS = 1
LR = 2e-5
SEED = 42

TARGETS = ["winner_model_a", "winner_model_b", "winner_tie"]
SWAP = [1, 0, 2]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def find(name: str) -> Path:
    for root in (Path("/kaggle/input"), Path("data")):
        hits = sorted(root.rglob(name)) if root.exists() else []
        if hits:
            return hits[0]
    raise SystemExit(f"No encuentro {name}")


def join_turns(value: str) -> str:
    return "\n".join(turn for turn in json.loads(value) if turn)


def load(name: str) -> pd.DataFrame:
    df = pd.read_csv(find(name))
    for col in ("prompt", "response_a", "response_b"):
        df[col] = df[col].map(join_turns)
    return df


def tokenize(tok, df: pd.DataFrame) -> list:
    """[CLS] pregunta [SEP] A [SEP] B [SEP].

    Cada parte tiene su cupo (1/5, 2/5, 2/5) para que una respuesta A muy larga
    no deje fuera a la B. Lo que no usa una parte se reparte entre las otras.
    """
    cols = [
        tok(df[c].tolist(), add_special_tokens=False, truncation=True, max_length=MAX_LEN)["input_ids"]
        for c in ("prompt", "response_a", "response_b")
    ]
    rows = []
    for p, a, b in zip(*cols):
        room = MAX_LEN - 4
        p = p[: max(room // 5, room - len(a) - len(b))]
        rest = room - len(p)
        keep_a = max(rest // 2, rest - len(b))
        a = a[:keep_a]
        b = b[: rest - len(a)]
        rows.append((p, a, b))
    return rows


def assemble(tok, p, a, b) -> list:
    sep = [tok.sep_token_id]
    return [tok.cls_token_id] + p + sep + a + sep + b + sep


def loader(tok, rows, labels=None, train=False, swapped=False):
    def collate(idx):
        seqs, ys = [], []
        for i in idx:
            p, a, b = rows[i]
            flip = swapped or (train and random.random() < 0.5)
            if flip:
                a, b = b, a
            seqs.append(assemble(tok, p, a, b))
            if labels is not None:
                ys.append(SWAP[labels[i]] if flip else labels[i])
        batch = tok.pad({"input_ids": seqs}, return_tensors="pt")
        return batch, torch.tensor(ys) if labels is not None else None

    return DataLoader(range(len(rows)), batch_size=BATCH, shuffle=train, collate_fn=collate)


@torch.no_grad()
def predict(model, tok, rows) -> np.ndarray:
    """Media de los dos órdenes (A, B) y (B, A)."""
    model.eval()
    passes = []
    for swapped in (False, True):
        out = []
        for batch, _ in loader(tok, rows, swapped=swapped):
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                logits = model(**batch.to(DEVICE)).logits
            out.append(logits.float().softmax(-1).cpu().numpy())
        passes.append(np.concatenate(out))
    return (passes[0] + passes[1][:, SWAP]) / 2


def train():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    df = load("train.csv")
    y = df[TARGETS].to_numpy().argmax(axis=1)
    # La misma partición agrupada por pregunta que la primera del modelo base.
    tr, va = next(GroupKFold(n_splits=5).split(df, y, groups=df["prompt"]))
    if SMOKE:
        tr, va = tr[:320], va[:80]

    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=3).float().to(DEVICE)
    model.gradient_checkpointing_enable()  # sin esto no cabe en una T4
    train_rows = tokenize(tok, df.iloc[tr])
    valid_rows = tokenize(tok, df.iloc[va])

    batches = loader(tok, train_rows, y[tr], train=True)
    steps = (len(batches) * EPOCHS + ACCUM - 1) // ACCUM
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")

    for epoch in range(EPOCHS):
        model.train()
        start, total = time.time(), 0.0
        for i, (batch, labels) in enumerate(batches, 1):
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                logits = model(**batch.to(DEVICE)).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), labels.to(DEVICE))
            scaler.scale(loss / ACCUM).backward()
            total += loss.item()
            if i % ACCUM == 0 or i == len(batches):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
            if i % 200 == 0 or i == 20:
                left = (time.time() - start) / i * (len(batches) - i) / 60
                print(f"época {epoch + 1} paso {i}/{len(batches)} loss {total / i:.4f} quedan ~{left:.0f} min", flush=True)

        score = log_loss(y[va], predict(model, tok, valid_rows), labels=[0, 1, 2])
        print(f"época {epoch + 1}: log loss de validación {score:.4f}", flush=True)
        model.save_pretrained("modelo")
        tok.save_pretrained("modelo")


def submit():
    path = find("modelo/config.json").parent
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).float().to(DEVICE)
    test = load("test.csv")
    submission = pd.DataFrame(predict(model, tok, tokenize(tok, test)), columns=TARGETS)
    submission.insert(0, "id", test["id"])
    submission.to_csv("submission.csv", index=False)


if __name__ == "__main__":
    train() if MODE == "train" else submit()
