"""Fine-tuning de DeBERTa-v3. Se ejecuta en un notebook de Kaggle con GPU.

Lee la pregunta y las dos respuestas juntas, hace un resumen de cada respuesta y
la capa final los compara (con un único resumen casi no aprendía quién gana).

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
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

MODE = "train"
SMOKE = True  # prueba rápida con 400 filas; poner False para entrenar de verdad
BASE_MODEL = "microsoft/deberta-v3-base"
MAX_LEN = 1024
GPUS = max(1, torch.cuda.device_count())
BATCH = 4 * GPUS
ACCUM = 16 // BATCH  # equivale a un batch de 16 sin más memoria
EPOCHS = 1
LR = 2e-5
HEAD_LR = 4e-4  # la capa final empieza de cero y necesita aprender más rápido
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


def log_lengths(df: pd.DataFrame) -> np.ndarray:
    """Longitud original: el texto puede llegar recortado al modelo."""
    return np.log1p(np.column_stack([df[c].str.len() for c in ("response_a", "response_b")]))


def make_batch(tok, rows, lens, idx, flips):
    """flips indica en qué filas se intercambian A y B."""
    seqs, segs, sizes = [], [], []
    for i, flip in zip(idx, flips):
        p, a, b = rows[i]
        la, lb = lens[i]
        if flip:
            a, b, la, lb = b, a, lb, la
        seqs.append(assemble(tok, p, a, b))
        # 1 = respuesta A, 2 = respuesta B, 0 = pregunta y separadores
        segs.append([0] * (len(p) + 2) + [1] * len(a) + [0] + [2] * len(b) + [0])
        sizes.append([la, lb])
    width = max(map(len, seqs))
    ids = torch.tensor([s + [tok.pad_token_id] * (width - len(s)) for s in seqs])
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs])
    seg = torch.tensor([s + [0] * (width - len(s)) for s in segs])
    return [x.to(DEVICE) for x in (ids, mask, seg, torch.tensor(sizes, dtype=torch.float32))]


class Comparer(nn.Module):
    def __init__(self, body):
        super().__init__()
        self.body = body
        size = body.config.hidden_size
        self.head = nn.Sequential(nn.Linear(size * 4 + 3, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 3))

    def forward(self, ids, mask, seg, lens):
        hidden = self.body(input_ids=ids, attention_mask=mask).last_hidden_state.float()

        def mean(k):
            m = (seg == k).unsqueeze(-1).float()
            return (hidden * m).sum(1) / m.sum(1).clamp(min=1)

        a, b = mean(1), mean(2)
        diff = lens[:, 0] - lens[:, 1]
        sizes = torch.stack([diff, diff.abs(), lens.sum(1) / 10], 1)
        return self.head(torch.cat([a, b, a - b, a * b, sizes], 1))


@torch.no_grad()
def predict(model, tok, rows, lens) -> np.ndarray:
    """Media de los dos órdenes (A, B) y (B, A)."""
    model.eval()
    # De corto a largo, para no rellenar textos cortos hasta el tamaño de uno largo.
    order = np.argsort([sum(map(len, r)) for r in rows])
    size = 8 * GPUS
    probs = np.zeros((2, len(rows), 3))
    for k, flip in enumerate((False, True)):
        for s in range(0, len(rows), size):
            idx = order[s : s + size]
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                logits = model(*make_batch(tok, rows, lens, idx, [flip] * len(idx)))
            probs[k, idx] = logits.double().softmax(-1).cpu().numpy()
    return (probs[0] + probs[1][:, SWAP]) / 2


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
    model = Comparer(AutoModel.from_pretrained(BASE_MODEL).float()).to(DEVICE)
    model.body.gradient_checkpointing_enable()  # sin esto no cabe en una T4
    parallel = nn.DataParallel(model) if GPUS > 1 else model
    rows, lens, target = tokenize(tok, df.iloc[tr]), log_lengths(df.iloc[tr]), y[tr]

    batches = (len(rows) + BATCH - 1) // BATCH
    steps = (batches * EPOCHS + ACCUM - 1) // ACCUM
    opt = torch.optim.AdamW(
        [{"params": model.body.parameters(), "lr": LR}, {"params": model.head.parameters(), "lr": HEAD_LR}],
        weight_decay=0.01,
    )
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")

    for epoch in range(EPOCHS):
        parallel.train()
        order = np.random.permutation(len(rows))
        start, losses = time.time(), []
        for i in range(1, batches + 1):
            idx = order[(i - 1) * BATCH : i * BATCH]
            flips = np.random.random(len(idx)) < 0.5
            labels = torch.tensor([SWAP[target[j]] if f else int(target[j]) for j, f in zip(idx, flips)])
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                logits = parallel(*make_batch(tok, rows, lens, idx, flips))
            loss = nn.functional.cross_entropy(logits.float(), labels.to(DEVICE))
            scaler.scale(loss / ACCUM).backward()
            losses.append(loss.item())
            if i % ACCUM == 0 or i == batches:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
            if i % 200 == 0 or i == 20:
                left = (time.time() - start) / i * (batches - i) / 60
                # Media de los últimos 200 pasos: así se ve si sigue bajando.
                print(f"época {epoch + 1} paso {i}/{batches} loss {np.mean(losses[-200:]):.4f} quedan ~{left:.0f} min", flush=True)

        # Se guarda antes de validar, para no perder el modelo si algo falla después.
        Path("modelo").mkdir(exist_ok=True)
        model.body.config.save_pretrained("modelo")
        tok.save_pretrained("modelo")
        torch.save(model.state_dict(), "modelo/pesos.pt")
        pred = predict(parallel, tok, tokenize(tok, df.iloc[va]), log_lengths(df.iloc[va]))
        np.savez("validacion.npz", id=df["id"].to_numpy()[va], y=y[va], pred=pred)
        print(f"época {epoch + 1}: log loss de validación {log_loss(y[va], pred, labels=[0, 1, 2]):.4f}", flush=True)


def submit():
    local = Path("modelo")
    path = local if (local / "config.json").exists() else find("modelo/config.json").parent
    tok = AutoTokenizer.from_pretrained(path)
    model = Comparer(AutoModel.from_config(AutoConfig.from_pretrained(path)).float())
    model.load_state_dict(torch.load(path / "pesos.pt", map_location="cpu"))
    model.to(DEVICE)
    parallel = nn.DataParallel(model) if GPUS > 1 else model
    test = load("test.csv")
    submission = pd.DataFrame(predict(parallel, tok, tokenize(tok, test), log_lengths(test)), columns=TARGETS)
    submission.insert(0, "id", test["id"])
    submission.to_csv("submission.csv", index=False)
    print(submission.head(), flush=True)


if __name__ == "__main__":
    if MODE == "train":
        train()
    if MODE == "predict" or SMOKE:
        submit()  # en la prueba rápida comprueba también guardar, cargar y predecir
