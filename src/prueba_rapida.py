"""Prueba de minutos para descartar ideas antes de gastar horas de GPU.

Modelo pequeño, 512 tokens y pocos datos: solo sirve para ver diferencias grandes.

Uso (junto a transformer.py): python prueba_rapida.py actual segmentos
  actual      un único resumen de todo el texto (como el primer entrenamiento)
  segmentos   un resumen por respuesta, y la capa final los compara
  segmentos+  lo mismo, más la longitud de cada respuesta
"""
import random
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import transformer as t

t.MAX_LEN = 512
MODEL = "microsoft/deberta-v3-small"
N_TRAIN, N_VALID, BATCH = 8000, 2000, 16
LR, HEAD_LR = 2e-5, 4e-4


class Single(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=3).float()

    def forward(self, ids, mask, seg, lens):
        return self.body(input_ids=ids, attention_mask=mask).logits


class Segments(nn.Module):
    def __init__(self, use_lengths):
        super().__init__()
        self.use_lengths = use_lengths
        self.body = AutoModel.from_pretrained(MODEL).float()
        size = self.body.config.hidden_size
        self.head = nn.Sequential(nn.Linear(size * 4 + 3 * use_lengths, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 3))

    def forward(self, ids, mask, seg, lens):
        hidden = self.body(input_ids=ids, attention_mask=mask).last_hidden_state.float()

        def mean(k):
            m = (seg == k).unsqueeze(-1).float()
            return (hidden * m).sum(1) / m.sum(1).clamp(min=1)

        a, b = mean(1), mean(2)
        parts = [a, b, a - b, a * b]
        if self.use_lengths:
            parts.append(torch.stack([lens[:, 0] - lens[:, 1], (lens[:, 0] - lens[:, 1]).abs(), lens.sum(1) / 10], 1))
        return self.head(torch.cat(parts, 1))


def make_batch(tok, rows, lens, idx, flips):
    seqs, segs, ls = [], [], []
    for i, flip in zip(idx, flips):
        p, a, b = rows[i]
        la, lb = lens[i]
        if flip:
            a, b, la, lb = b, a, lb, la
        seqs.append(t.assemble(tok, p, a, b))
        # 1 = respuesta A, 2 = respuesta B, 0 = pregunta y separadores
        segs.append([0] * (len(p) + 2) + [1] * len(a) + [0] + [2] * len(b) + [0])
        ls.append([la, lb])
    width = max(map(len, seqs))
    ids = torch.tensor([s + [tok.pad_token_id] * (width - len(s)) for s in seqs])
    mask = torch.tensor([[1] * len(s) + [0] * (width - len(s)) for s in seqs])
    seg = torch.tensor([s + [0] * (width - len(s)) for s in segs])
    return [x.to(t.DEVICE) for x in (ids, mask, seg, torch.tensor(ls, dtype=torch.float32))]


@torch.no_grad()
def predict(model, tok, rows, lens):
    model.eval()
    passes = []
    for flip in (False, True):
        out = []
        for s in range(0, len(rows), 32):
            idx = range(s, min(s + 32, len(rows)))
            with torch.autocast(t.DEVICE):
                out.append(model(*make_batch(tok, rows, lens, idx, [flip] * len(idx))).float().softmax(-1).cpu().numpy())
        passes.append(np.concatenate(out))
    return (passes[0] + passes[1][:, t.SWAP]) / 2


def report(name, y, pred):
    decided = y != 2
    hit = np.mean((pred[decided, 0] > pred[decided, 1]) == (y[decided] == 0))
    print(f"[{name}] RESULTADO log loss {log_loss(y, pred, labels=[0, 1, 2]):.4f} acierta ganador {hit:.1%}", flush=True)


def run(name, tok, train, valid):
    random.seed(t.SEED)
    np.random.seed(t.SEED)
    torch.manual_seed(t.SEED)
    rows, lens, y = train
    model = (Single() if name == "actual" else Segments(name.endswith("+"))).to(t.DEVICE)
    new = ("body.pooler", "body.classifier", "head.")
    head = [p for n, p in model.named_parameters() if n.startswith(new)]
    body = [p for n, p in model.named_parameters() if not n.startswith(new)]
    opt = torch.optim.AdamW([{"params": body, "lr": LR}, {"params": head, "lr": HEAD_LR}], weight_decay=0.01)
    steps = len(rows) // BATCH
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    scaler = torch.amp.GradScaler()
    order = np.random.permutation(len(rows))
    model.train()
    losses, start = [], time.time()
    for i in range(steps):
        idx = order[i * BATCH : (i + 1) * BATCH]
        flips = np.random.random(len(idx)) < 0.5
        target = torch.tensor([t.SWAP[y[j]] if f else int(y[j]) for j, f in zip(idx, flips)]).to(t.DEVICE)
        with torch.autocast(t.DEVICE):
            logits = model(*make_batch(tok, rows, lens, idx, flips))
        loss = nn.functional.cross_entropy(logits.float(), target)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad()
        sched.step()
        losses.append(loss.item())
        if (i + 1) % 100 == 0:
            print(f"[{name}] paso {i + 1}/{steps} loss {np.mean(losses[-100:]):.4f} {time.time() - start:.0f}s", flush=True)
    report(name, valid[2], predict(model, tok, valid[0], valid[1]))


def main(names):
    df = t.load("train.csv")
    y = df[t.TARGETS].to_numpy().argmax(axis=1)
    tr, va = next(GroupKFold(n_splits=5).split(df, y, groups=df["prompt"]))
    rng = np.random.default_rng(t.SEED)
    tr, va = rng.choice(tr, N_TRAIN, replace=False), rng.choice(va, N_VALID, replace=False)
    lens = np.log1p(np.column_stack([df[c].str.len() for c in ("response_a", "response_b")]))

    if "actual" in names:
        d = lens[:, 0] - lens[:, 1]
        x = np.column_stack([d, abs(d), lens.sum(1)])
        ref = make_pipeline(StandardScaler(), LogisticRegression()).fit(x[tr], y[tr])
        report("solo longitud", y[va], ref.predict_proba(x[va]))

    tok = AutoTokenizer.from_pretrained(MODEL)
    train = (t.tokenize(tok, df.iloc[tr]), lens[tr], y[tr])
    valid = (t.tokenize(tok, df.iloc[va]), lens[va], y[va])
    for name in names:
        run(name, tok, train, valid)


if __name__ == "__main__":
    main(sys.argv[1:])
