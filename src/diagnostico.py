"""¿Por qué el fine-tuning aprende tan poco? Entrenamientos cortos, un cambio cada vez.

Uso (junto a transformer_v1.py): python diagnostico.py actual cabeza
  actual  igual que el entrenamiento completo
  cabeza  tasa de aprendizaje x20 solo en las capas nuevas (pooler y clasificador)
  fp32    sin precisión mixta
"""
import random
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import transformer_v1 as t

N_TRAIN, N_VALID = 4800, 1000
CONFIGS = {
    "actual": {"head_lr": t.LR, "amp": True},
    "cabeza": {"head_lr": t.LR * 20, "amp": True},
    "fp32": {"head_lr": t.LR, "amp": False},
}


def lengths(df):
    a = np.log1p(df["response_a"].str.len().to_numpy())
    b = np.log1p(df["response_b"].str.len().to_numpy())
    return np.column_stack([a - b, abs(a - b), a + b])


def run(name, tok, train_rows, y_train, valid_rows, y_valid):
    cfg = CONFIGS[name]
    random.seed(t.SEED)
    np.random.seed(t.SEED)
    torch.manual_seed(t.SEED)

    model = AutoModelForSequenceClassification.from_pretrained(t.BASE_MODEL, num_labels=3).float().to(t.DEVICE)
    model.gradient_checkpointing_enable()
    head = [p for n, p in model.named_parameters() if n.startswith(("pooler", "classifier"))]
    body = [p for n, p in model.named_parameters() if not n.startswith(("pooler", "classifier"))]
    assert len(head) == 4, f"esperaba 4 tensores nuevos, hay {len(head)}"
    opt = torch.optim.AdamW(
        [{"params": body, "lr": t.LR}, {"params": head, "lr": cfg["head_lr"]}], weight_decay=0.01
    )
    batches = t.loader(tok, train_rows, y_train, train=True)
    steps = len(batches) // t.ACCUM
    sched = get_linear_schedule_with_warmup(opt, steps // 10, steps)
    scaler = torch.amp.GradScaler(enabled=cfg["amp"])

    model.train()
    losses, norms, skipped = [], [], 0
    for i, (batch, labels) in enumerate(batches, 1):
        with torch.autocast(t.DEVICE, enabled=cfg["amp"]):
            logits = model(**batch.to(t.DEVICE)).logits
        loss = torch.nn.functional.cross_entropy(logits.float(), labels.to(t.DEVICE))
        scaler.scale(loss / t.ACCUM).backward()
        losses.append(loss.item())
        if i % t.ACCUM == 0:
            scaler.unscale_(opt)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            # Con gradientes infinitos el scaler se salta la actualización.
            if np.isfinite(norm):
                norms.append(norm)
            else:
                skipped += 1
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
            sched.step()
        if i % 200 == 0:
            # Media de los últimos 200 pasos, no acumulada: así se ve si baja.
            print(
                f"[{name}] paso {i}/{len(batches)} loss {np.mean(losses[-200:]):.4f} "
                f"gradiente {np.median(norms[-50:] or [np.nan]):.2f} saltados {skipped}",
                flush=True,
            )

    pred = t.predict(model, tok, valid_rows)
    print(
        f"[{name}] RESULTADO log loss {log_loss(y_valid, pred, labels=[0, 1, 2]):.4f} "
        f"dispersión {pred.std(axis=0).round(3)}",
        flush=True,
    )
    del model, opt
    torch.cuda.empty_cache()


def main(names):
    df = t.load("train.csv")
    y = df[t.TARGETS].to_numpy().argmax(axis=1)
    tr, va = next(GroupKFold(n_splits=5).split(df, y, groups=df["prompt"]))
    rng = np.random.default_rng(t.SEED)
    tr = rng.choice(tr, N_TRAIN, replace=False)
    va = rng.choice(va, N_VALID, replace=False)

    # Referencias con los mismos datos: lo mínimo que debería superar el modelo.
    freq = np.tile(np.bincount(y[tr], minlength=3) / len(tr), (len(va), 1))
    simple = make_pipeline(StandardScaler(), LogisticRegression()).fit(lengths(df.iloc[tr]), y[tr])
    print(f"[ref] frecuencia {log_loss(y[va], freq):.4f}", flush=True)
    print(f"[ref] solo longitud {log_loss(y[va], simple.predict_proba(lengths(df.iloc[va]))):.4f}", flush=True)

    tok = AutoTokenizer.from_pretrained(t.BASE_MODEL)
    train_rows, valid_rows = t.tokenize(tok, df.iloc[tr]), t.tokenize(tok, df.iloc[va])
    ids = np.concatenate([np.array(p + a + b) for p, a, b in valid_rows])
    print(f"[tok] {type(tok).__name__} desconocidos {np.mean(ids == tok.unk_token_id):.2%}", flush=True)
    print(f"[tok] ejemplo {tok.convert_ids_to_tokens(valid_rows[0][0][:15])}", flush=True)
    batch, _ = next(iter(t.loader(tok, valid_rows)))
    print(f"[tok] entradas { {k: tuple(v.shape) for k, v in batch.items()} }", flush=True)

    for name in names:
        run(name, tok, train_rows, y[tr], valid_rows, y[va])


if __name__ == "__main__":
    main(sys.argv[1:])
