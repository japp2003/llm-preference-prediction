"""Modelo base: longitud y formato, con y sin TF-IDF.

Es autocontenido para poder pegarlo tal cual en un notebook de Kaggle.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

TARGETS = ["winner_model_a", "winner_model_b", "winner_tie"]
SWAP = np.array([1, 0, 2])  # al intercambiar A y B, las clases 0 y 1 se cruzan


def find_data_dir() -> Path:
    for root in (Path("/kaggle/input"), Path("data")):
        hits = sorted(root.rglob("train.csv")) if root.exists() else []
        if hits:
            return hits[0].parent
    raise SystemExit("No encuentro train.csv. Déjalo en la carpeta data/.")


def join_turns(value: str) -> str:
    """Cada celda es una lista JSON de turnos; algunos son null."""
    return "\n".join(turn for turn in json.loads(value) if turn)


def load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ("prompt", "response_a", "response_b"):
        df[col] = df[col].map(join_turns)
    return df


def shape_of(text: str) -> list:
    """Rasgos de longitud y formato de una respuesta."""
    words = text.split()
    return [
        np.log1p(len(text)),
        np.log1p(len(words)),
        np.log1p(text.count("\n")),
        np.log1p(text.count("```")),
        np.log1p(len(re.findall(r"(?m)^\s*(?:[-*]|\d+\.)\s", text))),
        np.log1p(len(re.findall(r"(?m)^#{1,6}\s", text))),
        len(set(words)) / max(len(words), 1),
    ]


def dense_features(df: pd.DataFrame) -> np.ndarray:
    a = np.array([shape_of(t) for t in df["response_a"]])
    b = np.array([shape_of(t) for t in df["response_b"]])
    overlap = []
    for x, y in zip(df["response_a"], df["response_b"]):
        sx, sy = set(x.split()), set(y.split())
        overlap.append(len(sx & sy) / max(len(sx | sy), 1))
    # a - b indica quién gana; |a - b| y el solapamiento ayudan con el empate.
    return np.column_stack([a - b, np.abs(a - b), a + b, overlap])


def swap(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(response_a=df["response_b"], response_b=df["response_a"])


def fit_predict(train: pd.DataFrame, y: np.ndarray, test: pd.DataFrame, use_text: bool) -> np.ndarray:
    both = pd.concat([train, swap(train)], ignore_index=True)
    y_both = np.concatenate([y, SWAP[y]])
    scaler = StandardScaler().fit(dense_features(both))

    if use_text:
        vec = TfidfVectorizer(max_features=30_000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        vec.fit(train["response_a"].tolist() + train["response_b"].tolist())

    def matrix(df):
        dense = scaler.transform(dense_features(df))
        if not use_text:
            return dense
        va, vb = vec.transform(df["response_a"]), vec.transform(df["response_b"])
        return sparse.hstack([sparse.csr_matrix(dense), va - vb, abs(va - vb)]).tocsr()

    model = LogisticRegression(C=0.05 if use_text else 1.0, max_iter=2000)
    model.fit(matrix(both), y_both)
    # Se promedia con la versión intercambiada para que el orden no influya.
    direct = model.predict_proba(matrix(test))
    mirrored = model.predict_proba(matrix(swap(test)))[:, SWAP]
    return (direct + mirrored) / 2


def cross_validate(df: pd.DataFrame, y: np.ndarray) -> dict:
    scores = {"Frecuencia de cada clase": [], "Longitud y formato": [], "Longitud, formato y TF-IDF": []}
    # Agrupar por prompt evita que la misma pregunta caiga en entrenamiento y validación.
    for tr, va in GroupKFold(n_splits=5).split(df, y, groups=df["prompt"]):
        prior = np.bincount(y[tr], minlength=3) / len(tr)
        preds = {
            "Frecuencia de cada clase": np.tile(prior, (len(va), 1)),
            "Longitud y formato": fit_predict(df.iloc[tr], y[tr], df.iloc[va], use_text=False),
            "Longitud, formato y TF-IDF": fit_predict(df.iloc[tr], y[tr], df.iloc[va], use_text=True),
        }
        for name, p in preds.items():
            scores[name].append(log_loss(y[va], p, labels=[0, 1, 2]))
    return scores


def main():
    data = find_data_dir()
    train, test = load(data / "train.csv"), load(data / "test.csv")
    y = train[TARGETS].to_numpy().argmax(axis=1)

    scores = cross_validate(train, y)
    table = ["| Modelo | Log loss (5 particiones) |", "|---|---|"]
    table += [f"| {n} | {np.mean(s):.4f} ± {np.std(s):.4f} |" for n, s in scores.items()]
    print("\n".join(table))

    best = min(("Longitud y formato", "Longitud, formato y TF-IDF"), key=lambda n: np.mean(scores[n]))
    probs = fit_predict(train, y, test, use_text="TF-IDF" in best)
    submission = pd.DataFrame(probs, columns=TARGETS)
    submission.insert(0, "id", test["id"])
    submission.to_csv("submission.csv", index=False)

    if Path("reports").is_dir():
        Path("reports/results.md").write_text("\n".join(table) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
