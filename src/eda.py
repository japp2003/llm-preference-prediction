"""Análisis de sesgos: ¿influyen la posición y la longitud?"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from baseline import TARGETS, find_data_dir, load


def main():
    df = load(find_data_dir() / "train.csv")
    Path("reports").mkdir(exist_ok=True)

    print(f"Filas: {len(df):,}")
    print("Reparto de resultados (posición):")
    print(df[TARGETS].mean().round(4).to_string())

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.bar(["Gana A", "Gana B", "Empate"], df[TARGETS].mean())
    left.set_title("Sesgo de posición")
    left.set_ylabel("Proporción")

    ratio = np.log((df["response_a"].str.len() + 1) / (df["response_b"].str.len() + 1))
    bins = pd.qcut(ratio, 10, duplicates="drop")
    rates = df.groupby(bins, observed=True)[TARGETS].mean()
    x = ratio.groupby(bins, observed=True).median()
    for col, label in zip(TARGETS, ["Gana A", "Gana B", "Empate"]):
        right.plot(x, rates[col], marker="o", label=label)
    right.set_title("Sesgo de longitud")
    right.set_xlabel("log(longitud A / longitud B)")
    right.legend()

    fig.tight_layout()
    fig.savefig("reports/sesgos.png", dpi=150)
    print("Gráfico guardado en reports/sesgos.png")


if __name__ == "__main__":
    main()
