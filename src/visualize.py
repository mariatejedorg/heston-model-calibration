"""Gráfico estático (matplotlib) para el README: sonrisa de mercado frente a la del modelo
calibrado en varios vencimientos."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"


def smile_expiries(quotes: pd.DataFrame, how_many: int) -> list[str]:
    """Vencimientos repartidos de forma uniforme entre el más corto y el más largo."""
    expiries = quotes.drop_duplicates("expiration").sort_values("T_years")["expiration"].tolist()
    positions = np.unique(np.linspace(0, len(expiries) - 1, min(how_many, len(expiries))).round().astype(int))
    return [expiries[i] for i in positions]


def plot_smiles(quotes: pd.DataFrame, how_many: int) -> None:
    expiries = smile_expiries(quotes, how_many)
    fig, axes = plt.subplots(1, len(expiries), figsize=(4 * len(expiries), 4), sharey=True, squeeze=False)
    for ax, expiry in zip(axes[0], expiries):
        smile = quotes[quotes["expiration"] == expiry].sort_values("strike")
        ax.scatter(smile["strike"], smile["implied_vol"] * 100, s=14, color="tab:blue", label="Mercado")
        ax.plot(smile["strike"], smile["model_vol"] * 100, color="tab:orange", linewidth=2, label="Heston")
        ax.set_title(f"Vence {expiry}")
        ax.set_xlabel("Strike")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("Volatilidad implícita (%)")
    axes[0][0].legend()
    fig.suptitle("Sonrisa de volatilidad: mercado frente a Heston calibrado")
    fig.tight_layout()
    OUTPUTS_DIR.mkdir(exist_ok=True)
    fig.savefig(OUTPUTS_DIR / "smiles.png", dpi=150)
    plt.close(fig)
