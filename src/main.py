"""Punto de entrada de Heston Model Calibration.

Descarga la superficie de volatilidad implícita real con el código del proyecto 6, calibra
Heston a ella, la compara con la mejor volatilidad plana (Black-Scholes), valida el precio
calibrado con Monte Carlo y escribe el dashboard.

Se ejecuta con el intérprete propio del proyecto: ``python src/main.py``. Necesita la cadena
de opciones en vivo, así que conviene ejecutarlo con el mercado de EE. UU. abierto.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config.calibracion_heston import (  # noqa: E402
    MAX_DAYS_TO_EXPIRY,
    MAX_EXPIRIES,
    MC_PATHS,
    MC_STEPS,
    MIN_DAYS_TO_EXPIRY,
    N_STARTS,
    SEED,
    SMILES_TO_PLOT,
)
from calibration import calibrate, flat_volatility_rmse, model_prices  # noqa: E402
from dashboard import build_dashboard  # noqa: E402
from heston import call_price, price  # noqa: E402
from market import load_or_download_iv_table, load_project6_module, select_expiries  # noqa: E402
from simulation import mc_call_price  # noqa: E402
from visualize import plot_smiles  # noqa: E402

OUTPUTS = Path(__file__).resolve().parent.parent / "outputs"


def _implied_vols(prices, strikes, maturities, types, spot, rate, dividend) -> np.ndarray:
    """Volatilidad implícita de Black-Scholes de cada precio, con el solver del proyecto 6."""
    solver = load_project6_module("src", "implied_vol.py", "proyecto6_implied_vol").implied_volatility
    vols = [solver(p, spot, k, t, rate, o, dividend) for p, k, t, o in zip(prices, strikes, maturities, types)]
    return np.array([np.nan if v is None else v for v in vols])


def model_surface(params, spot, rate, dividend, maturities) -> pd.DataFrame:
    """Volatilidad implícita del modelo calibrado en una rejilla de moneyness x vencimiento."""
    moneyness = np.linspace(0.8, 1.2, 17)
    rows = []
    for maturity in maturities:
        strikes = spot * moneyness
        types = np.where(strikes >= spot, "call", "put")
        prices = price(strikes, spot, maturity, rate, dividend, params, types)
        vols = _implied_vols(prices, strikes, [maturity] * len(strikes), types, spot, rate, dividend)
        rows += [dict(moneyness=m, T_years=maturity, implied_vol=v) for m, v in zip(moneyness, vols)]
    return pd.DataFrame(rows)


def run() -> dict:
    """Todo el análisis, sin escribir nada: devuelve lo que necesitan la consola y el dashboard."""
    table, spot, rate, dividend, ticker = load_or_download_iv_table()
    quotes = select_expiries(table, MIN_DAYS_TO_EXPIRY, MAX_DAYS_TO_EXPIRY, MAX_EXPIRIES)
    if quotes.empty:
        raise RuntimeError(
            "La cadena de opciones no tiene contratos utilizables tras la limpieza del proyecto 6. "
            "Suele pasar fuera del horario de mercado de EE. UU., cuando yfinance devuelve bid/ask "
            "e interés abierto a cero: vuelve a ejecutarlo con el mercado abierto."
        )

    result = calibrate(quotes, spot, rate, dividend, n_starts=N_STARTS, seed=SEED)
    flat_vol, flat_rmse = flat_volatility_rmse(quotes)

    fitted = model_prices(result.params, quotes, spot, rate, dividend)
    quotes = quotes.assign(
        model_price=fitted,
        model_vol=_implied_vols(fitted, quotes["strike"], quotes["T_years"], quotes["option_type"], spot, rate, dividend),
    )

    maturities = sorted(quotes["T_years"].unique())
    check_maturity = maturities[len(maturities) // 2]
    mc, standard_error = mc_call_price([spot], spot, check_maturity, rate, dividend, result.params,
                                       n_steps=MC_STEPS, n_paths=MC_PATHS, seed=SEED)
    fourier = call_price([spot], spot, check_maturity, rate, dividend, result.params)

    return {
        "ticker": ticker, "spot": spot, "rate": rate, "dividend": dividend,
        "quotes": quotes, "result": result, "flat_vol": flat_vol, "flat_rmse": flat_rmse,
        "mc_check": {"maturity": check_maturity, "fourier": float(fourier[0]), "mc": float(mc[0]),
                     "standard_error": float(standard_error[0])},
        "surface": model_surface(result.params, spot, rate, dividend, maturities),
    }


def main() -> None:
    """Ejecuta todo el pipeline una vez."""
    out = run()
    p, quotes, mc = out["result"].params, out["quotes"], out["mc_check"]

    print("Heston Model Calibration")
    print(f"Underlying: {out['ticker']} at {out['spot']:.2f}, {len(quotes)} quotes, {quotes['expiration'].nunique()} expiries")
    print(f"v0={p.v0:.4f} kappa={p.kappa:.4f} theta={p.theta:.4f} sigma={p.sigma:.4f} rho={p.rho:.4f}")
    print(f"Feller condition satisfied: {p.feller_satisfied()}")
    print(f"Heston RMSE: {out['result'].rmse_vol * 100:.3f} vol points")
    print(f"Flat volatility RMSE: {out['flat_rmse'] * 100:.3f} vol points (flat vol {out['flat_vol']:.2%})")
    print(f"Monte Carlo check (ATM, T={mc['maturity']:.3f}): Fourier {mc['fourier']:.4f}, MC {mc['mc']:.4f} +/- {mc['standard_error']:.4f}")

    OUTPUTS.mkdir(exist_ok=True)
    metrics = {
        "ticker": out["ticker"], "spot": out["spot"], "n_quotes": int(len(quotes)),
        "params": {"v0": p.v0, "kappa": p.kappa, "theta": p.theta, "sigma": p.sigma, "rho": p.rho},
        "feller": p.feller_satisfied(), "heston_rmse_vol": out["result"].rmse_vol,
        "flat_rmse_vol": out["flat_rmse"], "flat_vol": out["flat_vol"], "mc_check": mc,
    }
    (OUTPUTS / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")

    plot_smiles(quotes, SMILES_TO_PLOT)
    build_dashboard(out, SMILES_TO_PLOT)
    print("Dashboard written to outputs/dashboard.html")


if __name__ == "__main__":
    main()
