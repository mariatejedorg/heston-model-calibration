"""Calibración de Heston a una superficie de opciones: encontrar los cinco parámetros que mejor
reproducen los precios de mercado.

El error que importa es el de volatilidad implícita, no el de precio: un error de 0,10 $ es
enorme en una opción muy fuera de dinero que vale 0,20 $ y despreciable en una de 30 $.
Invertir Black-Scholes en cada iteración sería lento, así que se usa la aproximación estándar
de primer orden: error de IV ≈ error de precio / vega. Los residuos ponderados por vega son,
en la práctica, errores de volatilidad implícita.

La superficie de Heston tiene varios mínimos locales, así que la búsqueda es en dos fases:
varios puntos de partida repartidos por el espacio de parámetros (búsqueda global) y un
refinamiento por mínimos cuadrados con cotas desde el mejor (búsqueda local).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import norm, qmc

from heston import HestonParams, price

# Cotas de los parámetros: v0, kappa, theta, sigma, rho.
LOWER = np.array([1e-4, 0.05, 1e-4, 0.01, -0.99])
UPPER = np.array([1.0, 10.0, 1.0, 3.0, 0.99])

# Vega mínima admitida en la ponderación: una opción con vega casi cero (muy fuera de dinero)
# convertiría un error de precio minúsculo en un error de volatilidad enorme.
_MIN_VEGA = 1e-3


@dataclass
class CalibrationResult:
    params: HestonParams
    rmse_vol: float  # error cuadrático medio, en volatilidad (0.01 = 1 punto)
    residuals: np.ndarray
    n_starts: int


def black_scholes_vega(spot, strikes, maturities, rate, dividend, vols) -> np.ndarray:
    """Vega de Black-Scholes a la volatilidad implícita de mercado de cada contrato."""
    d1 = (np.log(spot / strikes) + (rate - dividend + 0.5 * vols**2) * maturities) / (vols * np.sqrt(maturities))
    return spot * np.exp(-dividend * maturities) * norm.pdf(d1) * np.sqrt(maturities)


def model_prices(params: HestonParams, quotes: pd.DataFrame, spot: float, rate: float, dividend: float) -> np.ndarray:
    """Precios de Heston para todos los contratos de ``quotes`` (una pasada por vencimiento,
    porque la función característica solo depende del vencimiento)."""
    out = np.empty(len(quotes))
    for maturity, group in quotes.groupby("T_years"):
        positions = quotes.index.get_indexer(group.index)
        out[positions] = price(group["strike"].to_numpy(), spot, maturity, rate, dividend, params,
                               group["option_type"].to_numpy())
    return out


def vol_residuals(vector: np.ndarray, quotes: pd.DataFrame, spot: float, rate: float, dividend: float,
                  vegas: np.ndarray) -> np.ndarray:
    """Errores de volatilidad implícita aproximados: (precio modelo - precio mercado) / vega."""
    params = HestonParams(*vector)
    return (model_prices(params, quotes, spot, rate, dividend) - quotes["market_price"].to_numpy()) / vegas


def calibrate(quotes: pd.DataFrame, spot: float, rate: float, dividend: float = 0.0,
              n_starts: int = 8, seed: int = 0) -> CalibrationResult:
    """Ajusta Heston a ``quotes`` (columnas strike, T_years, option_type, market_price,
    implied_vol). Devuelve los parámetros, el error en volatilidad y los residuos."""
    quotes = quotes.reset_index(drop=True)
    vegas = np.maximum(
        black_scholes_vega(spot, quotes["strike"].to_numpy(), quotes["T_years"].to_numpy(), rate, dividend,
                           quotes["implied_vol"].to_numpy()),
        _MIN_VEGA,
    )

    # Fase global: puntos de partida de una secuencia de Sobol, que cubre el espacio de
    # parámetros de forma más uniforme que puntos al azar.
    starts = qmc.scale(qmc.Sobol(d=5, seed=seed).random(n_starts), LOWER + 1e-3, UPPER - 1e-3)
    best = None
    for start in starts:
        fit = least_squares(vol_residuals, start, bounds=(LOWER, UPPER), args=(quotes, spot, rate, dividend, vegas),
                            max_nfev=60, x_scale="jac")
        if best is None or fit.cost < best.cost:
            best = fit

    # Fase local: refinar el mejor hasta converger.
    final = least_squares(vol_residuals, best.x, bounds=(LOWER, UPPER), args=(quotes, spot, rate, dividend, vegas),
                          x_scale="jac", xtol=1e-10, ftol=1e-10)
    residuals = final.fun
    return CalibrationResult(HestonParams(*final.x), float(np.sqrt(np.mean(residuals**2))), residuals, n_starts)


def flat_volatility_rmse(quotes: pd.DataFrame) -> tuple[float, float]:
    """La referencia ingenua: la mejor volatilidad única para toda la superficie (la media de
    las implícitas, que minimiza el error cuadrático) y su error en volatilidad."""
    vols = quotes["implied_vol"].to_numpy()
    flat = float(vols.mean())
    return flat, float(np.sqrt(np.mean((vols - flat) ** 2)))
