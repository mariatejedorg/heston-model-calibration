"""Tests de la calibración: sobre una superficie generada con parámetros conocidos, debe
recuperarlos; sobre una superficie plana, debe reproducirla sin error."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.stats import norm

from calibration import black_scholes_vega, calibrate, flat_volatility_rmse, model_prices, vol_residuals
from heston import HestonParams, price

S, R, Q = 100.0, 0.03, 0.0
TRUE = HestonParams(v0=0.03, kappa=2.0, theta=0.05, sigma=0.5, rho=-0.65)


def _bs(strike, maturity, vol, option_type):
    d1 = (np.log(S / strike) + (R - Q + 0.5 * vol**2) * maturity) / (vol * np.sqrt(maturity))
    d2 = d1 - vol * np.sqrt(maturity)
    call = S * np.exp(-Q * maturity) * norm.cdf(d1) - strike * np.exp(-R * maturity) * norm.cdf(d2)
    return call if option_type == "call" else call - S * np.exp(-Q * maturity) + strike * np.exp(-R * maturity)


def _surface(params: HestonParams) -> pd.DataFrame:
    """Calls y puts fuera de dinero generadas con ``params``, con su volatilidad implícita."""
    rows = []
    for maturity in (0.1, 0.25, 0.5, 1.0):
        for strike in np.linspace(80, 120, 9):
            option_type = "call" if strike >= S else "put"
            market = price(np.array([strike]), S, maturity, R, Q, params, np.array([option_type]))[0]
            vol = brentq(lambda v: _bs(strike, maturity, v, option_type) - market, 1e-4, 3.0)
            rows.append(dict(strike=strike, T_years=maturity, option_type=option_type, market_price=market, implied_vol=vol))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def surface() -> pd.DataFrame:
    return _surface(TRUE)


def test_calibration_recovers_the_parameters_that_generated_the_surface(surface):
    result = calibrate(surface, S, R, Q)

    assert result.params.as_array() == pytest.approx(TRUE.as_array(), rel=1e-4)
    assert result.rmse_vol < 1e-6


def test_model_prices_reproduce_the_surface_at_the_true_parameters(surface):
    assert model_prices(TRUE, surface, S, R, Q) == pytest.approx(surface["market_price"].to_numpy(), abs=1e-10)


def test_vega_weighted_residuals_approximate_implied_volatility_errors(surface):
    # Cerca del óptimo, que es donde trabaja la calibración, (precio modelo - mercado) / vega
    # debe parecerse al error de volatilidad implícita calculado invirtiendo Black-Scholes. Es
    # una aproximación de primer orden: con errores grandes (varios puntos) se separa más.
    other = HestonParams(0.031, 2.0, 0.05, 0.5, -0.65)
    vegas = black_scholes_vega(S, surface["strike"].to_numpy(), surface["T_years"].to_numpy(), R, Q,
                               surface["implied_vol"].to_numpy())
    approximate = vol_residuals(other.as_array(), surface, S, R, Q, vegas)
    model = model_prices(other, surface, S, R, Q)
    exact = [
        brentq(lambda v: _bs(row.strike, row.T_years, v, row.option_type) - m, 1e-4, 3.0) - row.implied_vol
        for row, m in zip(surface.itertuples(), model)
    ]

    assert approximate == pytest.approx(np.array(exact), abs=1e-3)


def test_black_scholes_vega_matches_its_finite_difference():
    vega = black_scholes_vega(S, np.array([110.0]), np.array([0.5]), R, Q, np.array([0.25]))[0]
    numerical = (_bs(110.0, 0.5, 0.2501, "call") - _bs(110.0, 0.5, 0.2499, "call")) / 0.0002

    assert vega == pytest.approx(numerical, rel=1e-6)


def test_a_flat_surface_is_fitted_with_almost_no_vol_of_vol():
    flat = _surface(HestonParams(0.04, 2.0, 0.04, 1e-3, 0.0))

    result = calibrate(flat, S, R, Q)

    assert result.rmse_vol < 1e-4
    assert np.sqrt(result.params.v0) == pytest.approx(0.20, abs=0.005)


def test_the_flat_volatility_benchmark_is_the_mean_with_its_rmse(surface):
    vol, rmse = flat_volatility_rmse(surface)

    assert vol == pytest.approx(surface["implied_vol"].mean())
    assert rmse == pytest.approx(surface["implied_vol"].std(ddof=0))
    assert rmse > 0.01  # una superficie de Heston con rho = -0.65 no es plana
