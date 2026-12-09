"""Tests del precio de Heston por Fourier: contra la integración adaptativa de scipy, contra
Black-Scholes en el límite sin vol-de-vol, contra un Monte Carlo independiente y contra las
relaciones de no arbitraje que cualquier modelo debe cumplir."""

import numpy as np
import pytest
from scipy.integrate import quad, trapezoid
from scipy.stats import norm

from heston import (
    HestonParams,
    _probabilities,
    call_price,
    characteristic_function,
    price,
    put_price,
    risk_neutral_density,
)
from simulation import mc_call_price

S, R, Q = 100.0, 0.03, 0.01
PARAMS = HestonParams(v0=0.04, kappa=1.5, theta=0.06, sigma=0.6, rho=-0.7)
STRIKES = np.array([70.0, 85.0, 100.0, 115.0, 140.0])


def _black_scholes_call(strikes, maturity, vol, rate=R, dividend=Q):
    d1 = (np.log(S / strikes) + (rate - dividend + 0.5 * vol**2) * maturity) / (vol * np.sqrt(maturity))
    d2 = d1 - vol * np.sqrt(maturity)
    return S * np.exp(-dividend * maturity) * norm.cdf(d1) - strikes * np.exp(-rate * maturity) * norm.cdf(d2)


def _implied_vol(call: float, strike: float, maturity: float) -> float:
    from scipy.optimize import brentq

    return brentq(lambda v: _black_scholes_call(np.array([strike]), maturity, v)[0] - call, 1e-4, 3.0)


# ------------------------------------------------------ función característica
def test_the_characteristic_function_is_one_at_zero():
    assert characteristic_function(np.array([0.0]), S, 1.0, R, Q, PARAMS)[0] == pytest.approx(1.0)


def test_at_minus_i_the_characteristic_function_is_the_forward():
    # phi(-i) = E[exp(ln S_T)] = E[S_T] = S e^((r - q) T) bajo la medida neutral al riesgo.
    value = characteristic_function(np.array([-1j]), S, 2.0, R, Q, PARAMS)[0]

    assert value == pytest.approx(S * np.exp((R - Q) * 2.0))


def test_the_characteristic_function_is_hermitian_and_bounded_by_one():
    u = np.linspace(0.1, 50, 200)
    phi = characteristic_function(u, S, 1.0, R, Q, PARAMS)

    assert np.all(np.abs(phi) <= 1 + 1e-12)
    assert characteristic_function(-u, S, 1.0, R, Q, PARAMS) == pytest.approx(np.conj(phi))


# ------------------------------------------------------------- cuadratura
@pytest.mark.parametrize("maturity", [0.1, 0.5, 1.0, 5.0])
@pytest.mark.parametrize("strike", [70.0, 100.0, 140.0])
def test_fixed_quadrature_matches_scipy_adaptive_integration(maturity, strike):
    def integrand(u):
        phi = characteristic_function(np.array([u]), S, maturity, R, Q, PARAMS)[0]
        return np.real(np.exp(-1j * u * np.log(strike)) * phi / (1j * u))

    adaptive = 0.5 + quad(integrand, 1e-9, 3000, limit=1000)[0] / np.pi

    assert _probabilities(np.array([strike]), S, maturity, R, Q, PARAMS)[1][0] == pytest.approx(adaptive, abs=1e-8)


# ------------------------------------------------------- límite Black-Scholes
@pytest.mark.parametrize("maturity", [0.1, 1.0, 3.0])
def test_without_vol_of_vol_and_with_v0_equal_theta_heston_is_black_scholes(maturity):
    # sigma = 1e-4 y no menos: la fórmula divide por sigma^2, y más abajo la cancelación
    # numérica de coma flotante pesa más que la propia diferencia con Black-Scholes.
    flat = HestonParams(v0=0.04, kappa=2.0, theta=0.04, sigma=1e-4, rho=0.0)

    assert call_price(STRIKES, S, maturity, R, Q, flat) == pytest.approx(
        _black_scholes_call(STRIKES, maturity, 0.20), abs=1e-6
    )


def test_the_gap_to_black_scholes_shrinks_linearly_with_correlation_and_quadratically_without_it():
    # La vol-de-vol afecta al precio en primer orden a través de rho*sigma (la inclinación)
    # y en segundo orden a través de sigma^2 (la curvatura): con rho = 0 desaparece más rápido.
    def gap(sigma, rho):
        p = HestonParams(0.04, 2.0, 0.04, sigma, rho)
        return np.abs(call_price(STRIKES, S, 1.0, R, Q, p) - _black_scholes_call(STRIKES, 1.0, 0.20)).max()

    slope_correlated = np.log(gap(1e-2, -0.5) / gap(1e-3, -0.5)) / np.log(10)
    slope_uncorrelated = np.log(gap(1e-1, 0.0) / gap(1e-2, 0.0)) / np.log(10)

    assert slope_correlated == pytest.approx(1.0, abs=0.05)
    assert slope_uncorrelated == pytest.approx(2.0, abs=0.1)


# ------------------------------------------------------------ no arbitraje
@pytest.mark.parametrize("maturity", [0.25, 1.0, 3.0])
def test_put_call_parity(maturity):
    calls = call_price(STRIKES, S, maturity, R, Q, PARAMS)
    puts = put_price(STRIKES, S, maturity, R, Q, PARAMS)

    assert calls - puts == pytest.approx(S * np.exp(-Q * maturity) - STRIKES * np.exp(-R * maturity), abs=1e-10)


def test_prices_respect_the_no_arbitrage_bounds_and_are_monotone_and_convex_in_strike():
    strikes = np.linspace(50, 160, 45)
    calls = call_price(strikes, S, 1.0, R, Q, PARAMS)
    intrinsic = np.maximum(S * np.exp(-Q) - strikes * np.exp(-R), 0.0)

    assert np.all(calls >= intrinsic - 1e-10)
    assert np.all(calls <= S * np.exp(-Q) + 1e-10)
    assert np.all(np.diff(calls) < 0)  # call decreciente en el strike
    assert np.all(np.diff(calls, 2) > -1e-10)  # y convexa: sin arbitraje de mariposa


def test_the_risk_neutral_density_integrates_to_one_and_has_the_forward_as_mean():
    # Rejilla de 20 a 400 (la probabilidad fuera de ella es despreciable a un año). No se baja
    # más: para strikes diminutos e^(-iu ln K) oscila tan deprisa que la cuadratura fija de
    # 256 nodos deja de ser precisa, y esa zona no interesa para calibrar.
    strikes = np.linspace(20.0, 400.0, 38_001)
    density = risk_neutral_density(strikes, S, 1.0, R, Q, PARAMS)

    assert trapezoid(density, strikes) == pytest.approx(1.0, abs=1e-3)
    assert trapezoid(strikes * density, strikes) == pytest.approx(S * np.exp((R - Q) * 1.0), rel=1e-3)
    assert density.min() > -1e-6


def test_mixed_calls_and_puts_are_priced_by_type():
    types = np.array(["put", "put", "call", "call", "call"])

    mixed = price(STRIKES, S, 1.0, R, Q, PARAMS, types)

    assert mixed[:2] == pytest.approx(put_price(STRIKES[:2], S, 1.0, R, Q, PARAMS))
    assert mixed[2:] == pytest.approx(call_price(STRIKES[2:], S, 1.0, R, Q, PARAMS))


# ---------------------------------------------------------------- sonrisa
def _smile(rho: float) -> np.ndarray:
    """Volatilidad implícita en tres strikes simétricos en log-moneyness alrededor del forward:
    es en esa escala, no en dólares, donde la sonrisa de Heston con rho = 0 es simétrica."""
    p = HestonParams(0.04, 1.5, 0.04, 0.5, rho)
    forward = S * np.exp((R - Q) * 0.5)
    strikes = forward * np.exp(np.array([-0.2, 0.0, 0.2]))
    return np.array([_implied_vol(c, k, 0.5) for c, k in zip(call_price(strikes, S, 0.5, R, Q, p), strikes)])


def test_negative_correlation_tilts_the_smile_towards_low_strikes():
    low, atm, high = _smile(-0.7)

    assert low > atm > high


def test_without_correlation_the_smile_is_a_symmetric_u():
    low, atm, high = _smile(0.0)

    assert low > atm and high > atm  # curvatura por la vol-de-vol, sin inclinación
    assert low == pytest.approx(high, abs=0.002)


# ------------------------------------------------------------ Monte Carlo
def test_the_fourier_price_lies_within_the_monte_carlo_confidence_interval():
    strikes = np.array([80.0, 100.0, 120.0])

    mc, standard_error = mc_call_price(strikes, S, 1.0, R, Q, PARAMS, n_steps=200, n_paths=200_000, seed=1)

    assert np.all(np.abs(mc - call_price(strikes, S, 1.0, R, Q, PARAMS)) < 3 * standard_error)


def test_feller_condition():
    assert HestonParams(0.04, 2.0, 0.05, 0.3, -0.5).feller_satisfied()  # 2*2*0.05 = 0.2 > 0.09
    assert not PARAMS.feller_satisfied()  # 2*1.5*0.06 = 0.18 < 0.36
