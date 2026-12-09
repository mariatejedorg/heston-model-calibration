"""Modelo de volatilidad estocástica de Heston (1993), valorado por inversión de Fourier.

Black-Scholes supone una volatilidad constante, y por eso no puede reproducir la sonrisa:
las opciones de strikes bajos cotizan con más volatilidad implícita que las del dinero. En
Heston la varianza v_t es aleatoria y vuelve hacia una media de largo plazo:

    dS_t = (r - q) S_t dt + raíz(v_t) S_t dW1
    dv_t = kappa (theta - v_t) dt + sigma raíz(v_t) dW2,      corr(dW1, dW2) = rho

- ``v0``: varianza de hoy;            ``theta``: varianza de largo plazo;
- ``kappa``: velocidad de reversión;  ``sigma``: volatilidad de la varianza ("vol of vol");
- ``rho``: correlación entre precio y varianza. Negativa en renta variable: cuando el precio
  cae la volatilidad sube, y eso es lo que inclina la sonrisa.

No hay fórmula cerrada para el precio, pero sí para la función característica del logaritmo
del precio en el vencimiento. El precio de una call sale de dos integrales de esa función
(Gil-Pelaez), exactamente igual que una CDF sale de la función característica:

    C = S e^(-qT) P1 - K e^(-rT) P2

con P2 = probabilidad neutral al riesgo de acabar por encima de K y P1 la misma probabilidad
bajo la medida que usa la acción como numerario.
"""

from dataclasses import dataclass

import numpy as np

# Nodos de Gauss-Legendre para las integrales en u. La función característica no depende del
# strike, así que se evalúa una vez por vencimiento y se reutiliza para todos los strikes.
_N_NODES = 256
_U_MAX = 250.0
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(_N_NODES)
_U = 0.5 * _U_MAX * (_NODES + 1)  # nodos llevados de [-1, 1] a [0, U_MAX]
_W = 0.5 * _U_MAX * _WEIGHTS


@dataclass(frozen=True)
class HestonParams:
    """Los cinco parámetros de Heston."""

    v0: float
    kappa: float
    theta: float
    sigma: float
    rho: float

    def as_array(self) -> np.ndarray:
        return np.array([self.v0, self.kappa, self.theta, self.sigma, self.rho])

    def feller_satisfied(self) -> bool:
        """Condición de Feller 2 kappa theta > sigma^2: si se cumple, la varianza nunca toca
        cero. Muchos ajustes a mercado no la cumplen; no impide valorar, pero conviene saberlo."""
        return 2 * self.kappa * self.theta > self.sigma**2


def characteristic_function(
    u: np.ndarray, spot: float, maturity: float, rate: float, dividend: float, p: HestonParams
) -> np.ndarray:
    """E[exp(i u ln S_T)] bajo la medida neutral al riesgo.

    Formulación de Albrecher et al. (2007), "the little Heston trap": la misma fórmula que la
    original de Heston pero escrita con e^(-dT) en vez de e^(dT), lo que evita que el logaritmo
    complejo salte de rama para vencimientos largos.
    """
    u = np.asarray(u, dtype=complex)
    beta = p.kappa - p.rho * p.sigma * 1j * u
    d = np.sqrt(beta**2 + p.sigma**2 * (1j * u + u**2))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * maturity)

    log_forward = np.log(spot) + (rate - dividend) * maturity
    c_term = (p.kappa * p.theta / p.sigma**2) * ((beta - d) * maturity - 2 * np.log((1 - g * e) / (1 - g)))
    d_term = (p.v0 / p.sigma**2) * (beta - d) * (1 - e) / (1 - g * e)
    return np.exp(1j * u * log_forward + c_term + d_term)


def _probabilities(
    strikes: np.ndarray, spot: float, maturity: float, rate: float, dividend: float, p: HestonParams
) -> tuple[np.ndarray, np.ndarray]:
    """P1 y P2 para cada strike por la fórmula de inversión de Gil-Pelaez:

        P2 = 1/2 + 1/pi int_0^inf Re[ e^(-iu ln K) phi(u) / (iu) ] du
        P1 = 1/2 + 1/pi int_0^inf Re[ e^(-iu ln K) phi(u - i) / (iu phi(-i)) ] du

    phi(-i) = E[S_T] es el forward."""
    log_k = np.log(np.atleast_1d(strikes))[:, None]
    phi = characteristic_function(_U, spot, maturity, rate, dividend, p)
    phi_shifted = characteristic_function(_U - 1j, spot, maturity, rate, dividend, p)
    forward = spot * np.exp((rate - dividend) * maturity)

    kernel = np.exp(-1j * _U * log_k) / (1j * _U)
    p2 = 0.5 + (np.real(kernel * phi) @ _W) / np.pi
    p1 = 0.5 + (np.real(kernel * phi_shifted / forward) @ _W) / np.pi
    return p1, p2


def call_price(
    strikes, spot: float, maturity: float, rate: float, dividend: float, p: HestonParams
) -> np.ndarray:
    """Precio de calls europeas de Heston para uno o varios strikes del mismo vencimiento."""
    strikes = np.atleast_1d(np.asarray(strikes, dtype=float))
    p1, p2 = _probabilities(strikes, spot, maturity, rate, dividend, p)
    return spot * np.exp(-dividend * maturity) * p1 - strikes * np.exp(-rate * maturity) * p2


def put_price(
    strikes, spot: float, maturity: float, rate: float, dividend: float, p: HestonParams
) -> np.ndarray:
    """Put europea por paridad put-call: P = C - S e^(-qT) + K e^(-rT)."""
    strikes = np.atleast_1d(np.asarray(strikes, dtype=float))
    calls = call_price(strikes, spot, maturity, rate, dividend, p)
    return calls - spot * np.exp(-dividend * maturity) + strikes * np.exp(-rate * maturity)


def price(
    strikes, spot: float, maturity: float, rate: float, dividend: float, p: HestonParams, option_types
) -> np.ndarray:
    """Precio de una mezcla de calls y puts del mismo vencimiento (``option_types``: "call"/"put")."""
    strikes = np.atleast_1d(np.asarray(strikes, dtype=float))
    calls = call_price(strikes, spot, maturity, rate, dividend, p)
    puts = calls - spot * np.exp(-dividend * maturity) + strikes * np.exp(-rate * maturity)
    return np.where(np.asarray(option_types) == "call", calls, puts)


def risk_neutral_density(
    strikes: np.ndarray, spot: float, maturity: float, rate: float, dividend: float, p: HestonParams
) -> np.ndarray:
    """Densidad neutral al riesgo de S_T por Breeden-Litzenberger: f(K) = e^(rT) d²C/dK²,
    con la segunda derivada en diferencias finitas sobre una rejilla regular de strikes."""
    strikes = np.asarray(strikes, dtype=float)
    calls = call_price(strikes, spot, maturity, rate, dividend, p)
    step = strikes[1] - strikes[0]
    second = np.gradient(np.gradient(calls, step), step)
    return np.exp(rate * maturity) * second
