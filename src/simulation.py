"""Monte Carlo de Heston, como comprobación independiente del precio por Fourier.

Esquema de Euler con truncamiento completo (Lord, Koekkoek y van Dijk, 2010): la varianza
discretizada puede volverse negativa, así que en cada paso se usa max(v, 0) tanto en la deriva
como en la difusión. Es el esquema de Euler con menos sesgo para Heston y el más fácil de
explicar. El logaritmo del precio se integra de forma exacta dado el camino de la varianza.
"""

import numpy as np

from heston import HestonParams


def simulate_terminal_prices(
    spot: float,
    maturity: float,
    rate: float,
    dividend: float,
    p: HestonParams,
    n_steps: int,
    n_paths: int,
    seed: int,
) -> np.ndarray:
    """Precios en el vencimiento de ``n_paths`` trayectorias (variables antitéticas incluidas:
    la mitad de las trayectorias usa los mismos shocks con el signo cambiado)."""
    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    half = n_paths // 2
    log_s = np.full(2 * half, np.log(spot))
    v = np.full(2 * half, p.v0)

    for _ in range(n_steps):
        z1 = rng.standard_normal(half)
        z2 = p.rho * z1 + np.sqrt(1 - p.rho**2) * rng.standard_normal(half)
        z1, z2 = np.concatenate([z1, -z1]), np.concatenate([z2, -z2])
        v_pos = np.maximum(v, 0.0)
        log_s += (rate - dividend - 0.5 * v_pos) * dt + np.sqrt(v_pos * dt) * z1
        v += p.kappa * (p.theta - v_pos) * dt + p.sigma * np.sqrt(v_pos * dt) * z2

    return np.exp(log_s)


def mc_call_price(
    strikes, spot: float, maturity: float, rate: float, dividend: float, p: HestonParams, **simulation
) -> tuple[np.ndarray, np.ndarray]:
    """Precio Monte Carlo de calls y su error estándar, para cada strike, con las mismas
    trayectorias."""
    terminal = simulate_terminal_prices(spot, maturity, rate, dividend, p, **simulation)
    payoffs = np.maximum(terminal[None, :] - np.atleast_1d(strikes)[:, None], 0.0)
    discount = np.exp(-rate * maturity)
    return discount * payoffs.mean(axis=1), discount * payoffs.std(axis=1, ddof=1) / np.sqrt(payoffs.shape[1])
