# 🌊 Heston Model Calibration

> Price options under the Heston stochastic-volatility model by Fourier inversion, prove the pricer right against Black-Scholes and Monte Carlo, and calibrate it to the real implied-volatility smile built in Project 6, including where the model stops fitting and why.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![SciPy](https://img.shields.io/badge/SciPy-least%20squares-8CAAE6?logo=scipy&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-dashboard-3F4F75?logo=plotly&logoColor=white)
![yfinance](https://img.shields.io/badge/yfinance-AAPL%20options-blueviolet)
![tests](https://github.com/mariatejedorg/heston-model-calibration/actions/workflows/tests.yml/badge.svg)

---

## What it does

Black-Scholes assumes one constant volatility, so it cannot produce the *smile*: on equities, low strikes trade at higher implied volatility than at-the-money options, and the shape changes with maturity. Heston (1993) makes the variance itself random and mean-reverting, correlated with the price. This project:

1. **Prices** European options under Heston with the Gil-Pelaez Fourier formula, from the model's closed-form characteristic function.
2. **Proves the pricer** before trusting it. It reduces to Black-Scholes when the variance is not random, respects put-call parity and the no-arbitrage bounds, its risk-neutral density integrates to one with the forward as mean, and an independent Monte Carlo simulation lands within its confidence interval.
3. **Calibrates** the five parameters to the real option chain that Project 6 downloads and cleans (the same surface, loaded by path), minimising errors in implied volatility rather than in price.
4. **Measures the fit**: against a single flat volatility, expiry by expiry, and with a Monte Carlo re-pricing at the calibrated parameters.

## Why this project is different from the rest of the portfolio

Project 6 *measured* the smile: it inverted Black-Scholes contract by contract and drew the surface. This project *explains* the smile with a model: five numbers that generate the whole surface at once. It reuses Project 6's download, cleaning and implied-volatility table unchanged, so both projects look at exactly the same quotes. What is new is the Fourier pricer, the calibration and an honest look at the model's limits.

## Dashboard preview

| Market smile vs calibrated Heston, four expiries |
|---|
| ![Smiles](outputs/smiles.png) |

The interactive version is [`outputs/dashboard.html`](outputs/dashboard.html): double-click to open it, no server required.

## Project structure

```
proyecto-17-calibracion-heston/
├── config/calibracion_heston.py   <- expiry range, number of expiries, starts, seed, Monte Carlo size
├── src/
│   ├── heston.py         <- parameters, characteristic function, Gil-Pelaez pricer, Feller condition
│   ├── simulation.py     <- Monte Carlo (full-truncation Euler) as an independent check
│   ├── calibration.py    <- vega-weighted residuals, multi-start least squares, flat-vol benchmark
│   ├── market.py         <- Project 6's option table (loaded by path), cache, expiry selection
│   ├── visualize.py      <- README chart
│   ├── dashboard.py      <- self-contained HTML dashboard
│   └── main.py           <- entry point
├── tests/                <- 30 test functions (45 cases), offline, synthetic surfaces
├── outputs/              <- dashboard.html, smiles.png, metrics.json
└── quant-project.toml    <- manifest read by the Quant Workbench
```

## How to run it

```bash
python -m venv venv
source venv/bin/activate  # on Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/main.py
```

Or from the workbench: `qw run calibracion-heston`. **Requires Project 6 (`proyecto-6-opciones-volatilidad-implicita`) as a sibling folder.** Run it while the US market is open: outside those hours yfinance returns bids, asks and open interest at zero, Project 6's cleaning leaves no contract, and the program stops with a message saying so.

## The method

**Pricing.** There is no closed formula for a Heston price, but there is one for the characteristic function of the log-price at expiry. A call is then two probabilities, each one an integral of that function:

```
C = S e^(-qT) P1 - K e^(-rT) P2
```

`P2` is the risk-neutral probability of finishing above the strike, and `P1` the same probability with the stock as numeraire. The integrals use 256 Gauss-Legendre nodes; the characteristic function does not depend on the strike, so it is evaluated once per expiry and reused for every strike.

**Calibration.** The error that matters is in implied volatility, not in price: 10 cents is huge on a 20-cent option and nothing on a 30-dollar one. Inverting Black-Scholes at every iteration would be slow, so each price error is divided by the option's vega, which to first order turns it into a volatility error. The surface has several local minima, so the search starts from 8 Sobol points spread across the parameter box and refines the best one by bounded least squares.

**Monte Carlo check.** Euler with full truncation (the variance is floored at zero in both drift and diffusion), 200,000 paths and 200 steps. The log-price is integrated exactly given the variance path.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

The pricer and the calibration are checked against theory before any market data is touched:

- with no vol of vol and `v0 = theta`, Heston gives the Black-Scholes price; the gap grows linearly with correlation and quadratically with vol of vol;
- the characteristic function equals 1 at zero and the forward at `-i`, and is Hermitian and bounded by 1;
- the fixed quadrature agrees with SciPy's adaptive integration;
- put-call parity, no-arbitrage bounds, prices monotone and convex in the strike;
- the implied risk-neutral density integrates to one and has the forward as its mean;
- negative correlation tilts the smile towards low strikes; zero correlation gives a symmetric U;
- the Fourier price lies inside the Monte Carlo confidence interval;
- calibrating to a surface generated with known parameters recovers them, and a flat surface is fitted with almost no vol of vol;
- the cache, its fallback when a download fails, and loading Project 6 without disturbing `sys.path` or `config`.

They run offline on synthetic surfaces and never write into `outputs/` or `data/`. They are skipped when the sibling Project 6 is not checked out.

## Results

_(AAPL option chain downloaded on 9 December 2026 during US market hours: spot 351.98, 300 quotes on 8 expiries from 15 to 373 days)_

| | Value |
|---|---|
| Calibrated parameters | v0 0.0618 · kappa 10.00 · theta 0.0916 · sigma 2.04 · rho −0.58 |
| Today's and long-run volatility (√v0, √theta) | 24.9% · 30.3% |
| Feller condition (2·kappa·theta > sigma²) | not satisfied (1.83 vs 4.16) |
| Heston fit error (RMSE in implied volatility) | **1.62 vol points** |
| Best single flat volatility (29.9%), its error | 7.77 vol points |
| Heston error by expiry: 15 / 22 / 37 / 72 days | 5.80 / 3.39 / 1.59 / 1.33 |
| Heston error by expiry: 128 / 219 / 282 / 373 days | 0.71 / 0.30 / 0.20 / 0.31 |
| Monte Carlo check, at-the-money call, 128 days | Fourier 24.579 · MC 24.640 ± 0.070 (0.9 standard errors) |

## Key findings

- **Five parameters explain the surface almost five times better than one volatility.** The calibrated Heston model misses the market by 1.6 vol points on average across 300 quotes; the best flat volatility misses by 7.8. The negative correlation (−0.58) is what produces the skew: when AAPL falls, its volatility rises.
- **The model is excellent beyond four months and poor at two weeks.** From 128 days on, the error is below one vol point, within a typical bid-ask spread. At 15 and 22 days it is 5.8 and 3.4 points. A diffusion cannot move far enough in two weeks to produce the steep short-dated skew the market prices; that skew reflects the fear of a sudden *jump*. This is the standard limitation of Heston, and the reason models with jumps (Bates) exist.
- **The optimiser tries to fake those jumps with extreme parameters.** kappa ends at its upper bound (10) and the vol of vol at 2.04, far from what anyone would call a plausible variance process, and the Feller condition fails: the variance can touch zero. Relaxing the bound to 30 moves kappa to 27 and sigma to 3.6 while the error only falls from 1.62 to 1.50 points. kappa and sigma are *not identified separately* by this surface: the data pins down a combination of them, which grows along a ridge. The bound is kept deliberately and the issue is reported, rather than publishing a "better" fit with meaningless parameters.
- **The pricer itself is right.** The Monte Carlo price, computed with no Fourier mathematics at all, agrees with the formula to within one standard error at the calibrated parameters, so the calibration problems above belong to the model, not to the code.

## Concepts to be able to explain in an interview

- **Why Black-Scholes cannot produce a smile, and what Heston changes**: one constant volatility means one implied volatility for every strike; random, mean-reverting variance correlated with the price fattens the tails and tilts them.
- **What each parameter does to the smile**: `rho` tilts it (skew), `sigma` (vol of vol) curves it, `v0` and `theta` set the level today and in the long run, `kappa` sets how fast the short end moves to the long end.
- **Pricing by Fourier inversion**: the characteristic function is known in closed form, and an exercise probability comes out of it exactly like a CDF does (Gil-Pelaez); the price is two such probabilities.
- **Why calibrate on implied volatility, and why divide by vega**: price errors are not comparable across strikes; error in IV ≈ error in price / vega.
- **The Feller condition**: if `2·kappa·theta > sigma²` the variance never reaches zero; when calibration violates it, a Monte Carlo scheme must handle negative variances (full truncation).
- **Identification**: when two parameters move together along a ridge without changing the fit, the data cannot tell them apart; reporting it is better than trusting either number.
- **Why short-dated smiles need jumps**: over two weeks a diffusion barely moves; the market's steep short-term skew prices the risk of a gap, which Heston has no way to represent.
