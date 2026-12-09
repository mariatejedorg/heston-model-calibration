"""Tests del pipeline completo con una superficie sintética en lugar de la descarga: selección
de vencimientos, caché, calibración extremo a extremo, gráficos y dashboard.

Usan el solver de volatilidad implícita del proyecto 6; si esa carpeta hermana no existe
(CI de este repositorio por separado), se omiten.
"""

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

if not (Path(__file__).resolve().parents[2] / "proyecto-6-opciones-volatilidad-implicita" / "src" / "implied_vol.py").is_file():
    pytest.skip("requiere la carpeta hermana proyecto-6-opciones-volatilidad-implicita", allow_module_level=True)

import dashboard  # noqa: E402
import main  # noqa: E402
import market  # noqa: E402
import visualize  # noqa: E402
from heston import HestonParams, price  # noqa: E402

SPOT, RATE, DIVIDEND = 200.0, 0.045, 0.0
TRUE = HestonParams(v0=0.05, kappa=2.5, theta=0.06, sigma=0.7, rho=-0.6)


def _synthetic_table() -> pd.DataFrame:
    """Una tabla con la forma de la del proyecto 6: contratos fuera de dinero de varios
    vencimientos, valorados con Heston y con su volatilidad implícita."""
    solver = market.load_project6_module("src", "implied_vol.py", "p6_iv_test").implied_volatility
    rows = []
    for days in (7, 21, 45, 90, 180, 365, 700):
        maturity = days / 365
        for strike in np.arange(160.0, 241.0, 10.0):
            option_type = "call" if strike >= SPOT else "put"
            p = price(np.array([strike]), SPOT, maturity, RATE, DIVIDEND, TRUE, np.array([option_type]))[0]
            rows.append(dict(expiration=f"E{days:03d}", option_type=option_type, strike=strike, T_years=maturity,
                             market_price=p, implied_vol=solver(p, SPOT, strike, maturity, RATE, option_type, DIVIDEND)))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return _synthetic_table()


# --------------------------------------------------------------- selección
def test_expiries_outside_the_range_are_dropped_and_the_best_populated_are_kept(table):
    # Dentro de 14-400 días hay cinco vencimientos; se dejan dos con pocos contratos.
    sparse = table["expiration"].isin(["E090", "E365"])
    thin = pd.concat([table[~sparse], table[table["expiration"] == "E090"].head(2), table[table["expiration"] == "E365"].head(4)])

    selected = market.select_expiries(thin, min_days=14, max_days=400, max_expiries=3)

    # Fuera los de 7 y 700 días (fuera de rango) y los dos peor poblados.
    assert set(selected["expiration"]) == {"E021", "E045", "E180"}
    assert selected["T_years"].is_monotonic_increasing


# ------------------------------------------------------------------- caché
def test_the_iv_table_is_cached_with_its_market_and_reused(tmp_path, monkeypatch, table):
    monkeypatch.setattr(market, "DATA_DIR", tmp_path)
    monkeypatch.setattr(market, "download_iv_table", lambda: (table, SPOT, RATE, DIVIDEND, "TEST"))
    market.load_or_download_iv_table()
    monkeypatch.setattr(market, "download_iv_table", lambda: pytest.fail("no debe descargar"))

    cached, spot, rate, dividend, ticker = market.load_or_download_iv_table()

    assert (spot, rate, dividend, ticker) == (SPOT, RATE, DIVIDEND, "TEST")
    assert len(cached) == len(table)


def test_a_failed_download_falls_back_to_the_stale_cache(tmp_path, monkeypatch, table):
    monkeypatch.setattr(market, "DATA_DIR", tmp_path)
    table.assign(spot=SPOT, rate=RATE, dividend=DIVIDEND, ticker="OLD").to_csv(tmp_path / "iv_table.csv", index=False)
    two_days_ago = time.time() - 2 * 24 * 3600
    os.utime(tmp_path / "iv_table.csv", (two_days_ago, two_days_ago))

    def failing():
        raise ConnectionError("yfinance caído")

    monkeypatch.setattr(market, "download_iv_table", failing)

    assert market.load_or_download_iv_table()[4] == "OLD"


def test_loading_a_project6_module_leaves_sys_path_and_config_untouched():
    import sys

    import config.calibracion_heston

    before = list(sys.path)
    market.load_project6_module("src", "data.py", "p6_data_test")

    assert sys.path == before
    assert sys.modules["config.calibracion_heston"] is config.calibracion_heston


# ------------------------------------------------------- extremo a extremo
@pytest.fixture(scope="module")
def run_output(table):
    patcher = pytest.MonkeyPatch()
    patcher.setattr(main, "load_or_download_iv_table", lambda: (table, SPOT, RATE, DIVIDEND, "TEST"))
    patcher.setattr(main, "MC_PATHS", 40_000)
    patcher.setattr(main, "MC_STEPS", 100)
    try:
        yield main.run()
    finally:
        patcher.undo()


def test_end_to_end_the_calibration_recovers_the_surface_parameters(run_output):
    result = run_output["result"]

    assert result.params.as_array() == pytest.approx(TRUE.as_array(), rel=1e-3)
    assert result.rmse_vol < 1e-5
    assert run_output["flat_rmse"] > 0.01  # la volatilidad plana no puede con una sonrisa


def test_the_fitted_model_vols_match_the_market_vols(run_output):
    quotes = run_output["quotes"]

    assert quotes["model_vol"].to_numpy() == pytest.approx(quotes["implied_vol"].to_numpy(), abs=1e-4)


def test_the_monte_carlo_check_agrees_with_fourier(run_output):
    mc = run_output["mc_check"]

    assert abs(mc["mc"] - mc["fourier"]) < 4 * mc["standard_error"]


def test_the_model_surface_covers_every_expiry_on_a_moneyness_grid(run_output):
    surface = run_output["surface"]

    assert surface["T_years"].nunique() == run_output["quotes"]["T_years"].nunique()
    assert surface["moneyness"].min() == pytest.approx(0.8) and surface["moneyness"].max() == pytest.approx(1.2)
    assert surface["implied_vol"].notna().all()


def test_an_empty_chain_stops_with_a_clear_message(monkeypatch, table):
    monkeypatch.setattr(main, "load_or_download_iv_table", lambda: (table.iloc[0:0], SPOT, RATE, DIVIDEND, "TEST"))

    with pytest.raises(RuntimeError, match="horario de mercado"):
        main.run()


def test_charts_and_dashboard_are_written_to_a_temporary_folder(run_output, tmp_path, monkeypatch):
    monkeypatch.setattr(visualize, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(dashboard, "OUTPUTS_DIR", tmp_path)

    visualize.plot_smiles(run_output["quotes"], 4)
    path = dashboard.build_dashboard(run_output, 4)

    assert (tmp_path / "smiles.png").stat().st_size > 0
    assert "Heston Model Calibration" in path.read_text(encoding="utf-8")
