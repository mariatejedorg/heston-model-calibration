"""La superficie de mercado a la que se calibra: la misma que construye el proyecto 6.

Se reutilizan, cargados por ruta y sin modificarlos, su descarga de la cadena de opciones,
su limpieza (liquidez, moneyness, solo contratos fuera de dinero, sin vencimientos de pocos
días) y su inversión de Black-Scholes contrato a contrato. Este módulo solo añade una caché
de un día de la tabla resultante y la selección de vencimientos para calibrar.
"""

import importlib.util
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

_PROJECT6 = Path(__file__).resolve().parents[2] / "proyecto-6-opciones-volatilidad-implicita"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CACHE_MAX_AGE = timedelta(days=1)


def load_project6_module(subfolder: str, module_filename: str, module_alias: str):
    """Carga un módulo del proyecto 6 por ruta. Retira y restaura las entradas "config" de
    sys.modules y deja sys.path exactamente como estaba: los módulos del proyecto 6 añaden su
    propia carpeta a sys.path al importarse, y no debe quedar ahí después."""
    module_path = _PROJECT6 / subfolder / module_filename
    saved_path = list(sys.path)
    saved_config = {n: m for n, m in sys.modules.items() if n == "config" or n.startswith("config.")}
    for name in saved_config:
        del sys.modules[name]

    sys.path.insert(0, str(module_path.parent))
    try:
        spec = importlib.util.spec_from_file_location(module_alias, module_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved_path
        for name in [n for n in sys.modules if n == "config" or n.startswith("config.")]:
            del sys.modules[name]
        sys.modules.update(saved_config)
    return module


def download_iv_table() -> tuple[pd.DataFrame, float, float, float, str]:
    """Descarga la cadena real con el código del proyecto 6 y devuelve su tabla de volatilidad
    implícita, el spot, el tipo libre de riesgo, el dividendo y el ticker."""
    options_config = load_project6_module("config", "options.py", "proyecto6_options_config")
    data6 = load_project6_module("src", "data.py", "proyecto6_data")
    surface6 = load_project6_module("src", "surface.py", "proyecto6_surface")

    spot = data6.get_spot_price()
    chain = data6.clean_chain(data6.get_option_chain(), spot)
    table = surface6.build_iv_table(chain, spot, options_config.RISK_FREE_RATE)
    return table, spot, options_config.RISK_FREE_RATE, options_config.DIVIDEND_YIELD, options_config.TICKER


def load_or_download_iv_table() -> tuple[pd.DataFrame, float, float, float, str]:
    """Usa data/iv_table.csv si tiene menos de un día; si no, descarga, y solo recurre a la
    caché vieja si la descarga falla. Spot, tipo, dividendo y ticker viajan en la propia tabla
    para que una caché vieja nunca se mezcle con un spot de hoy."""
    DATA_DIR.mkdir(exist_ok=True)
    cache_path = DATA_DIR / "iv_table.csv"

    def from_cache() -> tuple[pd.DataFrame, float, float, float, str]:
        table = pd.read_csv(cache_path)
        first = table.iloc[0]
        return table, float(first["spot"]), float(first["rate"]), float(first["dividend"]), str(first["ticker"])

    if cache_path.exists() and datetime.now() - datetime.fromtimestamp(cache_path.stat().st_mtime) < CACHE_MAX_AGE:
        return from_cache()

    try:
        table, spot, rate, dividend, ticker = download_iv_table()
    except Exception:
        if cache_path.exists():
            return from_cache()
        raise

    table.assign(spot=spot, rate=rate, dividend=dividend, ticker=ticker).to_csv(cache_path, index=False)
    return table, spot, rate, dividend, ticker


def select_expiries(table: pd.DataFrame, min_days: int, max_days: int, max_expiries: int) -> pd.DataFrame:
    """Contratos de los ``max_expiries`` vencimientos mejor poblados entre ``min_days`` y
    ``max_days`` días naturales, ordenados por vencimiento y strike."""
    days = table["T_years"] * 365
    in_range = table[(days >= min_days) & (days <= max_days)]
    counts = in_range.groupby("expiration").size().sort_values(ascending=False)
    chosen = counts.index[:max_expiries]
    selected = in_range[in_range["expiration"].isin(chosen)]
    return selected.sort_values(["T_years", "strike"]).reset_index(drop=True)
