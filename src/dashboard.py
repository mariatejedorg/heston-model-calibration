"""Dashboard HTML interactivo con Plotly: un único archivo en outputs/, con los colores y la
estructura del resto de dashboards del portfolio."""

from datetime import datetime
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio

from visualize import smile_expiries

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"

BLUE, ORANGE, GREEN, RED = "#2a78d6", "#e3a648", "#1baf7a", "#e34948"
SURFACE, PAGE_PLANE = "#fcfcfb", "#f9f9f7"
INK_PRIMARY, INK_SECONDARY, INK_MUTED = "#0b0b0b", "#52514e", "#898781"
GRIDLINE, BASELINE, BORDER = "#e1e0d9", "#c3c2b7", "rgba(11,11,11,0.10)"
FONT_FAMILY = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def _layout(title: str, **extra) -> dict:
    layout = dict(
        title=dict(text=title, font=dict(family=FONT_FAMILY, size=15, color=INK_PRIMARY)),
        font=dict(family=FONT_FAMILY, size=12, color=INK_SECONDARY),
        paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        legend=dict(font=dict(color=INK_SECONDARY, size=11), bgcolor="rgba(0,0,0,0)"),
        margin=dict(l=55, r=30, t=50, b=45),
    )
    layout.update(extra)
    return layout


def _axis(**extra) -> dict:
    axis = dict(gridcolor=GRIDLINE, linecolor=BASELINE, tickfont=dict(color=INK_MUTED, size=11),
                title_font=dict(color=INK_SECONDARY, size=12), zeroline=False)
    axis.update(extra)
    return axis


def _smiles_figure(quotes, how_many: int) -> go.Figure:
    fig = go.Figure()
    palette = [BLUE, GREEN, ORANGE, RED, "#7a5af5", "#4a4a4a"]
    for color, expiry in zip(palette, smile_expiries(quotes, how_many)):
        smile = quotes[quotes["expiration"] == expiry].sort_values("strike")
        fig.add_trace(go.Scatter(x=smile["strike"], y=smile["implied_vol"] * 100, mode="markers",
                                 marker=dict(color=color, size=7), name=f"Mercado {expiry}"))
        fig.add_trace(go.Scatter(x=smile["strike"], y=smile["model_vol"] * 100, mode="lines",
                                 line=dict(color=color, width=2), name=f"Heston {expiry}"))
    fig.update_layout(**_layout("Sonrisa de mercado (puntos) frente a Heston calibrado (líneas)",
                                xaxis=_axis(title="Strike"), yaxis=_axis(title="Volatilidad implícita (%)"), height=440))
    return fig


def _error_figure(quotes) -> go.Figure:
    error = (quotes["model_vol"] - quotes["implied_vol"]) * 100
    fig = go.Figure(go.Scatter(x=quotes["strike"], y=error, mode="markers",
                               marker=dict(color=quotes["T_years"], colorscale="Viridis", size=7,
                                           colorbar=dict(title="T (años)")),
                               text=quotes["expiration"], name="Error"))
    fig.add_hline(y=0, line=dict(color=BASELINE))
    fig.update_layout(**_layout("Error por contrato (modelo - mercado)", xaxis=_axis(title="Strike"),
                                yaxis=_axis(title="Puntos de volatilidad"), height=380, showlegend=False))
    return fig


def _surface_figure(surface) -> go.Figure:
    grid = surface.pivot(index="T_years", columns="moneyness", values="implied_vol")
    fig = go.Figure(go.Surface(x=grid.columns, y=grid.index, z=grid.to_numpy() * 100, colorscale="Viridis",
                               colorbar=dict(title="IV (%)")))
    fig.update_layout(**_layout("Superficie de volatilidad del modelo calibrado",
                                scene=dict(xaxis_title="Strike / spot", yaxis_title="Vencimiento (años)",
                                           zaxis_title="Volatilidad implícita (%)"), height=520))
    return fig


def _tile(label: str, value: str, sublabel: str) -> str:
    return (f'<div class="tile"><div class="tile-label">{label}</div>'
            f'<div class="tile-value">{value}</div><div class="tile-sublabel">{sublabel}</div></div>')


def build_dashboard(out: dict, how_many: int) -> Path:
    """Escribe outputs/dashboard.html: parámetros, ajuste frente a volatilidad plana, sonrisas,
    errores y superficie del modelo."""
    p, quotes, mc = out["result"].params, out["quotes"], out["mc_check"]
    tiles = "".join([
        _tile("Error Heston", f"{out['result'].rmse_vol * 100:.2f}", "puntos de volatilidad (RMSE)"),
        _tile("Error vol. plana", f"{out['flat_rmse'] * 100:.2f}", f"puntos, con σ = {out['flat_vol']:.1%}"),
        _tile("rho", f"{p.rho:+.2f}", "correlación precio-varianza"),
        _tile("Vol. de hoy / largo plazo", f"{p.v0 ** 0.5:.1%} / {p.theta ** 0.5:.1%}", "raíz de v0 y theta"),
        _tile("kappa · sigma", f"{p.kappa:.2f} · {p.sigma:.2f}", "reversión · vol de la varianza"),
        _tile("Feller", "se cumple" if p.feller_satisfied() else "no se cumple", "2·kappa·theta > sigma²"),
    ])
    figures = [("Sonrisas", _smiles_figure(quotes, how_many)), ("Error por contrato", _error_figure(quotes)),
               ("Superficie del modelo", _surface_figure(out["surface"]))]
    cards = "".join(
        f'<div class="card"><h2>{title}</h2>'
        f'{pio.to_html(fig, full_html=False, include_plotlyjs="cdn" if i == 0 else False, config={"displaylogo": False})}</div>'
        for i, (title, fig) in enumerate(figures)
    )
    page = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Proyecto 17 — Heston Model Calibration</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: {FONT_FAMILY}; margin: 0; background: {PAGE_PLANE}; color: {INK_PRIMARY}; }}
  .wrap {{ max-width: 1080px; margin: 0 auto; padding: 0 24px 64px; }}
  .hero {{ background: linear-gradient(135deg, #3b1d5a 0%, #7a5af5 100%); color: #fff; padding: 48px 24px 40px; margin-bottom: 28px; }}
  .hero-inner {{ max-width: 1080px; margin: 0 auto; }}
  .hero h1 {{ font-size: 1.75rem; margin: 0 0 8px; font-weight: 700; }}
  .hero p {{ margin: 0; color: rgba(255,255,255,0.85); font-size: 0.95rem; }}
  .hero .meta {{ margin-top: 18px; font-size: 0.8rem; color: rgba(255,255,255,0.65); }}
  .tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 14px; margin: 0 0 28px; }}
  .tile {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 10px; padding: 16px 18px; }}
  .tile-label {{ font-size: 0.72rem; color: {INK_MUTED}; text-transform: uppercase; letter-spacing: 0.04em; }}
  .tile-value {{ font-size: 1.45rem; font-weight: 700; margin: 6px 0 2px; }}
  .tile-sublabel {{ font-size: 0.8rem; color: {INK_SECONDARY}; }}
  .card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 12px; padding: 24px; margin-bottom: 22px; }}
  .card h2 {{ font-size: 1.05rem; margin: 0 0 16px; font-weight: 600; }}
  footer {{ text-align: center; font-size: 0.78rem; color: {INK_MUTED}; padding-top: 8px; }}
</style>
</head>
<body>
<div class="hero"><div class="hero-inner">
  <h1>Heston Model Calibration</h1>
  <p>Volatilidad estocástica calibrada a la sonrisa real de {out['ticker']} ({len(quotes)} contratos, {quotes['expiration'].nunique()} vencimientos), con la superficie del proyecto 6.</p>
  <div class="meta">Spot {out['spot']:.2f} · Monte Carlo ATM a {mc['maturity']:.2f} años: Fourier {mc['fourier']:.3f} frente a MC {mc['mc']:.3f} ± {mc['standard_error']:.3f} · Última ejecución: {datetime.now().strftime("%d/%m/%Y %H:%M")}</div>
</div></div>
<div class="wrap">
<div class="tiles">{tiles}</div>
{cards}
<footer>Proyecto 17 · Roadmap Quant · Python (numpy, scipy, pandas, Plotly) · superficie y solver de volatilidad implícita del proyecto 6</footer>
</div>
</body>
</html>"""
    OUTPUTS_DIR.mkdir(exist_ok=True)
    out_path = OUTPUTS_DIR / "dashboard.html"
    out_path.write_text(page, encoding="utf-8")
    return out_path
