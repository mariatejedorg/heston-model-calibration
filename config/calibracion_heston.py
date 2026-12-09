"""Parámetros de la calibración de Heston. El subyacente, el tipo libre de riesgo y los filtros
de la cadena de opciones no se configuran aquí: los fija el proyecto 6, que este proyecto
reutiliza tal cual para calibrar exactamente a la misma superficie que allí se construye.
"""

# Vencimiento más corto que entra en la calibración, en días naturales. Por debajo de dos
# semanas los precios están dominados por el spread bid-ask y por saltos que Heston (sin
# saltos) no puede explicar.
MIN_DAYS_TO_EXPIRY = 14

# Vencimiento más largo que entra en la calibración, en días naturales.
MAX_DAYS_TO_EXPIRY = 400

# Número de vencimientos usados como máximo (los mejor poblados dentro del rango anterior).
MAX_EXPIRIES = 8

# Puntos de partida de la búsqueda global antes del refinamiento local.
N_STARTS = 8

# Semilla de la secuencia de Sobol de puntos de partida.
SEED = 0

# Número de vencimientos que se dibujan en la comparación de sonrisas del dashboard.
SMILES_TO_PLOT = 4

# Validación Monte Carlo del precio por Fourier con los parámetros calibrados.
MC_PATHS = 200000
MC_STEPS = 200
