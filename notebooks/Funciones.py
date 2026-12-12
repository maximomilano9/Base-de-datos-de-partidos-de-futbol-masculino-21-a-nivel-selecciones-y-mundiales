
import matplotlib.pyplot as plt
import empiricaldist
import sqlite3
import scipy.stats

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import chi2

# ----------------------------------------------------------------------------
# Obtener Dataframes con querys
# ----------------------------------------------------------------------------

def obtener_teams_master():
  query = "SELECT * FROM teams_master"
  conn = sqlite3.connect("../data/Datos_Limpios.db")
  tm = pd.read_sql_query(query, conn)
  return tm

def obtener_elo_ratings():
  query = "SELECT * FROM eloratings_clean"
  conn = sqlite3.connect("../data/Datos_Limpios.db")
  elo_ratings = pd.read_sql_query(query, conn)
  return elo_ratings

def obtener_teams_aliases():
  query = "SELECT * FROM team_aliases"
  conn = sqlite3.connect("../data/Datos_Limpios.db")
  ta = pd.read_sql_query(query, conn)
  return ta

def obtener_world_cup_matches():
  query = "SELECT * FROM world_cup_matches"
  conn = sqlite3.connect("../data/Datos_Limpios.db")
  wcm = pd.read_sql_query(query, conn)
  return wcm

def obtener_results_shootouts():
  query = "SELECT * FROM results_shootouts"
  conn = sqlite3.connect("../data/Datos_Limpios.db")
  rs = pd.read_sql_query(query, conn)
  return rs

def obtener_tournament_master():
  query = "SELECT * FROM tournament_master"
  conn = sqlite3.connect("../data/Datos_Limpios.db")
  ttm = pd.read_sql_query(query, conn)
  return ttm

# ----------------------------------------------------------------------------
# Obtener Resultado en 90 minutos
# ----------------------------------------------------------------------------


def resultado_desde_marcador(home_score, away_score):
    """Resultado a partir del marcador (sin tanda de penales). Verifica antes si
    home_score/away_score son a los 90' o incluyen alargue."""
    hs, as_ = np.asarray(home_score), np.asarray(away_score)
    return np.select([hs > as_, hs < as_], ["home team win", "away team win"], default="draw")



# ----------------------------------------------------------------------------
# Comparaciones y predicciones de modelos
# ----------------------------------------------------------------------------
from sklearn.metrics import log_loss
from sklearn.metrics import accuracy_score

def obtener_predicciones(modelo, probabilidades, test):
    predicciones = test[
        ["match_id", "date", "home_team", "away_team", "RPT"]
    ].copy()

    predicciones["p_away"] = probabilidades[0].values
    predicciones["p_draw"] = probabilidades[1].values
    predicciones["p_home"] = probabilidades[2].values

    # Predicción de cada modelo
    predicciones["prediccion"] = (
        probabilidades.idxmax(axis=1)
        .map(modelo.model._ynames_map)
        .values
    )

    # Acierto de la predicción
    predicciones["correcta"] = (
        predicciones["prediccion"] == predicciones["RPT"]
    )

    # Probabilidad asignada al resultado real
    columna_resultado = {
        "away team win": "p_away",
        "draw": "p_draw",
        "home team win": "p_home"
    }

    predicciones["p_real"] = [
        predicciones.iloc[i][columna_resultado[resultado]]
        for i, resultado in enumerate(predicciones["RPT"])
    ]


    return predicciones

def evaluar_modelo(predicciones):
    clases = ["away team win", "draw", "home team win"]

    y_real = predicciones["RPT"]
    y_pred = predicciones["prediccion"]

    accuracy = accuracy_score(y_real, y_pred)

    probabilidades = predicciones[
            ["p_away", "p_draw", "p_home"]
        ].to_numpy()

    perdida_log = log_loss(
        y_real,
        probabilidades,
        labels=clases
    )

    return {
        "accuracy": accuracy,
        "log_loss": perdida_log
    }

def comparar_modelos(predicciones_modelos):
    comparacion = pd.DataFrame({
    nombre: evaluar_modelo(predicciones)
    for nombre, predicciones in predicciones_modelos.items()}).T
    display(comparacion)

# ----------------------------------------------------------------------------
# Criterios en muestra: AIC / BIC / AICc / LRT
# ----------------------------------------------------------------------------

def criterios(llf, k, n):
    aic = 2 * k - 2 * llf
    return {
        "k": k,
        "llf": llf,
        "AIC": aic,
        "AICc": aic + 2 * k * (k + 1) / (n - k - 1) if n - k - 1 > 0 else np.nan,
        "BIC": k * np.log(n) - 2 * llf,
    }
 
 
def lrt(llf_chico, k_chico, llf_grande, k_grande):
    """Test de razon de verosimilitud entre modelos ANIDADOS (mismas filas)."""
    lr = 2 * (llf_grande - llf_chico)
    gl = k_grande - k_chico
    return {"LR": lr, "gl": gl, "p": chi2.sf(lr, gl)}

# ----------------------------------------------------------------------------
# Rolling origin (ventana expansiva, cortes en limites de fecha)
# ----------------------------------------------------------------------------


def a_codigos(y):
    """'result' (texto) -> 0/1/2."""
    codigos = np.asarray(pd.Categorical(y, categories=CLASES).codes, dtype=int)
    if (codigos < 0).any():
        raise ValueError("Hay valores de result fuera de CLASES")
    return codigos

def cortes_rolling(fechas, n_ini=30, n_bloque=10):
    """Lista de (i, j): entrena con filas [:i], testea con [i:j]. Los cortes
    caen siempre entre fechas distintas (nunca se parte un mismo dia)."""
    fechas = np.asarray(fechas)
    n, i, cortes = len(fechas), n_ini, []
    while i < n:
        while i < n and fechas[i] == fechas[i - 1]:
            i += 1
        if i >= n:
            break
        j = min(i + n_bloque, n)
        while j < n and fechas[j] == fechas[j - 1]:
            j += 1
        cortes.append((i, j))
        i = j
    return cortes


def columnas_p(pred):
    return pred[["p_away", "p_draw", "p_home"]].to_numpy()

 
def rolling_origin(df, cols, fabrica_modelo, n_ini=30, n_bloque=10,
                   col_y="RPT", col_fecha="date"):
    """Predicciones fuera de muestra, pooled. `fabrica_modelo` es un callable que
    devuelve un modelo nuevo, p.ej. lambda: OrdinalRidge(lam=1)."""
    df = df.sort_values(col_fecha, kind="stable").reset_index(drop=True)
    y = a_codigos(df[col_y])
    X = df[cols].to_numpy(float)
    partes = []
    for k, (i, j) in enumerate(cortes_rolling(df[col_fecha].to_numpy(), n_ini, n_bloque)):
        modelo = fabrica_modelo().fit(X[:i], y[:i])
        t = df.iloc[i:j].copy()
        t[["p_away", "p_draw", "p_home"]] = modelo.predict_proba(X[i:j])
        t["y"], t["fold"] = y[i:j], k
        partes.append(t)
    return pd.concat(partes, ignore_index=True)


# ----------------------------------------------------------------------------
# Bootstrap (para intervalos de confianza y estimar coeficientes)
# ----------------------------------------------------------------------------
def _indices_bootstrap(n, B, rng, grupos=None):
    if grupos is None:
        return list(rng.integers(0, n, size=(B, n)))
    grupos = np.asarray(grupos)
    por_grupo = [np.flatnonzero(grupos == g) for g in np.unique(grupos)]
    out = []
    for _ in range(B):
        elegidos = rng.integers(0, len(por_grupo), len(por_grupo))
        out.append(np.concatenate([por_grupo[e] for e in elegidos]))
    return out
 
 
def ic_media(valores, B=5000, seed=0, grupos=None, nivel=0.95):
    """Media y IC por percentiles. Con `grupos` (p.ej. la fecha o el equipo)
    remuestrea grupos enteros (bootstrap por bloques)."""
    v = np.asarray(valores, float)
    rng = np.random.default_rng(seed)
    medias = np.array([v[idx].mean() for idx in _indices_bootstrap(len(v), B, rng, grupos)])
    a = (1 - nivel) / 2
    lo, hi = np.quantile(medias, [a, 1 - a])
    return float(v.mean()), float(lo), float(hi)
 
 
def ic_diferencia(perdida_a, perdida_b, **kw):
    """IC de mean(a - b) con bootstrap pareado. Si el IC no contiene 0, hay
    evidencia de que los modelos difieren (a < b => a es mejor)."""
    return ic_media(np.asarray(perdida_a, float) - np.asarray(perdida_b, float), **kw)
 
 
def ic_accuracy_wilson(aciertos, nivel=0.95):
    """Proporcion de aciertos con intervalo de Wilson (sin dependencias extra)."""
    from scipy.stats import norm
 
    aciertos = np.asarray(aciertos, bool)
    n, p = len(aciertos), aciertos.mean()
    z = norm.ppf(1 - (1 - nivel) / 2)
    centro = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    mitad = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(p), float(centro - mitad), float(centro + mitad)
 
 
def bootstrap_coeficientes(X, y, cols, fabrica_modelo, B=1000, seed=0):
    """Estabilidad de los coeficientes (modelo con .coef_, p.ej. OrdinalRidge).
    Coeficientes en unidades de desvio estandar. Ojo: con penalizacion el IC es
    del estimador penalizado (sesgado hacia 0): sirve para estabilidad/signo."""
    X, y = np.asarray(X, float), np.asarray(y, int)
    rng = np.random.default_rng(seed)
    n = len(y)
    base = fabrica_modelo().fit(X, y).coef_
    reps = []
    for _ in range(B):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 3:
            continue
        reps.append(fabrica_modelo().fit(X[idx], y[idx]).coef_)
    C = np.array(reps)
    return pd.DataFrame({
        "coef": base,
        "ic_2.5%": np.quantile(C, 0.025, axis=0),
        "ic_97.5%": np.quantile(C, 0.975, axis=0),
        "frac_mismo_signo": (np.sign(C) == np.sign(base)).mean(axis=0),
    }, index=cols)

# ----------------------------------------------------------------------------
# Plots, y gama de colores (pmf, pdf, graficos de torta, de barras)
# ----------------------------------------------------------------------------

from empiricaldist import Pmf
from scipy.stats import gaussian_kde

def establecer_parametros_de_colores():
    plt.rcParams.update({
    "figure.facecolor": "#121314",
    "axes.facecolor": "#121314",
    "axes.edgecolor": "#FFFFFF",
    "axes.labelcolor": "#FFFFFF",
    "text.color": "#FFFFFF",
    "xtick.color": "#FFFFFF",
    "ytick.color": "#FFFFFF",
    "grid.color": "#2B2B2B",
    "lines.color": "#FFFFFF"
     })

def make_pmf(sample, low, high):
    kde = gaussian_kde(sample)
    qs = np.linspace(low, high, 201)
    ps = kde(qs)
    return Pmf(ps, qs)

# ----------------------------------------------------------------------------
# Obtener datos para entrenamiento
# ----------------------------------------------------------------------------

def construir_variables_wcm(wcm_sub, team_id):

    wcm_sub = wcm_sub.copy()

    wcm_sub["posicion"] = np.where(
        wcm_sub["home_team_id"] == team_id,
        "home_team",
        "away_team"
    )

    wcm_sub["goles_anotados"] = np.where(
        wcm_sub["posicion"] == "home_team",
        wcm_sub["home_score"],
        wcm_sub["away_score"]
    )

    wcm_sub["goles_recibidos"] = np.where(
        wcm_sub["posicion"] == "home_team",
        wcm_sub["away_score"],
        wcm_sub["home_score"]
    )

    wcm_sub["xg"] = np.where(
        wcm_sub["posicion"] == "home_team",
        wcm_sub["home_xg"],
        wcm_sub["away_xg"]
    )

    wcm_sub["sot"] = np.where(
        wcm_sub["posicion"] == "home_team",
        wcm_sub["home_sot"],
        wcm_sub["away_sot"]
    )

    wcm_sub["posesion"] = np.where(
        wcm_sub["posicion"] == "home_team",
        wcm_sub["home_possession"],
        wcm_sub["away_possession"]
    )

    wcm_sub["shots"] = np.where(
        wcm_sub["posicion"] == "home_team",
        wcm_sub["home_shots"],
        wcm_sub["away_shots"]
    )

    wcm_sub["victoria"] = (
        wcm_sub["goles_anotados"] > wcm_sub["goles_recibidos"]
    ).astype(int)

    wcm_sub["derrota"] = (
        wcm_sub["goles_anotados"] < wcm_sub["goles_recibidos"]
    ).astype(int)

    avg_goles_anotados = wcm_sub["goles_anotados"].mean()
    avg_goles_recibidos = wcm_sub["goles_recibidos"].mean()
    avg_xg = wcm_sub["xg"].mean()
    avg_sot = wcm_sub["sot"].mean()
    avg_posesion = wcm_sub["posesion"].mean()
    avg_shots = wcm_sub["shots"].mean()
    avg_victorias = wcm_sub["victoria"].mean()
    avg_derrotas = wcm_sub["derrota"].mean()

    return (
        avg_goles_anotados,
        avg_goles_recibidos,
        avg_victorias,
        avg_derrotas,
        avg_xg,
        avg_sot,
        avg_posesion,
        avg_shots,
    )
def construir_variables_rs(rs_sub, team_id):

    rs_sub = rs_sub.copy()

    rs_sub["posicion"] = np.where(
        rs_sub["home_team_id"] == team_id,
        "home_team",
        "away_team"
    )

    rs_sub["goles_anotados"] = np.where(
        rs_sub["posicion"] == "home_team",
        rs_sub["home_score"],
        rs_sub["away_score"]
    )

    rs_sub["goles_recibidos"] = np.where(
        rs_sub["posicion"] == "home_team",
        rs_sub["away_score"],
        rs_sub["home_score"]
    )


    rs_sub["victoria"] = (
        rs_sub["goles_anotados"] > rs_sub["goles_recibidos"]
    ).astype(int)

    rs_sub["derrota"] = (
        rs_sub["goles_anotados"] < rs_sub["goles_recibidos"]
    ).astype(int)

    avg_goles_anotados = rs_sub["goles_anotados"].mean()
    avg_goles_recibidos = rs_sub["goles_recibidos"].mean()
    avg_victorias = rs_sub["victoria"].mean()
    avg_derrotas = rs_sub["derrota"].mean()

    return (
        avg_goles_anotados,
        avg_goles_recibidos,
        avg_victorias,
        avg_derrotas
    )

def conseguir_elo(home_team_id, away_team_id, fecha, elo_ratings):
    elo_ratings_valido = elo_ratings[elo_ratings["date"] < fecha]

    elo_ratings_home = elo_ratings_valido[elo_ratings_valido["team_id"] == home_team_id]
    home_team_rating = elo_ratings_home.tail(1)["rating"].iloc[0]

    elo_ratings_away = elo_ratings_valido[elo_ratings_valido["team_id"] == away_team_id]
    away_team_rating = elo_ratings_away.tail(1)["rating"].iloc[0]

    return home_team_rating, away_team_rating

def obtener_partidos_wcm(fecha, equipo_id, wcm):
    subconjunto = wcm[
        (wcm["date"].dt.year == fecha.year) &
        (wcm["date"] < fecha) &
        (
            (wcm["home_team_id"] == equipo_id) |
            (wcm["away_team_id"] == equipo_id)
        )
    ]

    return subconjunto

def obtener_partidos_rs(fecha, equipo_id, rs):
    subconjunto = rs[
        (rs["date"] < fecha) &
        (rs["tournament_id"] != 1) &
        (
            (rs["home_team_id"] == equipo_id) |
            (rs["away_team_id"] == equipo_id)
        )
    ].tail(10)

    return subconjunto


# ----------------------------------------------------------------------------
# Comparar modelos
# ----------------------------------------------------------------------------

class Frecuencias:
    """Baseline: siempre devuelve las frecuencias de clase del train."""
 
    def fit(self, X, y):
        n = len(y)
        self.p_ = (np.bincount(np.asarray(y, int), minlength=3) + 1.0) / (n + 3.0)
        return self
 
    def predict_proba(self, X):
        return np.tile(self.p_, (len(X), 1))

def tabla_metricas(preds, baseline):
    """preds: dict nombre -> salida de rolling_origin (mismas filas).
    Agrega skill score (1 - metrica/metrica_baseline) para log_loss, brier y rps."""
    filas = {nombre: evaluar(columnas_p(p), p["y"]) for nombre, p in preds.items()}
    t = pd.DataFrame(filas).T
    for m in ["log_loss", "brier", "rps"]:
        t[f"skill_{m}"] = 1 - t[m] / t.loc[baseline, m]
    return t



def anfitrion_firmado(home_es_anfitrion, away_es_anfitrion):
    """Variable antisimetrica de localia: +1 si el anfitrion figura como home,
    -1 si figura como away, 0 si la sede es neutral. Reemplaza a home_local y
    away_local por una sola columna."""
    return np.asarray(home_es_anfitrion, int) - np.asarray(away_es_anfitrion, int)