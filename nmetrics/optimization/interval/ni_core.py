from collections import Counter as _C, defaultdict
from functools import lru_cache
import itertools
import json
import math
import sqlite3
import numpy as np
import pandas as pd
from scipy.special import gammaln

#MAX_EXACT_COMBINATIONS_NI = 10_000_000
MAX_EXACT_COMBINATIONS_NI = 5^200
MONTE_CARLO_SAMPLES_NI = 1_000_000


def _get_streamlit_cache_data(ttl=3600):
    try:
        import streamlit as st
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx() is not None:
            return st.cache_data(ttl=ttl, show_spinner=False)
    except Exception:
        pass
    return lambda fn: fn


@_get_streamlit_cache_data(ttl=3600)
def get_macrostate_dictionary_ni(m_jueces: int, k_escala: int):
    """Recupera el diccionario de macroestados NI desde caché SQLite o lo construye."""
    try:
        conn = sqlite3.connect("n_metrics_cache.db")
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS macroestados_cache (
                metrica TEXT,
                m INTEGER,
                k INTEGER,
                data_json TEXT,
                PRIMARY KEY (metrica, m, k)
            )
        """)
        conn.commit()
        cursor.execute(
            "SELECT data_json FROM macroestados_cache WHERE metrica=? AND m=? AND k=?",
            ("NI", m_jueces, k_escala),
        )
        row = cursor.fetchone()
        conn.close()
        if row:
            data = json.loads(row[0])
            return {float(k): float(v) for k, v in data.items()}
    except Exception:
        pass

    return _build_macrostate_dictionary(m_jueces, k_escala)


def _acuerdo_desde_vector_ni(arr: np.ndarray, k_escala: int, max_sigma: float) -> float:
    if max_sigma <= 0.0 or arr.size <= 1:
        return 0.0
    sigma = float(np.std(arr))
    return max(0.0, 1.0 - (sigma / max_sigma))


@lru_cache(maxsize=64)
def _build_macrostate_dictionary(m_jueces: int, k_escala: int):
    """Genera pesos normalizados de macroestados NI sin overflow para m grande."""
    if m_jueces < 2 or k_escala < 1:
        return {0.0: 1.0}

    n_ext1 = m_jueces // 2
    n_ext2 = m_jueces - n_ext1
    mean_ext = (n_ext1 * 1.0 + n_ext2 * float(k_escala)) / m_jueces
    var_ext = (
        n_ext1 * (1.0 - mean_ext) ** 2 + n_ext2 * (float(k_escala) - mean_ext) ** 2
    ) / m_jueces
    max_sigma = math.sqrt(max(0.0, var_ext))
    if max_sigma <= 0.0:
        return {1.0: 1.0}

    total_comb = math.comb(m_jueces + k_escala - 2, m_jueces - 1)
    log_fact_m = float(math.lgamma(m_jueces + 1))

    # Camino exacto cuando el espacio de formas ancladas es manejable
    if total_comb <= MAX_EXACT_COMBINATIONS_NI:
        log_weights = defaultdict(list)
        formas_resto = itertools.combinations_with_replacement(range(k_escala), m_jueces - 1)

        for resto in formas_resto:
            max_val = resto[-1] if resto else 0
            desplazamientos = k_escala - max_val
            if desplazamientos <= 0:
                continue

            # Suma y suma de cuadrados sin crear tupla intermedia larga
            s1 = 0
            s2 = 0
            counts = {}
            for x in resto:
                s1 += x
                s2 += x * x
                counts[x] = counts.get(x, 0) + 1
            counts[0] = counts.get(0, 0) + 1

            variance = (s2 / m_jueces) - (s1 / m_jueces) ** 2
            sigma = math.sqrt(max(0.0, variance))
            acuerdo_key = round(max(0.0, 1.0 - (sigma / max_sigma)), 8)

            log_denom = sum(float(math.lgamma(c + 1)) for c in counts.values())
            log_peso = log_fact_m - log_denom + math.log(desplazamientos)
            log_weights[acuerdo_key].append(log_peso)

        if not log_weights:
            return {0.0: 1.0}

        log_totales = {}
        for acuerdo_key, logs in log_weights.items():
            m_max = max(logs)
            log_totales[acuerdo_key] = m_max + math.log(sum(math.exp(l - m_max) for l in logs))

        global_max = max(log_totales.values())
        return {k: math.exp(v - global_max) for k, v in log_totales.items()}

    # Respaldo Monte Carlo para paneles grandes con k moderado/alto (ej. m=300, k=10)
    rng = np.random.default_rng(42)
    muestras = rng.integers(1, k_escala + 1, size=(MONTE_CARLO_SAMPLES_NI, m_jueces))
    sigmas = np.std(muestras, axis=1)
    acuerdos = np.round(np.clip(1.0 - (sigmas / max_sigma), 0.0, 1.0), 8)
    uniq, counts = np.unique(acuerdos, return_counts=True)
    total = float(np.sum(counts))
    return {float(a): float(c) / total for a, c in zip(uniq, counts)}


def calcular_azar_termodinamico_ni(m_jueces: int, k_escala: int = 5):
    macro_dict = get_macrostate_dictionary_ni(m_jueces, k_escala)
    acuerdos = np.array(list(macro_dict.keys()), dtype=float)
    w_topologico = np.array(list(macro_dict.values()), dtype=float)

    sum_w = np.sum(w_topologico)
    if sum_w <= 0.0:
        return 0.0
    w_norm = w_topologico / sum_w
    mu_global = np.sum(w_norm * acuerdos)
    var_global = np.sum(w_norm * (acuerdos - mu_global) ** 2)
    sigma_global = np.sqrt(max(0.0, var_global))

    return float(np.sqrt(max(0.0, mu_global * (1.0 - sigma_global))))


def calcular_percentil_universal_ni(ni_empirico: float, m_jueces: int, k_escala: int = 5):
    macro_dict = get_macrostate_dictionary_ni(m_jueces, k_escala)
    agrupados = defaultdict(float)
    total_espacio = sum(macro_dict.values())
    if total_espacio <= 0.0:
        return 0.0

    for acuerdo, multiplicidad_ce in macro_dict.items():
        ni_val = float(np.sqrt(max(0.0, acuerdo)))
        agrupados[round(ni_val, 6)] += multiplicidad_ce

    ordenados = sorted(agrupados.items())
    percentiles = []
    acumulado = 0.0
    for ni_val, mult in ordenados:
        acumulado += mult
        percentiles.append({"ni": ni_val, "p_sup": acumulado / total_espacio})

    ni_lower = p_lower = ni_upper = p_upper = None
    for p in percentiles:
        if p["ni"] <= ni_empirico:
            ni_lower, p_lower = p["ni"], p["p_sup"]
    for p in reversed(percentiles):
        if p["ni"] >= ni_empirico:
            ni_upper, p_upper = p["ni"], p["p_sup"]

    if ni_lower is None:
        return 0.0
    if ni_upper is None:
        return 100.0
    if ni_lower == ni_upper:
        return float(p_lower * 100.0)

    p_interp = p_lower + (p_upper - p_lower) * (ni_empirico - ni_lower) / (ni_upper - ni_lower)
    return float(p_interp * 100.0)


def detectar_anomalias_ni(matriz_entrada, k_escala=5, umbral_sigma=1.0, ni_poblacional=None, modo="infra"):
    """Detecta anomalías NI usando log-multiplicidades para soportar m grande."""
    X = np.array(matriz_entrada, dtype=float)
    n_total, m = X.shape

    X_clip = np.clip(np.floor(X + 0.5), 1, k_escala)
    firmas = []
    for row in X_clip:
        counts_row = _C(int(v) for v in row if not np.isnan(v))
        firma_vector = tuple(counts_row.get(c, 0) for c in range(1, k_escala + 1))
        firmas.append(firma_vector)

    frec_macro = _C(firmas)
    n_total = len(firmas)

    # Log-multiplicidad: ln(Omega) = ln(m!) - sum(ln(c_i!))
    log_fact_m = float(math.lgamma(m + 1))
    log_omega_macro = {
        p: log_fact_m - sum(float(math.lgamma(c + 1)) for c in p)
        for p in frec_macro.keys()
    }
    max_log_om = max(log_omega_macro.values()) if log_omega_macro else 0.0
    rel_omega = {p: math.exp(lw - max_log_om) for p, lw in log_omega_macro.items()}
    total_rel_omega = sum(rel_omega.values()) or 1.0

    p_emp = {p: frec_macro[p] / n_total for p in frec_macro}
    p_azar = {p: rel_omega[p] / total_rel_omega for p in rel_omega}

    eps = 1e-12
    sobre_rep = {p: (p_emp[p] + eps) / (p_azar[p] + eps) for p in p_emp}

    m_valid_arr = np.sum(~np.isnan(X_clip), axis=1)
    n_ext1 = m_valid_arr // 2
    n_ext2 = m_valid_arr - n_ext1
    safe_m = np.where(m_valid_arr == 0, 1, m_valid_arr)
    mean_ext = (n_ext1 * 1 + n_ext2 * k_escala) / safe_m
    var_ext = (
        n_ext1 * (1 - mean_ext) ** 2 + n_ext2 * (k_escala - mean_ext) ** 2
    ) / safe_m
    max_sigma_row = np.where(m_valid_arr > 1, np.sqrt(var_ext), np.nan)
    sigma_row = np.nanstd(X_clip, axis=1)
    A_local = np.where(max_sigma_row > 0, 1.0 - (sigma_row / max_sigma_row), np.nan)

    valid = ~np.isnan(A_local)
    if not np.any(valid):
        return pd.DataFrame(), np.nan, np.nan, (np.nan, np.nan)

    NI_tupla = np.sqrt(np.clip(A_local, 0.0, 1.0))

    if ni_poblacional is None:
        tuplas = [tuple(int(v) for v in row) for row in X_clip]
        dict_estados = dict(_C(tuplas))
        _, ni_pob, _, _ = calcular_estadisticas_ni_unificada(
            dict_estados, k_escala, replicas=200
        )
        ni_poblacional = ni_pob

    sobre_rep_arr = np.array([sobre_rep[f] for f in firmas], dtype=float)
    log_sobre = np.log10(sobre_rep_arr + eps)

    media_log = float(np.mean(log_sobre[valid]))
    std_log = float(np.std(log_sobre[valid]))
    if std_log < 1e-12:
        std_log = 1e-12

    z_sobre = (log_sobre - media_log) / std_log

    if modo == "infra":
        anomalo = valid & (z_sobre < -umbral_sigma)
    elif modo == "supra":
        anomalo = valid & (z_sobre > umbral_sigma)
    else:
        anomalo = valid & (np.abs(z_sobre) > umbral_sigma)

    df_anomalias = pd.DataFrame({
        "Sujeto_ID": np.arange(1, n_total + 1),
        "Acuerdo_Local": A_local,
        "NI_Tupla": NI_tupla,
        "Macroestado": firmas,
        "Frecuencia": [frec_macro[f] for f in firmas],
        "P_Empirica": [p_emp[f] for f in firmas],
        "P_Azar": [p_azar[f] for f in firmas],
        "Sobre_Rep": sobre_rep_arr,
        "Z_Sobre": z_sobre,
        "Es_Anomalo": anomalo,
    })

    if modo == "infra":
        z_min, z_max = -umbral_sigma, None
    elif modo == "supra":
        z_min, z_max = None, umbral_sigma
    else:
        z_min, z_max = -umbral_sigma, umbral_sigma

    return df_anomalias, float(ni_poblacional), std_log, (z_min, z_max)


def calcular_estadisticas_ni_unificada(dict_estados, k_escala, replicas=1000):
    estados_lista = list(dict_estados.keys())
    f_t = np.array(list(dict_estados.values()), dtype=float)
    n_total = int(np.sum(f_t))

    X_estados = np.array([list(e) for e in estados_lista], dtype=float)
    num_estados, _ = X_estados.shape

    m_valid = np.sum(~np.isnan(X_estados), axis=1)
    n_ext1 = m_valid // 2
    n_ext2 = m_valid - n_ext1
    safe_m = np.where(m_valid == 0, 1, m_valid)
    mean_ext = (n_ext1 * 1 + n_ext2 * k_escala) / safe_m
    var_ext = (
        n_ext1 * (1 - mean_ext) ** 2 + n_ext2 * (k_escala - mean_ext) ** 2
    ) / safe_m
    max_sigma = np.where(m_valid > 1, np.sqrt(var_ext), np.nan)

    sigma_row = np.nanstd(X_estados, axis=1)
    acuerdo = np.where(max_sigma > 0, 1.0 - (sigma_row / max_sigma), 0.0)
    acuerdo = np.nan_to_num(acuerdo, nan=0.0)

    w_muestra = f_t / max(n_total, 1)
    mu_m = np.dot(w_muestra, acuerdo)
    var_m = np.maximum(np.dot(w_muestra, acuerdo ** 2) - mu_m ** 2, 0.0)
    ni_muestra = np.sqrt(np.maximum(mu_m * (1.0 - np.sqrt(var_m)), 0.0))

    k_range = np.arange(1, k_escala + 1)
    distancia = np.abs(X_estados[:, :, np.newaxis] - k_range[np.newaxis, np.newaxis, :])
    counts = np.nansum(np.maximum(0.0, 1.0 - distancia), axis=1)

    counts_rounded = np.round(counts, 4)
    _, inverse_idx = np.unique(counts_rounded, axis=0, return_inverse=True)

    f_M = np.zeros(int(np.max(inverse_idx)) + 1)
    np.add.at(f_M, inverse_idx, f_t)
    f_M_mapped = f_M[inverse_idx]

    log_omega = gammaln(m_valid + 1) - np.sum(gammaln(counts + 1), axis=1)
    omega_teorico = np.exp(log_omega - np.max(log_omega))

    w_pob_unnorm = np.where(
        (m_valid > 1) & (f_M_mapped > 0), f_t * (omega_teorico / f_M_mapped), 0.0
    )
    sum_wpob = np.sum(w_pob_unnorm)
    w_pob = (
        w_pob_unnorm / sum_wpob
        if sum_wpob > 0
        else np.ones(num_estados) / max(num_estados, 1)
    )

    mu_p = np.dot(w_pob, acuerdo)
    var_p = np.maximum(np.dot(w_pob, acuerdo ** 2) - mu_p ** 2, 0.0)
    ni_poblacion = np.sqrt(np.maximum(mu_p * (1.0 - np.sqrt(var_p)), 0.0))

    acuerdos_unicos, inverse_acuerdo = np.unique(np.round(acuerdo, 8), return_inverse=True)
    w_pob_grouped = np.zeros(len(acuerdos_unicos))
    np.add.at(w_pob_grouped, inverse_acuerdo, w_pob)
    w_pob_grouped = np.clip(w_pob_grouped, 0.0, 1.0)
    if np.sum(w_pob_grouped) > 0:
        w_pob_grouped /= np.sum(w_pob_grouped)
    else:
        w_pob_grouped = np.ones(len(acuerdos_unicos)) / len(acuerdos_unicos)

    safe_n = max(n_total, 2)
    f_boot = np.random.multinomial(safe_n, w_pob_grouped, size=replicas)
    w_boot = f_boot / safe_n

    mu_sim = np.dot(w_boot, acuerdos_unicos)
    e_x2_sim = np.dot(w_boot, acuerdos_unicos ** 2)
    var_sim = np.maximum(e_x2_sim - mu_sim ** 2, 0.0)
    sims = np.sqrt(np.maximum(mu_sim * (1.0 - np.sqrt(var_sim)), 0.0))

    return (
        float(ni_muestra),
        float(ni_poblacion),
        float(np.percentile(sims, 2.5)),
        float(np.percentile(sims, 97.5)),
    )