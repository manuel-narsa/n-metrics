from collections import Counter as _C, defaultdict
from functools import lru_cache
import json
import math
import sqlite3
import numpy as np
import pandas as pd
from scipy.special import gammaln


def _get_streamlit_cache_data(ttl=3600):
    try:
        import streamlit as st
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        if get_script_run_ctx() is not None:
            return st.cache_data(ttl=ttl, show_spinner=False)
    except Exception:
        pass
    return lambda fn: fn


def _log_omega_particion(particion, m_total: int, k_escala: int) -> float:
    b = len(particion)
    log_perm_cat = sum(math.log(max(1, k_escala - i)) for i in range(b))
    log_ens = 0.0
    for s, c in _C(particion).items():
        log_ens += (
            float(math.lgamma(s * c + 1))
            - c * float(math.lgamma(s + 1))
            - float(math.lgamma(c + 1))
        )
    return log_perm_cat + log_ens


@_get_streamlit_cache_data(ttl=3600)
def get_macrostate_dictionary_no(m_jueces: int, k_escala: int):
    try:
        conn = sqlite3.connect("n_metrics_cache.db")
        cursor = conn.cursor()
        cursor.execute(
            "SELECT data_json FROM macroestados_cache WHERE metrica=? AND m=? AND k=?",
            ("NO", m_jueces, k_escala),
        )
        row = cursor.fetchone()
        conn.close()
        if row:
            data = json.loads(row[0])
            return {tuple(json.loads(k)): float(v) for k, v in data.items()}
    except Exception:
        pass

    return _build_macrostate_dictionary_no(m_jueces, k_escala)


@lru_cache(maxsize=128)
def _build_macrostate_dictionary_no(m_jueces: int, k_escala: int):
    """Genera pesos normalizados de macroestados NO sin overflow para m grande."""
    if m_jueces < 1 or k_escala < 1:
        return {}

    max_parts = min(m_jueces, k_escala)

    def _get_bounded_partitions(n, max_len, max_val=None):
        if max_val is None:
            max_val = n
        if n == 0:
            yield ()
            return
        if max_len == 0:
            return
        for i in range(min(n, max_val), 0, -1):
            for p in _get_bounded_partitions(n - i, max_len - 1, i):
                yield (i,) + p

    log_dict = {}
    for p in _get_bounded_partitions(m_jueces, max_parts):
        key = tuple(sorted(p, reverse=True))
        log_dict[key] = _log_omega_particion(key, m_jueces, k_escala)

    if not log_dict:
        return {}

    max_lw = max(log_dict.values())
    return {k: math.exp(lw - max_lw) for k, lw in log_dict.items()}


def detectar_anomalias_no(matriz_entrada, k_escala=5, umbral_sigma=1.0, no_poblacional=None, modo="infra"):
    X = np.array(matriz_entrada, dtype=float)
    X_cat = np.clip(np.floor(X + 0.5), 1, k_escala)
    n, m = X.shape

    X_sm = X_cat.T
    sort_idx = np.argsort(X_sm, axis=1)
    row_idx = np.arange(m)[:, None]
    sorted_X = X_sm[row_idx, sort_idx]

    diffs = np.diff(sorted_X, axis=1)
    diffs[np.isnan(diffs)] = 0.0
    step = np.concatenate([np.zeros((m, 1)), (diffs != 0).astype(int)], axis=1)
    ranks = np.cumsum(step, axis=1) + 1

    inv_sort_idx = np.argsort(sort_idx, axis=1)
    R_mn = ranks[row_idx, inv_sort_idx].astype(float)
    R_mn[np.isnan(X.T)] = np.nan

    R_A = R_mn[:, None, :]
    R_B = R_mn[None, :, :]
    valid_A = ~np.isnan(R_A)
    valid_B = ~np.isnan(R_B)
    eye_mask = ~np.eye(m, dtype=bool)[:, :, None]

    valid_pairs = valid_A & valid_B & eye_mask
    matches = (R_A == R_B) & valid_pairs

    coincidencias_juez = np.sum(matches, axis=(1, 2))
    emparejamientos_juez = np.sum(valid_pairs, axis=(1, 2))

    acuerdo_local = np.divide(
        coincidencias_juez,
        emparejamientos_juez,
        out=np.full_like(coincidencias_juez, np.nan, dtype=float),
        where=emparejamientos_juez > 0,
    )

    valid = ~np.isnan(acuerdo_local)
    if not np.any(valid):
        return pd.DataFrame(), np.nan, np.nan, (np.nan, np.nan)

    firmas = []
    for j in range(m):
        col_ranks = R_mn[j]
        valid_col = col_ranks[~np.isnan(col_ranks)]
        if len(valid_col) == 0:
            firmas.append(tuple([0] * k_escala))
            continue
        counts_col = _C(int(v) for v in valid_col)
        firmas.append(tuple(counts_col.get(c, 0) for c in range(1, k_escala + 1)))

    frec_macro = _C(firmas)
    n_total_jueces = len(firmas)

    log_fact_n = float(math.lgamma(n + 1))
    log_omega_macro = {
        p: log_fact_n - sum(float(math.lgamma(c + 1)) for c in p)
        for p in frec_macro.keys()
    }
    max_log_om = max(log_omega_macro.values()) if log_omega_macro else 0.0
    rel_omega = {p: math.exp(lw - max_log_om) for p, lw in log_omega_macro.items()}
    total_rel_omega = sum(rel_omega.values()) or 1.0

    p_emp = {p: frec_macro[p] / n_total_jueces for p in frec_macro}
    p_azar = {p: rel_omega[p] / total_rel_omega for p in rel_omega}

    eps = 1e-12
    sobre_rep = {p: (p_emp[p] + eps) / (p_azar[p] + eps) for p in p_emp}
    NO_juez = np.sqrt(np.clip(acuerdo_local, 0.0, 1.0))

    if no_poblacional is None:
        tuplas = [tuple(int(v) for v in row) for row in X_cat]
        dict_estados = dict(_C(tuplas))
        _, no_pob, _, _ = calcular_estadisticas_no_unificada(
            dict_estados, k_escala, replicas=200
        )
        no_poblacional = no_pob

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
        "Juez_ID": np.arange(1, m + 1),
        "Acuerdo_Local": acuerdo_local,
        "NO_Juez": NO_juez,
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

    return df_anomalias, float(no_poblacional), std_log, (z_min, z_max)


def calcular_suelo_cristal_no(m_jueces, k_escala):
    if m_jueces <= k_escala:
        return 0.0

    q = m_jueces // k_escala
    r = m_jueces % k_escala

    jueces_high = r * (q + 1)
    a_high = q / (m_jueces - 1)

    jueces_low = (k_escala - r) * q
    a_low = (q - 1) / (m_jueces - 1)

    mu_a = (jueces_high * a_high + jueces_low * a_low) / m_jueces
    e_a2 = (jueces_high * (a_high ** 2) + jueces_low * (a_low ** 2)) / m_jueces

    var_a = max(0.0, e_a2 - mu_a ** 2)
    sigma_a = np.sqrt(var_a)

    return float(np.sqrt(max(0.0, mu_a * (1.0 - sigma_a))))


def analizar_termodinamica_no(n_sujetos, m_jueces, k_escala, valor_observado=None):
    azar_esperado = float(np.sqrt(1.0 / max(k_escala, 1)))
    min_N = calcular_suelo_cristal_no(m_jueces, k_escala)

    prob_por_no = defaultdict(float)
    m_pairs = m_jueces * (m_jueces - 1) / 2.0
    macro_dict = get_macrostate_dictionary_no(m_jueces, k_escala)

    for p, rel_omega in macro_dict.items():
        c_p = sum((c * (c - 1)) / 2.0 for c in p)
        mu_macro = c_p / m_pairs if m_pairs > 0 else 0.0
        no_macro = float(np.sqrt(max(0.0, mu_macro)))
        prob_por_no[no_macro] += float(rel_omega)

    if not prob_por_no:
        return azar_esperado, {"Percentil_Azar_Real": 0.0, "Suelo": min_N}, 0.0, min_N

    no_ordenados = np.array(sorted(prob_por_no.keys()), dtype=float)
    probs = np.array([prob_por_no[v] for v in no_ordenados], dtype=float)
    probs = probs / np.sum(probs)
    cdf = np.cumsum(probs)

    def _interpolar_masa(valor):
        if valor <= no_ordenados[0]:
            return float(cdf[0] * 100.0) if valor == no_ordenados[0] else 0.0
        if valor >= no_ordenados[-1]:
            return 100.0
        idx = int(np.searchsorted(no_ordenados, valor))
        no_sup = no_ordenados[idx]
        no_inf = no_ordenados[idx - 1]
        cdf_sup = cdf[idx]
        cdf_inf = cdf[idx - 1] if idx > 0 else 0.0

        rango_no = no_sup - no_inf
        if rango_no > 1e-9:
            frac = (valor - no_inf) / rango_no
            return float((cdf_inf + frac * (cdf_sup - cdf_inf)) * 100.0)
        return float(cdf_sup * 100.0)

    percentil_azar_exacto = _interpolar_masa(azar_esperado)
    percentil_obs = _interpolar_masa(valor_observado) if valor_observado is not None else 0.0

    info_estructura = {
        "Percentil_Azar_Real": percentil_azar_exacto,
        "Suelo": min_N,
    }
    return azar_esperado, info_estructura, percentil_obs, min_N


def calcular_estadisticas_no_unificada(dict_estados, k_escala, replicas=1000):
    estados_lista = list(dict_estados.keys())
    f_t = np.array(list(dict_estados.values()), dtype=float)
    n_total = int(np.sum(f_t))

    X_estados = np.array([list(e) for e in estados_lista], dtype=float)
    U, m = X_estados.shape
    m_valid = np.sum(~np.isnan(X_estados), axis=1)

    # 1. Ranking denso por columna (vectorizado)
    R_estados = np.full_like(X_estados, np.nan, dtype=float)
    for j in range(m):
        col = X_estados[:, j]
        mask = ~np.isnan(col)
        if np.any(mask):
            _, inv = np.unique(col[mask], return_inverse=True)
            R_estados[mask, j] = (inv + 1).astype(float)

    # 2. Coincidencias observadas entre columnas (vectorizado)
    valid_r = ~np.isnan(R_estados)
    eq_mat = (R_estados[:, :, None] == R_estados[:, None, :]) & (
        valid_r[:, :, None] & valid_r[:, None, :]
    )
    np.fill_diagonal(eq_mat[0], False) if U > 0 else None
    eye_3d = np.eye(m, dtype=bool)[None, :, :]
    eq_mat = eq_mat & (~eye_3d)
    match_u_j = np.sum(eq_mat, axis=2).astype(float)

    valid_mask = ~np.isnan(X_estados)
    pos_u_j = np.where(valid_mask, (m_valid[:, None] - 1), 0.0)

    def _no_desde_pesos(w_rows):
        if w_rows.ndim == 1:
            w_rows = w_rows[None, :]
        C_j = np.dot(w_rows, match_u_j)
        P_j = np.dot(w_rows, pos_u_j)
        with np.errstate(divide="ignore", invalid="ignore"):
            A_j = np.where(P_j > 0, C_j / P_j, np.nan)
        mu = np.nanmean(A_j, axis=1)
        sigma = np.nanstd(A_j, axis=1)
        return np.sqrt(np.maximum(mu * (1.0 - sigma), 0.0))

    w_muestra = f_t / max(n_total, 1)
    w_muestra = w_muestra / np.sum(w_muestra)
    if len(w_muestra) > 1:
        w_muestra[-1] = 1.0 - np.sum(w_muestra[:-1])
    w_muestra = np.clip(w_muestra, 0.0, 1.0)
    no_muestra = _no_desde_pesos(w_muestra)[0]

    # Log-multiplicidad normalizada sin overflow
    firmas = []
    log_omegas = np.zeros(U, dtype=float)
    for i in range(U):
        row = R_estados[i]
        vals = row[~np.isnan(row)]
        _, counts = np.unique(vals, return_counts=True)
        f = tuple(sorted(counts.tolist(), reverse=True))
        firmas.append(f)
        log_omegas[i] = _log_omega_particion(f, m, k_escala)

    omega_hoja = np.exp(log_omegas - np.max(log_omegas)) if U > 0 else np.zeros(0)

    firmas_str = [str(f) for f in firmas]
    unique_firmas, inverse_idx = np.unique(firmas_str, return_inverse=True)

    if U == int(min(k_escala ** min(m, 20), 10**9)) and U == int(k_escala ** m):
        w_pob = f_t / np.sum(f_t)
    else:
        denom_pob = np.sum(f_t * omega_hoja)
        w_pob = (f_t * omega_hoja) / denom_pob if denom_pob > 0 else np.ones(U) / max(U, 1)

    no_poblacion = _no_desde_pesos(w_pob)[0]

    # Bootstrap vectorizado en (replicas, U)
    safe_n = max(n_total, 2)
    p_boot = f_t / max(n_total, 1)
    p_boot = p_boot / np.sum(p_boot)
    if len(p_boot) > 1:
        p_boot[-1] = 1.0 - np.sum(p_boot[:-1])
    p_boot = np.clip(p_boot, 0.0, 1.0)

    f_boot = np.random.multinomial(safe_n, p_boot, size=replicas).astype(float)
    num_unique_f = len(unique_firmas)
    f_M_boot = np.zeros((replicas, num_unique_f), dtype=float)
    np.add.at(f_M_boot, (slice(None), inverse_idx), f_boot)
    f_M_mapped_boot = f_M_boot[:, inverse_idx]

    validez_mask = ((m_valid > 1) & (f_M_mapped_boot > 0))[None, :] if False else (
        (m_valid[None, :] > 1) & (f_M_mapped_boot > 0)
    )
    w_boot = np.where(
        validez_mask,
        f_boot * np.divide(
            omega_hoja[None, :],
            f_M_mapped_boot,
            out=np.zeros_like(f_M_mapped_boot),
            where=f_M_mapped_boot > 0,
        ),
        0.0,
    )
    sum_w_boot = np.sum(w_boot, axis=1, keepdims=True)
    w_boot = np.where(
        sum_w_boot > 0,
        w_boot / np.where(sum_w_boot > 0, sum_w_boot, 1.0),
        1.0 / max(U, 1),
    )

    sims = _no_desde_pesos(w_boot)

    return (
        float(no_muestra),
        float(no_poblacion),
        float(np.percentile(sims, 2.5)),
        float(np.percentile(sims, 97.5)),
    )