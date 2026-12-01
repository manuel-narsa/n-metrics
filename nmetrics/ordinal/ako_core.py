import numpy as np
import pandas as pd
from math import comb

from math import factorial
from nmetrics.utils.data_handler import _reconstruir_poblacion_desde_diccionario


# ==============================================================================
# 3. Cálculo Teórico Poblacional (Reconstrucción Exacta desde Diccionario)
# ==============================================================================
def calcular_ako_poblacion_asintotica(matriz_entrada, k_escala=5,
                                      multiplicador=None,
                                      exclude_singletons=True):
    """
    Construye la población ordinal exacta a partir del diccionario de tuplas únicas
    y la multiplicidad combinatoria de su macroestado ordinal, y evalúa AKO.
    """
    matriz_arr = np.asarray(matriz_entrada, dtype=float)
    n, m = matriz_arr.shape
    fact = [factorial(i) for i in range(m + 1)]

    firmas = []
    omegas = []
    for fila in matriz_arr:
        valid = fila[~np.isnan(fila)]
        m_valid = len(valid)
        if m_valid < 2:
            firmas.append(())
            omegas.append(0)
            continue

        # En escala ordinal el orden de categorías importa: firma = (DF_1, ..., DF_k)
        df_counts = tuple(int(np.sum(valid == c)) for c in range(1, k_escala + 1))
        firmas.append(df_counts)

        denom = 1
        for c in df_counts:
            denom *= fact[c]
        omegas.append(fact[m_valid] // denom)

    X_massive = _reconstruir_poblacion_desde_diccionario(matriz_arr, omegas, firmas)
    if X_massive is None:
        return np.nan

    ako_pob_real = _compute_ako_vectorized(
        X_massive[None, :, :], k_escala, exclude_singletons=exclude_singletons
    )[0]
    return float(ako_pob_real)

# ==============================================================================
# 2. Motor Vectorizado de AKO (Ordinal) — forma de pares, soporta NaN
# ==============================================================================
def _compute_ako_vectorized(X_3d, k_escala=None, exclude_singletons=True):
    """
    Calcula el Alpha Ordinal de Krippendorff tolerando NaN y diseño
    desbalanceado.

    Formulación (Krippendorff 2011, escala ordinal):
        δ²(c,k) = [ Σ_{g=c}^{k} n_g - n_c/2 - n_k/2 ]²
        Do = (1/N) * Σ_u [ Σ_{c,k} n_cu n_ku δ²(c,k) / (m_u - 1) ]
        De = [ Σ_{c,k} n_c n_k δ²(c,k) ] / [ N (N - 1) ]

    Parámetros
    ----------
    X_3d : ndarray (S, n, m)
    k_escala : int o None (no usado; se conserva por compatibilidad)
    exclude_singletons : bool, default True
        Si True, unidades con m_u < 2 quedan excluidas de N, De y Do.
        Si False, se incluyen en N y De pero no en Do.
    """
    S, n, m = X_3d.shape
    m_valid = np.sum(~np.isnan(X_3d), axis=2)  # (S, n)

    # FIX: máscara de unidades que contribuyen al cálculo
    if exclude_singletons:
        valid_units = m_valid >= 2
    else:
        valid_units = m_valid >= 1

    X_eff = np.where(valid_units[:, :, None], X_3d, np.nan)

    # Categorías existentes (ordenadas)
    all_valid = X_eff[~np.isnan(X_eff)]
    if all_valid.size == 0:
        return np.full(S, np.nan)
    unique_vals = np.sort(np.unique(all_valid))
    k = len(unique_vals)

    freqs = np.zeros((S, k))            # (S, k)
    row_freqs = np.zeros((S, n, k))     # (S, n, k)

    for v, val in enumerate(unique_vals):
        mask = (X_eff == val)
        freqs[:, v] = np.sum(mask, axis=(1, 2))
        row_freqs[:, :, v] = np.sum(mask, axis=2)

    # Distancia ordinal basada en marginales globales
    D = np.zeros((S, k, k))
    for c in range(k):
        for k_val in range(c + 1, k):
            s_val = np.sum(freqs[:, c:k_val + 1], axis=1)
            d = s_val - freqs[:, c] / 2.0 - freqs[:, k_val] / 2.0
            D[:, c, k_val] = d ** 2
            D[:, k_val, c] = d ** 2

    # N_total por matriz
    N_total = np.sum(np.where(valid_units, m_valid, 0), axis=1)  # (S,)

    # FIX: De normalizado con N(N-1)
    De_num = np.einsum('si,sj,sij->s', freqs, freqs, D)  # (S,)
    with np.errstate(invalid='ignore', divide='ignore'):
        De = np.where(N_total > 1,
                      De_num / (N_total * (N_total - 1)),
                      np.nan)

    # FIX: Do normalizado por (m_u - 1) y por N
    contrib_to_Do = valid_units & (m_valid >= 2)
    safe_m_minus_1 = np.maximum(m_valid - 1, 1)            # (S, n)
    pair_dist_per_unit = np.einsum('snc,snk,sck->sn',
                                   row_freqs, row_freqs, D)  # (S, n)
    Do_per_unit = np.where(contrib_to_Do,
                           pair_dist_per_unit / safe_m_minus_1,
                           0.0)
    Do_num = np.sum(Do_per_unit, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        Do = np.where(N_total > 0, Do_num / N_total, np.nan)

    with np.errstate(invalid='ignore', divide='ignore'):
        ako = np.where(De == 0, np.nan, 1.0 - Do / De)

    return ako

# ==============================================================================
# 3. Cálculo Teórico Poblacional (Reconstrucción Exacta desde Diccionario)
# ==============================================================================
def calcular_ako_poblacion_asintotica(matriz_entrada, k_escala=5,
                                      multiplicador=None,
                                      exclude_singletons=True):
    """
    Construye la población ordinal exacta a partir del diccionario de tuplas únicas
    y la multiplicidad combinatoria de su macroestado ordinal, y evalúa AKO.
    """
    matriz_arr = np.asarray(matriz_entrada, dtype=float)
    n, m = matriz_arr.shape
    fact = [factorial(i) for i in range(m + 1)]

    firmas = []
    omegas = []
    for fila in matriz_arr:
        valid = fila[~np.isnan(fila)]
        m_valid = len(valid)
        if m_valid < 2:
            firmas.append(())
            omegas.append(0)
            continue

        # En escala ordinal el orden de categorías importa: firma = (DF_1, ..., DF_k)
        df_counts = tuple(int(np.sum(valid == c)) for c in range(1, k_escala + 1))
        firmas.append(df_counts)

        denom = 1
        for c in df_counts:
            denom *= fact[c]
        omegas.append(fact[m_valid] // denom)

    X_massive = _reconstruir_poblacion_desde_diccionario(matriz_arr, omegas, firmas)
    if X_massive is None:
        return np.nan

    ako_pob_real = _compute_ako_vectorized(
        X_massive[None, :, :], k_escala, exclude_singletons=exclude_singletons
    )[0]
    return float(ako_pob_real)


# ==============================================================================
# 4. Cálculo del Coeficiente Muestral y su IC
# ==============================================================================
def calcular_estadisticas_ako(matriz_entrada, S_replicas, k_escala=5,
                              exclude_singletons=True):
    matriz_empirica = np.array(matriz_entrada, dtype=float)
    n_sujetos, m_evaluadores = matriz_empirica.shape

    X_muestra_3d = matriz_empirica[None, :, :]
    ako_muestra = _compute_ako_vectorized(
        X_muestra_3d, k_escala,
        exclude_singletons=exclude_singletons)[0]

    # Bootstrap Clásico sobre filas (sujetos)
    indices = np.empty((S_replicas, n_sujetos), dtype=int)
    for s in range(S_replicas):
        indices[s] = np.random.choice(n_sujetos, size=n_sujetos, replace=True)

    X_3d_bc = matriz_empirica[indices]
    ako_replicas = _compute_ako_vectorized(
        X_3d_bc, k_escala,
        exclude_singletons=exclude_singletons)

    clean_ako = ako_replicas[~np.isnan(ako_replicas)]
    if len(clean_ako) > 0:
        ic_inf, ic_sup = np.percentile(clean_ako, [2.5, 97.5])
    else:
        ic_inf, ic_sup = np.nan, np.nan

    return {
        'AKO Muestra': ako_muestra,
        'IC Inf': ic_inf,
        'IC Sup': ic_sup
    }