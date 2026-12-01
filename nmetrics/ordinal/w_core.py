import numpy as np
import pandas as pd
from math import comb
from math import factorial

from nmetrics.utils.data_handler import _reconstruir_poblacion_desde_diccionario

# ==============================================================================
# REEMPLAZO EN w_core.py: KENDALL'S W INMUNE A VALORES ABSOLUTOS
# ==============================================================================
# ==============================================================================
# REEMPLAZO EN w_core.py: KENDALL'S W OPTIMIZADO (RESISTENTE A BIG DATA)
# ==============================================================================
# ==============================================================================
# REEMPLAZO EN w_core.py: KENDALL'S W CON OPCIÓN DE CORRECCIÓN DE EMPATES
# ==============================================================================
def _compute_w_vectorized(X_3d, ajustar_empates=True):
    """
    Cálculo de Kendall's W.
    - ajustar_empates=True:  Fórmula exacta de Kendall (1970) / Siegel (0.1436).
    - ajustar_empates=False: Fórmula clásica sin corregir empates / PQStat (0.1379).
    """
    S, n, m = X_3d.shape
    
    if ajustar_empates:
        unique_vals = np.unique(X_3d[~np.isnan(X_3d)])
        k_real = len(unique_vals)
        counts = np.zeros((S, m, k_real))
        
        for idx, val in enumerate(unique_vals):
            counts[:, :, idx] = np.sum(X_3d == val, axis=1)
            
        T_j = np.sum(counts**3 - counts, axis=2)
        T_total = np.sum(T_j, axis=1)
        denom = (m**2) * (n**3 - n) - m * T_total
    else:
        denom = (m**2) * (n**3 - n)
    
    # Suma de Rangos (S_val)
    S_val = np.zeros(S)
    mean_R = m * (n + 1) / 2.0
    
    for s in range(S):
        X_s = X_3d[s]
        ranks = pd.DataFrame(X_s).rank(method='average').values
        R_i = np.sum(ranks, axis=1)
        S_val[s] = np.sum((R_i - mean_R)**2)
        
    with np.errstate(divide='ignore', invalid='ignore'):
        W = np.where(denom == 0, np.nan, 12.0 * S_val / denom)
        
    return W

from math import factorial
from nmetrics.utils.data_handler import _reconstruir_poblacion_desde_diccionario


# ==============================================================================
# 2. Cálculo Teórico Poblacional (Reconstrucción Exacta desde Diccionario)
# ==============================================================================
def calcular_w_poblacion_asintotica(matriz_entrada, k_escala=5, multiplicador=None):
    """
    Construye la población exacta a partir del diccionario de tuplas únicas
    y la multiplicidad combinatoria de cada macroestado, y evalúa Kendall's W.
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

        df_counts = tuple(int(np.sum(valid == c)) for c in range(1, k_escala + 1))
        firmas.append(df_counts)

        denom = 1
        for c in df_counts:
            denom *= fact[c]
        omegas.append(fact[m_valid] // denom)

    X_massive = _reconstruir_poblacion_desde_diccionario(matriz_arr, omegas, firmas)
    if X_massive is None:
        return np.nan

    w_pob_real = _compute_w_vectorized(X_massive[None, :, :])[0]
    return float(w_pob_real)

# ==============================================================================
# 3. Cálculo del Coeficiente Muestral y su IC
# ==============================================================================
def calcular_estadisticas_w(matriz_entrada, S_replicas, k_escala=5):
    matriz_empirica = np.array(matriz_entrada, dtype=float)
    n_sujetos, m_evaluadores = matriz_empirica.shape
    
    X_muestra_3d = matriz_empirica[None, :, :]
    w_muestra = _compute_w_vectorized(X_muestra_3d)[0]
    
    # Bootstrap Clásico sobre filas (sujetos)
    indices = np.empty((S_replicas, n_sujetos), dtype=int)
    for s in range(S_replicas):
        indices[s] = np.random.choice(n_sujetos, size=n_sujetos, replace=True)
        
    X_3d_bc = matriz_empirica[indices]
    w_replicas = _compute_w_vectorized(X_3d_bc)
    
    clean_w = w_replicas[~np.isnan(w_replicas)]
    if len(clean_w) > 0:
        ic_inf, ic_sup = np.percentile(clean_w, [2.5, 97.5])
    else:
        ic_inf, ic_sup = np.nan, np.nan
        
    return {
        'W Muestra': w_muestra,
        'IC Inf': ic_inf,
        'IC Sup': ic_sup
    }