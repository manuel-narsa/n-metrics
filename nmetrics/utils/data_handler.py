import streamlit as st
import pandas as pd
import numpy as np
from collections import Counter

def reset_session_state(hard_reset=True):
    """
    Limpia el estado de la sesión para evitar contaminación de datos
    cuando el usuario cambia de archivo CSV.
    """
    claves_a_mantener = ['config_ui', 'auth_token'] 
    
    for key in list(st.session_state.keys()):
        if key not in claves_a_mantener:
            del st.session_state[key]

def cargar_y_agregar_dataset(file, sep=","):
    """
    Lector de Big Data super optimizado y seguro.
    Lee por trozos (chunks) para no colapsar la RAM y lo convierte 
    directamente al hiperespacio comprimido (Clases de Equivalencia).
    """
    import io
    conteo_estados = Counter()
    total_filas = 0
    
    # 'Rebobinar' el archivo al bit cero para evitar errores de lectura
    file.seek(0)
    
    try:
        reader = pd.read_csv(file, sep=sep, header=None, chunksize=100000, engine='c', low_memory=False)
        for chunk in reader:
            chunk = chunk.dropna(how='all')
            if chunk.empty: continue
            
            # Limpieza y conversión numérica
            chunk = chunk.replace({',': '.'}, regex=True).apply(pd.to_numeric, errors='coerce')
            
            # Compresión Termodinámica: convertimos las filas en tuplas para agruparlas
            filas_como_tuplas = [tuple(x) for x in chunk.values]
            conteo_estados.update(filas_como_tuplas)
            total_filas += len(chunk)
            
        if total_filas == 0: 
            raise ValueError(f"No se encontraron filas válidas con separador '{sep}'.")
            
        return conteo_estados, total_filas
        
    except Exception as e:
        raise Exception(f"Fallo en la lectura: {str(e)}")

def procesar_datos_df(df):
    """
    Convierte un DataFrame (ej. la matriz sintética generada por la app)
    en el formato de diccionario comprimido que el motor N necesita.
    (Esta función sustituye y mejora a la antigua 'procesar_big_data').
    """
    conteo_estados = Counter()
    for _, fila in df.iterrows():
        tuple_fila = tuple(fila.values)
        conteo_estados[tuple_fila] += 1
    return conteo_estados, len(df)

def validar_condiciones_analisis(df_val, topologia, n_total):
    """
    Realiza la auditoría de integridad antes de lanzar los motores matemáticos.
    Comprueba tamaños mínimos y la legalidad de los datos según la topología.
    """
    # 1. Comprobación de existencia
    if df_val is None or (isinstance(df_val, pd.DataFrame) and df_val.empty) or (isinstance(df_val, np.ndarray) and df_val.size == 0):
        return False, "La matriz está vacía o es inválida.", True

    # 2. Comprobación de dimensiones mínimas
    cols = df_val.shape[1] if hasattr(df_val, 'shape') else 0
    if cols < 2:
        return False, "Se necesitan al menos 2 jueces (columnas) para calcular consenso.", True

    # 3. Validación de Decimales (Crítica para topologías discretas)
    if topologia in ["Nominal", "Ordinal"]:
        valores = df_val.values if isinstance(df_val, pd.DataFrame) else df_val
        valores_validos = valores[~np.isnan(valores)]
        
        # Si hay diferencia entre el valor y su redondeo, es que tiene decimales
        if np.any(np.abs(valores_validos - np.round(valores_validos)) > 1e-9):
            return False, "🚨 **Error de Topología:** Las métricas NN y NO exigen categorías discretas enteras. No admiten valores decimales.", True

    # 4. Advertencia de muestra pequeña (No fatal)
    if n_total < 3:
        return False, "Se recomiendan al menos 3 sujetos para un análisis robusto.", False

    return True, "", False
    

#----------------------------------
# Población a partir de diccinarios
#----------------------------------

from math import gcd
from functools import reduce
from collections import Counter
import numpy as np


def _reconstruir_poblacion_desde_diccionario(matriz_arr, multiplicidades_fila, firmas_fila, max_filas=500_000):
    """
    Construye la matriz poblacional exacta a partir del diccionario de tuplas únicas
    (t_i -> f_i) y la multiplicidad exacta de su macroestado (Omega_M / f_M),
    reduciendo los conteos enteros por su MCD (gcd) para conservar proporciones exactas.
    """
    n, m = matriz_arr.shape

    # 1. Agrupar tuplas idénticas (diccionario de estados t_i -> frecuencia f_i)
    tuplas = [tuple(row) for row in matriz_arr]
    conteo_tuplas = Counter(tuplas)

    # Mapear cada tupla única a su firma de macroestado y su Omega_M
    tupla_info = {}
    for idx, t in enumerate(tuplas):
        if t not in tupla_info:
            tupla_info[t] = (firmas_fila[idx], int(round(multiplicidades_fila[idx])))

    # 2. Frecuencia empírica f_M de cada macroestado en la muestra
    frec_macro = Counter(firmas_fila)

    tuplas_unicas = list(conteo_tuplas.keys())
    f_i_arr = np.array([conteo_tuplas[t] for t in tuplas_unicas], dtype=object)
    omega_arr = np.array([tupla_info[t][1] for t in tuplas_unicas], dtype=object)
    f_m_arr = np.array([frec_macro[tupla_info[t][0]] for t in tuplas_unicas], dtype=object)

    # Filtrar estados con multiplicidad 0 (p. ej. singletons si excluidos)
    valid = (omega_arr > 0) & (f_m_arr > 0)
    if not np.any(valid):
        return None

    tuplas_unicas = [t for t, v in zip(tuplas_unicas, valid) if v]
    f_i_arr = f_i_arr[valid]
    omega_arr = omega_arr[valid]
    f_m_arr = f_m_arr[valid]

    # 3. Multiplicidad racional exacta: num_i / den_i = (f_i * Omega_M) / f_M
    nums = []
    dens = []
    for f_i, om, fm in zip(f_i_arr, omega_arr, f_m_arr):
        num = int(f_i) * int(om)
        den = int(fm)
        g = gcd(num, den)
        nums.append(num // g)
        dens.append(den // g)

    # Denominador común exacto (MCM de los denominadores reducidos)
    def _lcm(a, b):
        return (a * b) // gcd(a, b)

    lcm_den = reduce(_lcm, dens, 1)
    counts_exact = [num * (lcm_den // den) for num, den in zip(nums, dens)]

    # Reducir al mínimo entero exacto dividiendo por el MCD global
    g_total = reduce(gcd, counts_exact)
    counts_min = np.array([c // g_total for c in counts_exact], dtype=int)

    # Protección de memoria solo si una muestra irregular dispara el MCM por encima de max_filas
    total_filas = int(np.sum(counts_min))
    if total_filas > max_filas:
        escala = max_filas / total_filas
        counts_min = np.maximum(1, np.round(counts_min * escala).astype(int))

    matriz_unica = np.array(tuplas_unicas, dtype=float)
    return np.repeat(matriz_unica, counts_min, axis=0)