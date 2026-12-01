import gc
import json
import os
import sqlite3
import time
import math
import sys
import numpy as np
import argparse
from collections import defaultdict
from scipy.special import gammaln, perm
from tqdm import tqdm


# ==============================================================================
# CONFIGURACIÓN DE RUTA Y BASE DE DATOS
# ==============================================================================
CARPETA_DB = r"C:\n-metrics"
NOMBRE_DB = "n_metrics_cache.db"
DB_PATH = os.path.join(CARPETA_DB, NOMBRE_DB)
os.makedirs(CARPETA_DB, exist_ok=True)

# ==============================================================================
# FUNCIÓN DE INICIALIZACIÓN BLINDADA
# ==============================================================================
def init_db():
    """Garantiza que la DB existe y está sana. Si está corrupta, la renombra y crea una nueva."""
    if os.path.exists(DB_PATH):
        try:
            # Comprobación de integridad rápida
            with sqlite3.connect(DB_PATH) as conn:
                cursor = conn.cursor()
                cursor.execute("PRAGMA quick_check;")
                resultado = cursor.fetchone()[0]
                if resultado != "ok":
                    raise sqlite3.DatabaseError("DB corrupta")
        except sqlite3.DatabaseError:
            print("⚠️ Base de datos corrupta detectada. Renombrando y creando una nueva...")
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            os.rename(DB_PATH, f"{DB_PATH}.corrupto_{timestamp}")
            # Limpieza de archivos WAL/SHM asociados
            for ext in ["-wal", "-shm"]:
                if os.path.exists(DB_PATH + ext):
                    os.remove(DB_PATH + ext)

    # Crear la base de datos y la tabla si no existen
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("PRAGMA journal_mode = WAL;")
        cursor.execute("PRAGMA synchronous = NORMAL;")
        cursor.execute("PRAGMA cache_size = -128000;")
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

def existe_en_cache(metrica, m, k):
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT 1 FROM macroestados_cache WHERE metrica=? AND m=? AND k=?", (metrica, m, k))
        existe = cursor.fetchone() is not None
    return existe

# ==============================================================================
# 1. MOTOR NI OPTIMIZADO (gammaln + numpy)
# ==============================================================================
def build_dict_ni_dp(m, k):
    n_ext1 = m // 2
    n_ext2 = m - n_ext1
    mean_ext = (n_ext1 * 1 + n_ext2 * k) / m
    var_ext = (n_ext1 * (1 - mean_ext)**2 + n_ext2 * (k - mean_ext)**2) / m
    max_sigma = math.sqrt(var_ext)

    dp = [defaultdict(float) for _ in range(m + 1)]
    dp[0][(0, 0)] = 1.0

    for value in range(1, k + 1):
        nxt = [defaultdict(float) for _ in range(m + 1)]
        for n_used in range(m + 1):
            if not dp[n_used]:
                continue
            for (s1, s2), current_mult in dp[n_used].items():
                max_f = m - n_used
                for f in range(max_f + 1):
                    nn = n_used + f
                    ns1 = s1 + f * value
                    ns2 = s2 + f * value * value
                    
                    log_mult_f = gammaln(m - n_used + 1) - gammaln(f + 1) - gammaln(m - n_used - f + 1)
                    mult_f = math.exp(log_mult_f)
                    
                    nxt[nn][(ns1, ns2)] += current_mult * mult_f
        dp = nxt

    estados = np.array(list(dp[m].keys()), dtype=np.float64)
    multiplicidades = np.array(list(dp[m].values()), dtype=np.float64)

    s1_arr = estados[:, 0]
    s2_arr = estados[:, 1]

    varianzas = (s2_arr / m) - (s1_arr / m)**2
    sigmas = np.sqrt(np.maximum(0, varianzas))
    
    acuerdos = np.maximum(0.0, 1.0 - (sigmas / max_sigma))
    acuerdos_redondeados = np.round(acuerdos, 8)

    unique_acuerdos, inverse_idx = np.unique(acuerdos_redondeados, return_inverse=True)
    macro_masa = np.zeros(len(unique_acuerdos))
    np.add.at(macro_masa, inverse_idx, multiplicidades)

    return {float(a): float(masa) for a, masa in zip(unique_acuerdos, macro_masa)}

# ==============================================================================
# 2. MOTOR NN (Particiones Enteras Optimizadas)
# ==============================================================================
def build_dict_nn(m, k):
    max_coincidencias = (m * (m - 1)) / 2
    log_fact_m = gammaln(m + 1)

    def _get_bounded_partitions(n, max_len, max_val=None):
        if max_val is None: max_val = n
        if n == 0:
            yield ()
            return
        if max_len == 0:
            return
        for i in range(min(n, max_val), 0, -1):
            for p in _get_bounded_partitions(n - i, max_len - 1, i):
                yield (i,) + p

    log_macro = defaultdict(list)
    for p in _get_bounded_partitions(m, k):
        v = len(p)
        coincidencias = sum((c * (c - 1)) >> 1 for c in p)
        acuerdo = (round(coincidencias / max_coincidencias, 8) if max_coincidencias > 0 else 0.0)

        log_denom_jueces = sum(gammaln(c + 1) for c in p)
        log_mult_base = log_fact_m - log_denom_jueces

        counts_of_sizes = defaultdict(int)
        for c in p:
            counts_of_sizes[c] += 1

        log_peso = sum(math.log(k - i) for i in range(v)) - sum(gammaln(freq + 1) for freq in counts_of_sizes.values())
        log_macro[acuerdo].append(log_mult_base + log_peso)

    log_total = {}
    for acuerdo, logs in log_macro.items():
        m_max = max(logs)
        log_total[acuerdo] = m_max + math.log(sum(math.exp(l - m_max) for l in logs))

    max_log = max(log_total.values())
    return {a: math.exp(l - max_log) for a, l in log_total.items()}

# ==============================================================================
# 3. MOTOR NO (Particiones Enteras para Ordinal)
# ==============================================================================
def build_dict_no(m, k):
    macro_dict = {}
    
    def _get_bounded_partitions(n, max_len, max_val=None):
        if max_val is None: max_val = n
        if n == 0:
            yield ()
        if max_len == 0:
            return
        for i in range(min(n, max_val), 0, -1):
            for p in _get_bounded_partitions(n - i, max_len - 1, i):
                yield (i,) + p

    from collections import Counter
    for p in _get_bounded_partitions(m, k):
        b = len(p)
        factor_cat = float(perm(k, b))
        factor_ens = 1.0
        for s, c in Counter(p).items():
            factor_ens *= math.exp(gammaln(s * c + 1) - (c * gammaln(s + 1) + gammaln(c + 1)))
        
        omega_ce = factor_cat * factor_ens
        macro_dict[tuple(sorted(p, reverse=True))] = omega_ce
        
    return macro_dict

# ==============================================================================
# EJECUCIÓN PRINCIPAL
# ==============================================================================
def procesar_y_guardar(m, k, metrica):
    if existe_en_cache(metrica, m, k):
        print(f"  ⏩ [{metrica}, m={m}, k={k}] Ya existe en caché. Saltando...")
        sys.stdout.flush()
        return

    print(f"\n🚀 Iniciando cálculo para {metrica} (m={m}, k={k})")
    sys.stdout.flush()
    t_inicio = time.time()
    
    dict_res = None
    dict_res_json = None

    print(f"  ⏳ Calculando {metrica}...")
    sys.stdout.flush()
    t_met = time.time()
    
    try:
        if metrica == "NI":
            dict_res = build_dict_ni_dp(m, k)
        elif metrica == "NN":
            dict_res = build_dict_nn(m, k)
        elif metrica == "NO":
            dict_res = build_dict_no(m, k)
            dict_res_json = {str(list(clave)): val for clave, val in dict_res.items()}
        else:
            raise ValueError(f"Métrica desconocida: {metrica}")
            
        print(f"     ✅ {metrica} completado: {len(dict_res)} clases en {time.time() - t_met:.2f}s")
        sys.stdout.flush()
    except Exception as e:
        print(f"     ❌ Error en cálculo de {metrica}: {e}")
        return

    # Guardar en SQLite con cierre seguro
    print(f"  💾 Guardando en SQLite...")
    sys.stdout.flush()
    
    conn = None
    try:
        conn = sqlite3.connect(DB_PATH, timeout=120)
        cursor = conn.cursor()
        data_to_save = dict_res_json if dict_res_json is not None else dict_res
        cursor.execute("INSERT OR REPLACE INTO macroestados_cache VALUES (?, ?, ?, ?)", 
                       (metrica, m, k, json.dumps(data_to_save, separators=(",", ":"))))
        conn.commit() # Commit individual por cada inserción
    except Exception as e:
        print(f"  ❌ Error al guardar en DB: {e}")
        sys.stdout.flush()
    finally:
        if conn:
            conn.close()
    
    t_total = time.time() - t_inicio
    print(f"🎉 {metrica} (m={m}, k={k}) guardado con éxito en {t_total:.2f} segundos.\n")
    sys.stdout.flush()

def ejecutar_rango(m_inicio, m_fin, k_inicio, k_fin, metrica):
    """Bucle anidado para barrer un rango de m y k."""
    init_db()
    print(f"🌍 Iniciando barrido de rangos para {metrica}: m de {m_inicio} a {m_fin}, k de {k_inicio} a {k_fin}")
    sys.stdout.flush()
    
    total_tareas = (m_fin - m_inicio + 1) * (k_fin - k_inicio + 1)
    t_global = time.time()
    
    # Usamos tqdm para la barra de progreso visual
    with tqdm(total=total_tareas, desc=f"Progreso {metrica}", unit="tarea") as pbar:
        for k_val in range(k_inicio, k_fin + 1):
            for m_val in range(m_inicio, m_fin + 1):
                pbar.set_postfix({"m": m_val, "k": k_val})
                procesar_y_guardar(m=m_val, k=k_val, metrica=metrica) # <--- AHORA SÍ
                pbar.update(1)
            
    print(f"\n🏁 ¡Barrido completado! Tiempo total: {(time.time() - t_global)/60:.2f} minutos.")

if __name__ == "__main__":
    # Detectar si estamos en un entorno interactivo (Jupyter)
    try:
        get_ipython
        en_jupyter = True
    except NameError:
        en_jupyter = False

    if en_jupyter:
        # Si estamos en Jupyter, ejecutamos directamente con los parámetros que definas aquí
        METRICA = "NN"  # <-- CAMBIA AQUÍ LA MÉTRICA (NI, NN o NO)
        M_INICIO = 152
        M_FIN = 152
        K_INICIO = 1
        K_FIN = 128
        ejecutar_rango(M_INICIO, M_FIN, K_INICIO, K_FIN, METRICA)
    else:
        # Si estamos en terminal, usamos argparse
        parser = argparse.ArgumentParser(description="Precalcula diccionarios termodinámicos para el Marco N.")
        parser.add_argument("--metrica", type=str, required=True, choices=["NI", "NN", "NO"], 
                            help="Métrica a calcular: NI (Intervalar), NN (Nominal), NO (Ordinal)")
        parser.add_argument("--m_inicio", type=int, default=152)
        parser.add_argument("--m_fin", type=int, default=152)
        parser.add_argument("--k_inicio", type=int, default=1)
        parser.add_argument("--k_fin", type=int, default=128)
        
        args = parser.parse_args()
        ejecutar_rango(args.m_inicio, args.m_fin, args.k_inicio, args.k_fin, args.metrica)