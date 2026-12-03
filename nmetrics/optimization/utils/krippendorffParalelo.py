from concurrent.futures import ProcessPoolExecutor
import os
import time
import krippendorff
import numpy as np
import pandas as pd

# =====================================================
# PARÁMETROS
# =====================================================

CSV_PATH = r"D:\Descargas\ak1.csv"
CSV_SEP = ";"              # Separador de columnas (ej. ";" o ",")
N_BOOT = 1000              # Número de réplicas bootstrap
CONF_LEVEL = 0.95          # Nivel de confianza
RANDOM_STATE = 12345       # Semilla base reproducible

# Aceleración para matrices grandes
# En notebooks o en Windows con matrices pequeñas, usa MAX_WORKERS = 1
# para evitar errores de arranque de procesos hijos (BrokenProcessPool).
MAX_WORKERS = 1
MAX_SAMPLE_SUBJECTS = None # None para usar todos los sujetos; entero (ej. 20000) para submuestrear si n es muy grande
CHUNK_SIZE = 25            # Réplicas enviadas por bloque cuando se usa multiproceso


# =====================================================
# LECTURA Y LIMPIEZA DE DATOS
# =====================================================

def cargar_matriz_csv(ruta: str, sep: str = ";") -> np.ndarray:
    """Lee el CSV tolerando separadores ';' o ',' y comas decimales."""
    df = pd.read_csv(ruta, sep=sep, header=None)
    if df.shape[1] == 1 and sep == ";":
        df = pd.read_csv(ruta, sep=",", header=None)

    df = df.replace(",", ".", regex=True).apply(pd.to_numeric, errors="coerce")
    return df.to_numpy(dtype=float)


# =====================================================
# CÁLCULO ALFA Y BOOTSTRAP
# =====================================================

def kripp_alpha(data: np.ndarray, level: str) -> float:
    """Calcula el alfa de Krippendorff para el nivel de medición indicado."""
    return float(
        krippendorff.alpha(
            reliability_data=data,
            level_of_measurement=level,
        )
    )


_WORKER_DATA = None
_WORKER_LEVEL = None


def _init_worker(data: np.ndarray, level: str) -> None:
    global _WORKER_DATA, _WORKER_LEVEL
    _WORKER_DATA = data
    _WORKER_LEVEL = level


def _run_boot_chunk(args: tuple[np.random.SeedSequence, int]) -> np.ndarray:
    child_seed, chunk_len = args
    rng = np.random.default_rng(child_seed)
    _, n_subjects = _WORKER_DATA.shape
    out = np.empty(chunk_len, dtype=float)

    for i in range(chunk_len):
        idx = rng.integers(0, n_subjects, size=n_subjects)
        sample = _WORKER_DATA[:, idx]
        try:
            out[i] = kripp_alpha(sample, _WORKER_LEVEL)
        except Exception:
            out[i] = np.nan

    return out


def bootstrap_alpha(
    data: np.ndarray,
    level: str,
    n_boot: int = 1000,
    conf_level: float = 0.95,
    random_state: int = 12345,
    max_workers: int = 1,
    chunk_size: int = 25,
) -> dict:
    """Calcula el alfa puntual y su IC bootstrap por remuestreo de sujetos (columnas)."""
    alpha_hat = kripp_alpha(data, level)

    seed_seq = np.random.SeedSequence(random_state)
    chunks = []
    for start in range(0, n_boot, chunk_size):
        length = min(chunk_size, n_boot - start)
        chunks.append((seed_seq.spawn(1)[0], length))

    if max_workers > 1 and len(chunks) > 1:
        with ProcessPoolExecutor(
            max_workers=max_workers,
            initializer=_init_worker,
            initargs=(data, level),
        ) as executor:
            partes = list(executor.map(_run_boot_chunk, chunks))
        boot = np.concatenate(partes)
    else:
        _init_worker(data, level)
        boot = np.concatenate([_run_boot_chunk(c) for c in chunks])

    boot_valid = boot[~np.isnan(boot)]
    alpha_tail = 1.0 - conf_level

    if len(boot_valid) > 0:
        lower = float(np.quantile(boot_valid, alpha_tail / 2.0))
        upper = float(np.quantile(boot_valid, 1.0 - alpha_tail / 2.0))
        se = float(np.std(boot_valid, ddof=1)) if len(boot_valid) > 1 else np.nan
    else:
        lower = upper = se = np.nan

    return {
        "alpha": alpha_hat,
        "se": se,
        "ci_lower": lower,
        "ci_upper": upper,
        "valid_boot": len(boot_valid),
        "bootstrap_values": boot,
    }


# =====================================================
# EJECUCIÓN PRINCIPAL
# =====================================================

def main():
    print("Leyendo CSV...")
    matriz_raw = cargar_matriz_csv(CSV_PATH, sep=CSV_SEP)

    n_sujetos_orig, n_evaluadores = matriz_raw.shape
    print(f"Sujetos originales : {n_sujetos_orig:,}")
    print(f"Evaluadores        : {n_evaluadores}")

    if MAX_SAMPLE_SUBJECTS is not None and n_sujetos_orig > MAX_SAMPLE_SUBJECTS:
        rng_sub = np.random.default_rng(RANDOM_STATE)
        sub_idx = rng_sub.choice(n_sujetos_orig, size=MAX_SAMPLE_SUBJECTS, replace=False)
        matriz_trabajo = matriz_raw[sub_idx, :]
        print(
            f"Submuestreo activo : usando {MAX_SAMPLE_SUBJECTS:,} sujetos "
            f"para acelerar el bootstrap"
        )
    else:
        matriz_trabajo = matriz_raw

    # Orientación de entrada: filas = sujetos, columnas = evaluadores.
    # krippendorff.alpha espera filas = evaluadores y columnas = sujetos.
    data = matriz_trabajo.T
    print(f"Forma usada por krippendorff: {data.shape} | Workers: {max(1, MAX_WORKERS)}\n")

    for level in ["nominal", "ordinal", "interval", "ratio"]:
        print("=" * 60)
        print(level.upper())

        t0 = time.time()
        result = bootstrap_alpha(
            data,
            level=level,
            n_boot=N_BOOT,
            conf_level=CONF_LEVEL,
            random_state=RANDOM_STATE,
            max_workers=MAX_WORKERS,
            chunk_size=CHUNK_SIZE,
        )
        elapsed = time.time() - t0

        print(f"Alpha           = {result['alpha']:.10f}")
        print(f"SE              = {result['se']:.10f}")
        print(
            f"IC {(100 * CONF_LEVEL):.0f}%          = "
            f"[{result['ci_lower']:.10f}, {result['ci_upper']:.10f}]"
        )
        print(f"Réplicas válidas= {result['valid_boot']}/{N_BOOT}")
        print(f"Tiempo          = {elapsed:.2f} s")
        print()


if __name__ == "__main__":
    main()