import pandas as pd
import numpy as np
import krippendorff
import time

# =====================================================
# PARÁMETROS
# =====================================================

CSV_PATH = r"D:\Descargas\ak1.csv"

N_BOOT = 1000          # número de réplicas bootstrap
CONF_LEVEL = 0.95      # confianza

# =====================================================
# FUNCIÓN ALFA
# =====================================================

df = pd.read_csv(csv_path, header=None)
def kripp_alpha(data, level):
    return krippendorff.alpha(
        reliability_data=data,
        level_of_measurement=level
    )

# =====================================================
# BOOTSTRAP
# =====================================================

def bootstrap_alpha(data, level,
                    n_boot=1000,
                    conf_level=0.95,
                    random_state=12345):

    rng = np.random.default_rng(random_state)

    n_raters, n_subjects = data.shape

    alpha_hat = kripp_alpha(data, level)

    boot = np.empty(n_boot)

    for b in range(n_boot):

        idx = rng.integers(
            0,
            n_subjects,
            size=n_subjects
        )

        sample = data[:, idx]

        boot[b] = kripp_alpha(sample, level)

    alpha = 1 - conf_level

    lower = np.quantile(boot, alpha / 2)
    upper = np.quantile(boot, 1 - alpha / 2)

    se = np.std(boot, ddof=1)

    return {
        "alpha": alpha_hat,
        "se": se,
        "ci_lower": lower,
        "ci_upper": upper,
        "bootstrap_values": boot
    }

# =====================================================
# LECTURA DE DATOS
# =====================================================

print("Leyendo CSV...")

df = pd.read_csv(CSV_PATH, header=None)

print(f"Sujetos: {len(df):,}")
print(f"Evaluadores: {len(df.columns)}")

data = df.to_numpy(dtype=float).T

print("Forma usada por krippendorff:", data.shape)
print()

# =====================================================
# CÁLCULOS
# =====================================================

for level in ["nominal", "ordinal", "interval"]:

    print("=" * 60)
    print(level.upper())

    t0 = time.time()

    result = bootstrap_alpha(
        data,
        level,
        n_boot=N_BOOT,
        conf_level=CONF_LEVEL
    )

    elapsed = time.time() - t0

    print(f"Alpha      = {result['alpha']:.10f}")
    print(f"SE         = {result['se']:.10f}")
    print(f"IC {(100*CONF_LEVEL):.0f}% = "
          f"[{result['ci_lower']:.10f}, "
          f"{result['ci_upper']:.10f}]")
    print(f"Tiempo     = {elapsed:.2f} s")
    print()