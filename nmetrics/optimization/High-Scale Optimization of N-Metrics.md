**README:** *High-Scale Optimization of N-Metrics (`NI`, `NN`, `NO`) and Bootstrap Krippendorff’s Alpha*

These optimized implementations preserve the theoretical and methodological framework of **N-Metrics** (`NI`, `NN`, and `NO`) using Weighted Simulation and **Krippendorff’s alpha** with bootstrap confidence intervals, while restructuring their execution to prevent numerical overflows, combinatorial bottlenecks, and runtime crashes in interactive environments as the number of raters ($m$) or records ($n$) scales up.

If you wish to optimise the cores for large panels of evaluators, replace the cores in their respective directories. You can test the optimisation limits using the MAX_EXACT_COMBINATIONS_NI parameter in each core.

krippendorff optimises the standard library and is designed to run in Jupyter Notebook.

Below is the same text in Spanish.

### 1. What They Do and What They Solve

- **Prevent numerical overflows (`OverflowError`, `inf`, and `nan`) on large panels:** With dozens or hundreds of raters ($m$), factorials and combinatorial multiplicities exceed the representable range of standard floating-point arithmetic (`float64`). The optimized versions operate in logarithmic space and normalize values before exponentiating.

- **Accelerate computation on wide panels and large datasets:** They replace repetitive Python loops with vectorized NumPy operations, compress state frequencies where possible, and combine exact enumeration with statistical fallback (Monte Carlo sampling) when the exact combinatorial space becomes computationally intractable.

- **Improve stability across notebooks and scripts:** They prevent errors caused by CSV delimiters or decimal commas, safeguard bootstrap replicates against missing values or zero-variance samples, and avoid child-process crashes (`BrokenProcessPool`) in interactive environments.

- **Protect UI rendering against extreme values:** In the interface (`app.py`), large multiplicities are formatted in normalized or logarithmic notation so that tables and thermodynamic summaries never display `inf`.

### 2. How They Achieve It

#### Logarithmic Arithmetic and *Log-Sum-Exp*

Instead of computing factorials or multiplicities directly in `float` and dividing afterward, the core engines evaluate log-factorials (`lgamma` / `gammaln`) and perform additions and subtractions in log space. By subtracting the maximum log value prior to exponentiation (`exp(x - max_x)`), relative weights remain bounded and preserve exact proportions without overflowing to `inf` or underflowing to `0`.

#### Exact Enumeration vs. Monte Carlo Fallback

When constructing the theoretical macrostate space for a given $(m, k)$ pair:

- If the number of combinations or partitions remains below a configurable threshold (`MAX_EXACT_COMBINATIONS_NI`), the engine performs an exact traversal over valid structures.

- If the combinatorial space exceeds that threshold (e.g., high $m$ paired with moderate-to-high $k$), the engine switches to uniform random sampling across configuration space to deliver a fast, bounded estimate, while empirical sample metrics continue to be computed directly from observed dataset frequencies.

#### NumPy Vectorization and Caching

- In the unified inference engines (`calcular_estadisticas_*_unificada`), state frequencies, pairwise agreements, population weights, and bootstrap replicates are evaluated via vectorized arrays and accumulations (`np.add.at`, `np.dot`, `np.random.multinomial`) rather than iterating replicate-by-replicate in Python.

- In-memory and SQLite caching (`n_metrics_cache.db`) are leveraged to reuse precomputed macrostate dictionaries whenever a $(m, k)$ configuration is repeated.

#### Hardened Data Ingestion and Bootstrap in Krippendorff’s Alpha

- Data loading standardizes column delimiters and decimal separators, safely coercing inputs to numeric arrays and transposing them to match `krippendorff.alpha` conventions (raters as rows, subjects as columns).

- Each bootstrap replicate resamples subjects with replacement using reproducible random generators (`default_rng` / `SeedSequence`), safely handles exceptions or `NaN` outcomes without halting execution, and computes quantiles and standard errors exclusively over valid replicates.

- Configurable worker counts (`MAX_WORKERS`) and optional subject subsampling (`MAX_SAMPLE_SUBJECTS`) adapt execution time to the runtime environment (sequential in notebooks or multi-process in standalone scripts with large matrices).

-------------------------------------------

Estas versiones optimizadas mantienen el marco teórico y metodológico de **N-Métricas** (`NI`, `NN` y `NO`)  con Simulación Ponderada y del **alfa de Krippendorff** con intervalo de confianza bootstrap, pero reestructuran su ejecución para evitar desbordamientos numéricos, cuellos de botella combinatorios y bloqueos en entornos interactivos cuando crecen el número de evaluadores ($m$) o el volumen de registros ($n$).

Si quieres optimizar los cores para grandes paneles de evaluadores, sustituye los cores en su correspondientes directorios. Puedes probar los límites de optimización usando el perámetro MAX_EXACT_COMBINATIONS_NI en cada core.

krippendorff optimiza la librería estándar y está pensado para ejecutarse en Notebook de Jupyter.

### 1. Qué hacen y qué resuelven

- **Evitan desbordamientos (`OverflowError`, `inf` y `nan`) con paneles grandes:** Con decenas o cientos de evaluadores ($m$), los factoriales y las multiplicidades combinatorias superan el rango representable en punto flotante estándar (`float64`). Las versiones optimizadas operan en escala logarítmica y normalizan antes de exponenciar.

- **Aceleran el cálculo en paneles amplios y conjuntos de datos grandes:** Reemplazan bucles repetitivos en Python por operaciones vectorizadas en NumPy, comprimen frecuencias cuando es posible y combinan cálculo exacto con respaldo estadístico (Monte Carlo) cuando el espacio combinatorio exacto deja de ser viable en tiempo razonable.

- **Hacen más estable el flujo de trabajo en notebooks y scripts:** Evitan errores por separadores o comas decimales en CSV, protegen las réplicas bootstrap frente a valores faltantes o varianza nula y previenen fallos de procesos hijos (`BrokenProcessPool`) en entornos interactivos.

- **Protegen la visualización frente a valores extremos:** En la interfaz (`app.py`), evitan que multiplicidades grandes se muestren como `inf` en las tablas y resúmenes termodinámicos.

### 2. Cómo lo hacen

#### Aritmética logarítmica y *log-sum-exp*

En lugar de calcular factoriales o multiplicidades directas en `float` y dividir después, los núcleos calculan logaritmos de factoriales (`lgamma` / `gammaln`) y suman o restan en espacio logarítmico. Al restar el valor logarítmico máximo antes de aplicar la exponencial (`exp(x - max_x)`), los pesos relativos quedan acotados y conservan su proporción sin desbordar a `inf` ni anularse a `0` por *underflow*.

#### Bifurcación entre cálculo exacto y muestreo Monte Carlo

Cuando se construye el espacio de macroestados teóricos para un par $(m, k)$:

- Si el número de combinaciones o particiones no supera un umbral definido (`MAX_EXACT_COMBINATIONS_NI`), se ejecuta el recorrido exacto sobre las estructuras válidas.

- Si el espacio combinatorio supera ese umbral (por ejemplo, combinaciones de $m$ elevado con $k$ moderado o alto), el sistema pasa a muestreo aleatorio sobre el espacio de configuraciones para entregar una estimación rápida y acotada en tiempo, mientras que el cálculo sobre los estados empíricos observados en la matriz sigue ejecutándose directamente sobre las frecuencias del dataset.

#### Vectorización en NumPy y caché

- En los motores unificados (`calcular_estadisticas_*_unificada`), las frecuencias, coincidencias, pesos poblacionales y réplicas bootstrap se evalúan mediante arrays y acumulaciones vectorizadas (`np.add.at`, `np.dot`, `np.random.multinomial`) en lugar de iterar réplica a réplica en Python.

- Se aprovecha la caché en memoria y en SQLite (`n_metrics_cache.db`) para reutilizar resultados ya calculados cuando se repite una configuración.

#### Blindaje del bootstrap y la lectura de datos en Krippendorff

- La lectura normaliza separadores y decimales convirtiendo entradas a numérico de forma segura y transpuesta según la convención de `krippendorff.alpha` (evaluadores en filas, sujetos en columnas).

- Cada réplica bootstrap remuestrea sujetos con reemplazo usando generadores aleatorios reproducibles (`default_rng` / `SeedSequence`), captura excepciones o resultados `NaN` sin interrumpir el bucle y calcula cuantiles y error estándar solo sobre las réplicas válidas.

- El control del número de *workers* (`MAX_WORKERS`) y el submuestreo opcional (`MAX_SAMPLE_SUBJECTS`) permiten adaptar el tiempo de cómputo al entorno (secuencial en notebooks o paralelo en scripts con matrices grandes).
