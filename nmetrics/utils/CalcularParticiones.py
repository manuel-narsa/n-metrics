# Archivo: test_particiones.py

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

if __name__ == "__main__":
    # --- CONFIGURACIÓN DEL RANGO ---
    n_votos_desde = 2
    n_votos_hasta = 37
    k_cajas = 6
    
    print(f"Calculando particiones para el rango n=[{n_votos_desde} - {n_votos_hasta}], max_len={k_cajas}...\n")
    
    total_acumulado = 0
    
    # Bucle para iterar sobre el rango de n_votos
    for n_votos in range(n_votos_desde, n_votos_hasta + 1):
        
        # Convertimos a lista para contarlas
        resultado = list(_get_bounded_partitions(n_votos, k_cajas))
        cant_particiones = len(resultado)
        
        # Sumamos al total
        total_acumulado += cant_particiones
        
        print(f"--- Para n={n_votos:02d} ---")
        print(f"Se han generado {cant_particiones:05d} particiones.")
        
        # Mostramos solo 3 ejemplos por cada n para no llenar la pantalla
        print(f"Ejemplos: {resultado[:3]} ...")
        print("") 
        
    # --- RESULTADO FINAL ---
    print("=" * 50)
    print(f"TOTAL ACUMULADO DE PARTICIONES para n en [{n_votos_desde}, {n_votos_hasta}]: {total_acumulado:,}")
    print("=" * 50)