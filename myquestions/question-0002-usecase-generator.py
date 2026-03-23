import pandas as pd
import numpy as np
import random
from datetime import timedelta


def generar_caso_de_uso_suavizar_carga_servidor():
    """
    Genera un caso de uso aleatorio para la función suavizar_carga_servidor.
    Retorna un diccionario 'input' con el DataFrame y el span, y el DataFrame 'output' esperado.
    """
    # 1. Parámetro aleatorio para el suavizado
    span_ewma = random.randint(2, 6)
    
    # 2. Generar una serie temporal irregular con posibles "huecos"
    start_date = pd.Timestamp('2024-01-01') + pd.Timedelta(days=random.randint(0, 100))
    current_time = start_date
    
    timestamps = []
    n_lecturas = random.randint(40, 80)
    
    for _ in range(n_lecturas):
        # Sumar un tiempo aleatorio entre 2 y 35 minutos
        current_time += timedelta(minutes=random.randint(2, 35))
        
        # Probabilidad del 10% de que el sensor se caiga y no envíe datos por más de una hora
        if random.random() < 0.10:
            current_time += timedelta(hours=1, minutes=random.randint(10, 30))
            
        timestamps.append(current_time.strftime('%Y-%m-%d %H:%M:%S'))
        
    # Generar cargas de CPU aleatorias (entre 10% y 99%)
    cpu_loads = np.round(np.random.uniform(10.0, 99.0, size=len(timestamps)), 2)
    
    df_in = pd.DataFrame({
        'timestamp': timestamps,
        'cpu_load': cpu_loads
    })
    
    input_dict = {
        'df': df_in,
        'span_ewma': span_ewma
    }
    
    # 3. Calcular el output esperado (solución)
    df_out = df_in.copy()
    
    # Convertir a datetime y poner como índice
    df_out['timestamp'] = pd.to_datetime(df_out['timestamp'])
    df_out = df_out.set_index('timestamp')
    
    # Resamplear por hora ('H' o 'h' dependiendo de la versión de pandas, 'h' es el estándar moderno)
    # y calcular el promedio, rellenando vacíos con forward fill
    df_out = df_out.resample('h').mean()
    df_out['cpu_load'] = df_out['cpu_load'].ffill()
    
    # Calcular la media móvil exponencial
    df_out['load_ewma'] = df_out['cpu_load'].ewm(span=span_ewma).mean()
    
    return input_dict, df_out


# --- Ejemplo de uso ---
if __name__ == "__main__":
    inputs, output_esperado = generar_caso_de_uso_suavizar_carga_servidor()
    print(inputs['df'].head())
    print(f"Span EWMA: {inputs['span_ewma']}")
    print(output_esperado.head())
