import pandas as pd
import numpy as np
import random


def generar_caso_de_uso_procesar_especificaciones():
    """
    Genera un caso de uso aleatorio para la función procesar_especificaciones.
    Retorna un diccionario 'input' con el DataFrame y el DataFrame 'output' esperado.
    """
    colores = ['Rojo', 'Azul', 'Verde', 'Negro', 'Blanco']
    tallas = ['S', 'M', 'L', 'XL']

    # 1. Generar aleatoriedad en el tamaño del dataset
    n_rows = random.randint(30, 80)
    specs_list = []

    # 2. Construir la lista con datos válidos y algo de "ruido"
    for _ in range(n_rows):
        prob = random.random()
        c = random.choice(colores)
        t = random.choice(tallas)

        if prob < 0.75:
            # Formato válido esperado
            specs_list.append(f"Color: {c} | Talla: {t}")
        elif prob < 0.85:
            # Ruido: Falta la talla
            specs_list.append(f"Color: {c}")
        elif prob < 0.95:
            # Ruido: Falta el color
            specs_list.append(f"Talla: {t}")
        else:
            # Ruido: Formato irreconocible o nulo
            specs_list.append(random.choice(
                [np.nan, "Sin informacion", "Agotado"]))

    random.shuffle(specs_list)
    df_in = pd.DataFrame({'specs': specs_list})

    # 3. Calcular el output esperado (solución)
    df_out = df_in.copy()

    # Extraer usando expresiones regulares simples
    df_out['color'] = df_out['specs'].str.extract(r'Color:\s*([A-Za-z]+)')
    df_out['talla'] = df_out['specs'].str.extract(r'Talla:\s*([A-Za-z]+)')

    # Eliminar columna original y filas con nulos en las nuevas columnas
    df_out = df_out.drop(columns=['specs'])
    df_out = df_out.dropna(subset=['color', 'talla'])

    # Construir la tabla dinámica
    if not df_out.empty:
        # Usamos aggfunc='size' para contar las combinaciones
        output_expected = pd.pivot_table(
            df_out,
            index='color',
            columns='talla',
            aggfunc='size',
            fill_value=0
        )
    else:
        output_expected = pd.DataFrame()

    return {'df': df_in}, output_expected


# --- Ejemplo de uso ---
if __name__ == "__main__":
    inputs, output_esperado = generar_caso_de_uso_procesar_especificaciones()
    print(inputs)
    print(output_esperado)
