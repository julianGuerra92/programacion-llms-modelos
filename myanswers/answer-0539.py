import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def clasificar_datos(X_train, y_train, X_test):
    """
    Normaliza los datos, entrena un clasificador de Regresión Logística
    y devuelve las predicciones sobre prueba y el accuracy sobre entrenamiento.
    """
    # 1. Instanciar el escalador y normalizar los datos
    scaler = StandardScaler()
    
    # Ajustamos y transformamos el conjunto de entrenamiento
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Solo transformamos el conjunto de prueba
    X_test_scaled = scaler.transform(X_test)
    
    # 2. Instanciar y entrenar el modelo de Regresión Logística
    modelo = LogisticRegression(
        random_state=42, 
        max_iter=1000
    )
    modelo.fit(X_train_scaled, y_train)
    
    # 3. Generar predicciones sobre el conjunto de prueba
    predicciones = modelo.predict(X_test_scaled)
    
    # 4. Calcular el accuracy sobre el conjunto de entrenamiento
    predicciones_train = modelo.predict(X_train_scaled)
    accuracy_train = float(accuracy_score(y_train, predicciones_train))
    
    # Devolver la tupla solicitada
    return (predicciones, accuracy_train)