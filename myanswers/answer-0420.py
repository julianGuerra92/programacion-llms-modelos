import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

def pipeline_clasificacion_balanceada(X, y, test_size, random_state):
    """
    Entrena un pipeline de clasificación balanceada y retorna métricas de desempeño.
    """
    # 1) División de los datos con estratificación
    X_train, X_test, y_train, y_test = train_test_split(
        X, 
        y, 
        test_size=test_size, 
        random_state=random_state, 
        stratify=y
    )
    
    # 2) Construcción del Pipeline
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', LogisticRegression(
            max_iter=500, 
            class_weight='balanced', 
            random_state=random_state
        ))
    ])
    
    # 3) Entrenamiento del modelo
    pipeline.fit(X_train, y_train)
    
    # 4) Predicción sobre el conjunto de prueba
    y_pred = pipeline.predict(X_test)
    
    # 5 & 6) Cálculo de métricas y retorno del diccionario esperado
    resultados = {
        'accuracy': float(accuracy_score(y_test, y_pred)),
        'f1': float(f1_score(y_test, y_pred)),
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }
    
    return resultados