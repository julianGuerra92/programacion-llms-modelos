from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import matthews_corrcoef

def evaluar_clasificador_mcc(X, y, test_size):
    """
    Entrena un RandomForest en datos escalados y evalúa su desempeño
    usando el Coeficiente de Correlación de Matthews (MCC).
    """
    # 1. División de los datos en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X, 
        y, 
        test_size=test_size, 
        random_state=42
    )
    
    # 2. Escalamiento de las características
    scaler = StandardScaler()
    # Ajustamos y transformamos solo en entrenamiento
    X_train_scaled = scaler.fit_transform(X_train)
    # Solo transformamos en prueba para evitar filtración de datos (data leakage)
    X_test_scaled = scaler.transform(X_test)
    
    # 3. Entrenamiento del modelo
    model = RandomForestClassifier(
        n_estimators=50, 
        random_state=42
    )
    model.fit(X_train_scaled, y_train)
    
    # 4. Predicción sobre el conjunto de prueba
    y_pred = model.predict(X_test_scaled)
    
    # 5. Cálculo y retorno del MCC como float
    mcc = matthews_corrcoef(y_test, y_pred)
    
    return float(mcc)