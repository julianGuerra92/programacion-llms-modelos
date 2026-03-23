import numpy as np
import random
import warnings
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.metrics import average_precision_score


def generar_caso_de_uso_evaluar_fraude_prauc():
    """
    Genera un caso de uso aleatorio para la función evaluar_fraude_prauc.
    Retorna un diccionario 'input' con las matrices particionadas y el 'output' esperado.
    """
    # Ignorar posibles advertencias de convergencia de LinearSVC por rapidez en la generación
    warnings.filterwarnings('ignore', category=UserWarning)
    
    # 1. Generar aleatoriedad en el tamaño y características del dataset
    n_samples = random.randint(1500, 3000)
    n_features = random.randint(10, 20)
    
    # 2. Crear un dataset altamente desbalanceado (aprox 99% clase 0, 1% clase 1)
    X, y = make_classification(
        n_samples=n_samples, 
        n_features=n_features, 
        n_informative=random.randint(5, 8),
        weights=[0.99], # Desbalanceo masivo
        random_state=random.randint(1, 1000)
    )
    
    # 3. Dividir en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        stratify=y, # Importante estratificar cuando hay desbalanceo
        random_state=random.randint(1, 1000)
    )
    
    input_dict = {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test
    }
    
    # 4. Calcular el output esperado (solución)
    modelo_esperado = LinearSVC(class_weight='balanced', random_state=42, max_iter=2000)
    modelo_esperado.fit(X_train, y_train)
    
    # Usar decision_function en lugar de predict para obtener los puntajes continuos
    y_scores = modelo_esperado.decision_function(X_test)
    
    # Calcular el Área bajo la Curva Precision-Recall
    pr_auc = average_precision_score(y_test, y_scores)
    
    output_expected = {
        'modelo': modelo_esperado,
        'pr_auc': pr_auc
    }
    
    return input_dict, output_expected


# --- Ejemplo de uso ---
if __name__ == "__main__":
    inputs, output_esperado = generar_caso_de_uso_evaluar_fraude_prauc()
    print("Dimensiones de X_train:", inputs['X_train'].shape)
    print("Proporción de fraude en y_test:", sum(inputs['y_test']) / len(inputs['y_test']))
    print("PR-AUC Esperado:", output_esperado['pr_auc'])
