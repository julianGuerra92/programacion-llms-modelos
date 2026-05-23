import numpy as np
from sklearn.cluster import KMeans

def log_transform_kmeans(X, n_clusters):
    """
    Suaviza una distribución sesgada a la derecha mediante np.log1p 
    y agrupa los datos usando KMeans.
    """
    # 1) Aplicar la transformación logarítmica a toda la matriz X
    X_log = np.log1p(X)
    
    # 2) Instanciar y entrenar el modelo KMeans sobre los datos transformados
    kmeans = KMeans(
        n_clusters=n_clusters, 
        random_state=42, 
        n_init='auto'
    )
    kmeans.fit(X_log)
    
    # 3) Devolver el diccionario con las claves requeridas
    return {
        'labels': kmeans.labels_,
        'centers': kmeans.cluster_centers_
    }