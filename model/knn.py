from sklearn.neighbors import KNeighborsClassifier

def build_model():
    return KNeighborsClassifier(**{'algorithm': 'auto', 'leaf_size': 30, 'metric': 'minkowski', 'metric_params': None, 'n_jobs': None, 'n_neighbors': 5, 'p': 2, 'weights': 'uniform'})
