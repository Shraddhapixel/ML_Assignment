from sklearn.naive_bayes import GaussianNB

def build_model():
    return GaussianNB(**{'priors': None, 'var_smoothing': 1e-09})
