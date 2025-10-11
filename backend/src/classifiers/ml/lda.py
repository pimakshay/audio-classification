from backend.src.classifiers.base_classifier import BaseClassifier
import numpy as np


class LDAClassifier(BaseClassifier):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LDAClassifier':
        self.classifier.fit(X, y)
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classifier.predict(X)
