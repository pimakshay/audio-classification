from backend.src.classifiers.base_classifier import BaseClassifier
import numpy as np

class NaiveBayesClassifier(BaseClassifier):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'NaiveBayesClassifier':
        self.classifier.fit(X, y)
        self.is_fitted = True
        return self