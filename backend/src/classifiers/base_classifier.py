"""
Base classes for Classifiers.
"""

from abc import ABC, abstractmethod
import numpy as np
import joblib
import os


class BaseClassifier(ABC):
    """Abstract base class for text classifiers."""
    
    def __init__(self, **kwargs):
        """Initialize the classifier with given parameters."""
        self.is_fitted = False
        self.params = kwargs
    
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'BaseClassifier':
        """Fit the classifier on the given data.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            self
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions on the given data.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted labels
        """
        pass
    
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Class probabilities
        """
        pass
    
    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Calculate accuracy score.
        
        Args:
            X: Feature matrix
            y: True labels
            
        Returns:
            Accuracy score
        """
        from sklearn.metrics import accuracy_score
        predictions = self.predict(X)
        return accuracy_score(y, predictions)
    
    def save(self, filepath: str) -> None:
        """Save the fitted classifier to disk.
        
        Args:
            filepath: Path to save the classifier
        """
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted classifier")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
    
    @classmethod
    def load(cls, filepath: str) -> 'BaseClassifier':
        """Load a fitted classifier from disk.
        
        Args:
            filepath: Path to the saved classifier
            
        Returns:
            Loaded classifier instance
        """
        return joblib.load(filepath)
