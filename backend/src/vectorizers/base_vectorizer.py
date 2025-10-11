
from abc import ABC, abstractmethod
import numpy as np
import joblib
import os


class BaseVectorizer(ABC):
    """Abstract base class for text vectorizers."""
    
    def __init__(self, **kwargs):
        """Initialize the vectorizer with given parameters."""
        self.is_fitted = False
        self.params = kwargs
    
    @abstractmethod
    def fit(self, X: list[str]) -> 'BaseVectorizer':
        """Fit the vectorizer on the given texts.
        
        Args:
            X: List of text documents
            
        Returns:
            self
        """
        pass
    
    @abstractmethod
    def transform(self, X: list[str]) -> np.ndarray:
        """Transform texts to vectors.
        
        Args:
            X: List of text documents
            
        Returns:
            Vectorized texts as numpy array
        """
        pass
    
    def fit_transform(self, X: list[str]) -> np.ndarray:
        """Fit the vectorizer and transform texts in one step.
        
        Args:
            X: List of text documents
            
        Returns:
            Vectorized texts as numpy array
        """
        return self.fit(X).transform(X)
    
    def save(self, filepath: str) -> None:
        """Save the fitted vectorizer to disk.
        
        Args:
            filepath: Path to save the vectorizer
        """
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted vectorizer")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
    
    @classmethod
    def load(cls, filepath: str) -> 'BaseVectorizer':
        """Load a fitted vectorizer from disk.
        
        Args:
            filepath: Path to the saved vectorizer
            
        Returns:
            Loaded vectorizer instance
        """
        return joblib.load(filepath)



