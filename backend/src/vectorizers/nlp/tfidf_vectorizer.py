"""
TF-IDF text vectorizer implementation.
"""

from typing import List
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer as SklearnTfidfVectorizer

from backend.src.vectorizers.base_vectorizer import BaseVectorizer

class TfidfTextVectorizer(BaseVectorizer):
    """TF-IDF text vectorizer with configurable parameters."""
    
    def __init__(self, 
                 max_features: int = 5000,
                 ngram_range: list = [1, 2],
                 lowercase: bool = True,
                 **kwargs):
        """Initialize TF-IDF vectorizer.
        
        Args:
            max_features: Maximum number of features to keep
            ngram_range: Range of n-grams to extract
            lowercase: Whether to convert to lowercase
            **kwargs: Additional parameters for sklearn TfidfVectorizer
        """
        super().__init__(**kwargs)
        self.max_features = max_features
        self.ngram_range = tuple(ngram_range)
        self.lowercase = lowercase
        
        # Initialize sklearn TfidfVectorizer
        self.vectorizer = SklearnTfidfVectorizer(
            max_features=max_features,
            ngram_range=tuple(ngram_range),
            lowercase=lowercase,
            **kwargs
        )
    
    def _preprocess_texts(self, texts: List[str]) -> List[str]:
        """Preprocess texts with minimal processing.
        
        Only applies lowercasing, preserves punctuation and stopwords
        as they are essential for harmful text detection.
        
        Args:
            texts: List of text documents
            
        Returns:
            Preprocessed texts
        """
        if self.lowercase:
            return [text.lower() for text in texts]
        return texts
    
    def fit(self, X: List[str]) -> 'TfidfTextVectorizer':
        """Fit the TF-IDF vectorizer on the given texts.
        
        Args:
            X: List of text documents
            
        Returns:
            self
        """
        preprocessed_texts = self._preprocess_texts(X)
        self.vectorizer.fit(preprocessed_texts)
        self.is_fitted = True
        return self
    
    def transform(self, X: List[str]) -> np.ndarray:
        """Transform texts to TF-IDF vectors.
        
        Args:
            X: List of text documents
            
        Returns:
            TF-IDF vectors as numpy array
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before transform")
        
        preprocessed_texts = self._preprocess_texts(X)
        return self.vectorizer.transform(preprocessed_texts).toarray()
    
    def get_feature_names_out(self) -> np.ndarray:
        """Get feature names from the fitted vectorizer.
        
        Returns:
            Array of feature names
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before getting feature names")
        
        return self.vectorizer.get_feature_names_out()
    
    def get_vocabulary(self) -> dict:
        """Get vocabulary from the fitted vectorizer.
        
        Returns:
            Dictionary mapping terms to feature indices
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before getting vocabulary")
        
        return self.vectorizer.vocabulary_
