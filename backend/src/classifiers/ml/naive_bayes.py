"""
Naive Bayes classifier implementation.
"""

from typing import Optional
import numpy as np
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix

from backend.src.classifiers.base_classifier import BaseClassifier


class NaiveBayesClassifier(BaseClassifier):
    """Naive Bayes classifier for text classification."""
    
    def __init__(self,
                 alpha: float = 1.0,
                 fit_prior: bool = True,
                 **kwargs):
        """Initialize Naive Bayes classifier.
        
        Args:
            alpha: Additive (Laplace/Lidstone) smoothing parameter (0 for no smoothing)
            fit_prior: Whether to learn class prior probabilities
            **kwargs: Additional parameters for sklearn MultinomialNB
        """
        super().__init__(**kwargs)
        self.alpha = alpha
        self.fit_prior = fit_prior
        
        # Initialize sklearn MultinomialNB
        self.classifier = MultinomialNB(
            alpha=alpha,
            fit_prior=fit_prior,
            **kwargs
        )
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'NaiveBayesClassifier':
        """Fit the Naive Bayes classifier on the given data.
        
        Args:
            X: Feature matrix
            y: Target labels
            
        Returns:
            self
        """
        self.classifier.fit(X, y)
        self.is_fitted = True
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions on the given data.
        
        Args:
            X: Feature matrix
            
        Returns:
            Predicted labels
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before predict")
        
        return self.classifier.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities.
        
        Args:
            X: Feature matrix
            
        Returns:
            Class probabilities
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before predict_proba")
        
        return self.classifier.predict_proba(X)
    
    def get_class_priors(self) -> np.ndarray:
        """Get class prior probabilities.
        
        Returns:
            Class prior probabilities
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before getting class priors")
        
        return self.classifier.class_prior_
    
    def get_feature_log_prob(self) -> np.ndarray:
        """Get empirical log probability of features given a class.
        
        Returns:
            Feature log probabilities
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before getting feature log probabilities")
        
        return self.classifier.feature_log_prob_
    
    def get_feature_importance_for_prediction(self, X: np.ndarray) -> np.ndarray:
        """Get feature importance for prediction using Naive Bayes log probabilities.
        
        For Naive Bayes, we calculate the difference in log probabilities between classes
        for each feature, weighted by the actual feature values in the input.
        
        Args:
            X: Feature matrix (single sample or batch)
            
        Returns:
            Feature importance scores (higher = more important for prediction)
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before getting feature importance")
        
        # Get log probabilities for each class
        log_probs = self.classifier.feature_log_prob_  # Shape: (n_classes, n_features)
        
        # Calculate difference between harmful (class 1) and safe (class 0) log probabilities
        # This gives us how much each feature contributes to the harmful vs safe decision
        feature_importance = log_probs[1] - log_probs[0]  # harmful - safe
        
        # Weight by actual feature values to get contribution for this specific input
        if X.ndim == 1:
            # Single sample
            return feature_importance * X
        else:
            # Batch of samples
            return feature_importance * X

    def detailed_score(self, X: np.ndarray, y: np.ndarray) -> dict:
        """Calculate detailed performance metrics.
        
        Args:
            X: Feature matrix
            y: True labels
            
        Returns:
            Dictionary with detailed metrics
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before detailed scoring")
        
        predictions = self.predict(X)
        
        # Get classification report as dictionary
        report = classification_report(y, predictions, output_dict=True, zero_division=0)
        
        # Get confusion matrix
        cm = confusion_matrix(y, predictions)
        
        return {
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'accuracy': self.score(X, y)
        }