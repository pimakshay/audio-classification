"""
Logistic Regression classifier implementation.
"""

from typing import Optional
import numpy as np
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

from backend.src.classifiers.base_classifier import BaseClassifier


class LogisticRegressionClassifier(BaseClassifier):
    """Logistic Regression classifier with configurable parameters."""
    
    def __init__(self,
                 random_state: Optional[int] = None,
                 max_iter: int = 1000,
                 C: float = 1.0,
                 penalty: str = 'l2',
                 solver: str = 'liblinear',
                 **kwargs):
        """Initialize Logistic Regression classifier.
        
        Args:
            random_state: Random state for reproducibility
            max_iter: Maximum number of iterations
            C: Inverse of regularization strength
            penalty: Regularization penalty ('l1', 'l2', 'elasticnet', 'none')
            solver: Algorithm to use ('liblinear', 'lbfgs', 'newton-cg', 'sag', 'saga')
            **kwargs: Additional parameters for sklearn LogisticRegression
        """
        super().__init__(**kwargs)
        self.random_state = random_state
        self.max_iter = max_iter
        self.C = C
        self.penalty = penalty
        self.solver = solver
        
        # Initialize sklearn LogisticRegression
        self.classifier = SklearnLogisticRegression(
            random_state=random_state,
            max_iter=max_iter,
            C=C,
            penalty=penalty,
            solver=solver,
            **kwargs
        )
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LogisticRegressionClassifier':
        """Fit the Logistic Regression classifier on the given data.
        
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
    
    def get_feature_importance(self) -> np.ndarray:
        """Get feature importance (coefficients).
        
        Returns:
            Feature coefficients
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before getting feature importance")
        
        return self.classifier.coef_[0] if len(self.classifier.coef_) == 1 else self.classifier.coef_
    
    def get_intercept(self) -> np.ndarray:
        """Get intercept term.
        
        Returns:
            Intercept values
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before getting intercept")
        
        return self.classifier.intercept_
    
    def get_feature_importance_for_prediction(self, X: np.ndarray) -> np.ndarray:
        """Get feature importance for prediction using Logistic Regression coefficients.
        
        For Logistic Regression, we multiply the coefficients by the actual feature values
        to get the contribution of each feature to the prediction.
        
        Args:
            X: Feature matrix (single sample or batch)
            
        Returns:
            Feature importance scores (higher = more important for prediction)
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before getting feature importance")
        
        # Get coefficients
        coef = self.classifier.coef_  # Shape: (n_classes, n_features)
        
        # For binary classification, we have one set of coefficients
        if coef.shape[0] == 1:
            feature_importance = coef[0]  # Single set of coefficients
        else:
            # For multi-class, use the coefficients for the positive class (class 1)
            feature_importance = coef[1] if coef.shape[0] > 1 else coef[0]
        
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
        report = classification_report(y, predictions, output_dict=True)
        
        # Get confusion matrix
        cm = confusion_matrix(y, predictions)
        
        return {
            'classification_report': report,
            'confusion_matrix': cm.tolist(),
            'accuracy': self.score(X, y)
        }
