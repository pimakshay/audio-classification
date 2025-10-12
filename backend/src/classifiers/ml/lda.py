"""
Linear Discriminant Analysis (LDA) classifier implementation.
"""

from typing import Optional
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import classification_report, confusion_matrix

from backend.src.classifiers.base_classifier import BaseClassifier


class LDAClassifier(BaseClassifier):
    """Linear Discriminant Analysis classifier for text classification."""
    
    def __init__(self,
                 solver: str = 'svd',
                 shrinkage: Optional[str] = None,
                 n_components: Optional[int] = None,
                 **kwargs):
        """Initialize LDA classifier.
        
        Args:
            solver: Solver to use ('svd', 'lsqr', 'eigen')
            shrinkage: Shrinkage parameter (None, 'auto', or float between 0 and 1)
            n_components: Number of components for dimensionality reduction
            **kwargs: Additional parameters for sklearn LinearDiscriminantAnalysis
        """
        super().__init__(**kwargs)
        self.solver = solver
        self.shrinkage = shrinkage
        self.n_components = n_components
        
        # Initialize sklearn LinearDiscriminantAnalysis
        self.classifier = LinearDiscriminantAnalysis(
            solver=solver,
            shrinkage=shrinkage,
            n_components=n_components,
            **kwargs
        )
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LDAClassifier':
        """Fit the LDA classifier on the given data.
        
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
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project data to maximize class separation.
        
        Args:
            X: Feature matrix
            
        Returns:
            Transformed features
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before transform")
        
        return self.classifier.transform(X)
    
    def get_coef(self) -> np.ndarray:
        """Get weight vectors.
        
        Returns:
            Weight vectors
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before getting coefficients")
        
        return self.classifier.coef_
    
    def get_explained_variance_ratio(self) -> Optional[np.ndarray]:
        """Get percentage of variance explained by each component.
        
        Returns:
            Explained variance ratio or None if not available
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before getting explained variance")
        
        return self.classifier.explained_variance_ratio_ if hasattr(self.classifier, 'explained_variance_ratio_') else None
    
    def get_feature_importance_for_prediction(self, X: np.ndarray) -> np.ndarray:
        """Get feature importance for prediction using LDA coefficients.
        
        For LDA, we use the discriminant coefficients (coef_) which represent
        the weight of each feature in the linear discriminant function.
        
        Args:
            X: Feature matrix (single sample or batch)
            
        Returns:
            Feature importance scores (higher = more important for prediction)
        """
        if not self.is_fitted:
            raise ValueError("Classifier must be fitted before getting feature importance")
        
        # Get LDA coefficients (discriminant weights)
        coef = self.classifier.coef_  # Shape: (n_classes - 1, n_features)
        
        # For binary classification, we have one discriminant function
        # The coefficients represent how much each feature contributes to the decision
        if coef.shape[0] == 1:
            feature_importance = coef[0]  # Single discriminant function
        else:
            # For multi-class, use the first discriminant function
            feature_importance = coef[0]
        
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