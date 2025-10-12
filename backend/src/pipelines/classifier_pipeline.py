"""
Text classification pipeline that combines vectorizer and classifier.
"""

from typing import List, Optional, Union
from typing import Dict, Any
import numpy as np
import os
import joblib

from backend.src.vectorizers.base_vectorizer import BaseVectorizer
from backend.src.classifiers.base_classifier import BaseClassifier

import logging

logger = logging.getLogger(__name__)


class TextClassificationPipeline:
    """Pipeline that combines text vectorization and classification."""
    
    def __init__(self, 
                 vectorizer: Optional[BaseVectorizer] = None,
                 classifier: Optional[BaseClassifier] = None):
        """Initialize the text classification pipeline.
        
        Args:
            vectorizer: Text vectorizer instance (defaults to TfidfTextVectorizer)
            classifier: Classifier instance (defaults to LogisticRegressionClassifier)
        """
        self.vectorizer = vectorizer or BaseVectorizer()
        self.classifier = classifier or BaseClassifier()
        self.is_fitted = False
        self._training_texts = None
        self._training_labels = None
    
    def fit(self, texts: List[str], labels: List[Union[int, str]]) -> 'TextClassificationPipeline':
        """Fit the pipeline on the given texts and labels.
        
        Args:
            texts: List of text documents
            labels: List of corresponding labels
            
        Returns:
            self
        """
        # Store training data for embedding plots
        self._training_texts = texts.copy()
        self._training_labels = labels.copy()
        
        # Convert labels to numpy array for consistency
        y = np.array(labels)
        
        # Fit vectorizer and transform texts
        X = self.vectorizer.fit_transform(texts)
        
        # Fit classifier
        self.classifier.fit(X, y)
        
        self.is_fitted = True
        return self
    
    def predict(self, texts: List[str]) -> np.ndarray:
        """Make predictions on the given texts.
        
        Args:
            texts: List of text documents
            
        Returns:
            Predicted labels
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before predict")
        
        X = self.vectorizer.transform(texts)
        return self.classifier.predict(X)
    
    def predict_proba(self, texts: List[str]) -> np.ndarray:
        """Predict class probabilities for the given texts.
        
        Args:
            texts: List of text documents
            
        Returns:
            Class probabilities
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before predict_proba")
        
        X = self.vectorizer.transform(texts)
        return self.classifier.predict_proba(X)
    
    def predict_with_explanation(self, texts: List[str], top_n: int = 5) -> tuple:
        """Make predictions with explanations for the given texts.
        
        Args:
            texts: List of text documents
            top_n: Number of top tokens to include in explanation
            
        Returns:
            Tuple of (predictions, probabilities, explanations)
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before predict_with_explanation")
        
        # Transform texts to vectors
        X = self.vectorizer.transform(texts)
        
        # Get predictions and probabilities
        predictions = self.classifier.predict(X)
        probabilities = self.classifier.predict_proba(X)
        
        # Get feature names
        feature_names = self.get_feature_names()
        
        # Generate explanations for each prediction
        explanations = []
        for i, (text, pred, prob) in enumerate(zip(texts, predictions, probabilities)):
            # Get feature importance for this specific prediction
            if hasattr(self.classifier, 'get_feature_importance_for_prediction'):
                # Use classifier-specific feature importance
                importance_scores = self.classifier.get_feature_importance_for_prediction(X[i])
            else:
                # Fallback to TF-IDF weights
                importance_scores = X[i]
            
            # Get top N most important features
            top_indices = np.argsort(np.abs(importance_scores))[-top_n:][::-1]
            top_tokens = [feature_names[idx] for idx in top_indices if importance_scores[idx] != 0]
            
            # Generate explanation based on prediction
            if pred == 1:  # Harmful
                if top_tokens:
                    explanation = f"contains influential tokens: {top_tokens}"
                else:
                    explanation = "flagged as harmful based on overall pattern"
            else:  # Safe
                if top_tokens:
                    explanation = f"no harmful indicators; top tokens: {top_tokens}"
                else:
                    explanation = "classified as safe with low confidence indicators"
            
            explanations.append(explanation)
        
        return predictions, probabilities, explanations
    
    def score(self, texts: List[str], labels: List[Union[int, str]]) -> float:
        """Calculate accuracy score on the given texts and labels.
        
        Args:
            texts: List of text documents
            labels: List of corresponding labels
            
        Returns:
            Accuracy score
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before score")
        
        X = self.vectorizer.transform(texts)
        y = np.array(labels)
        return self.classifier.score(X, y)
    
    def detailed_score(self, texts: List[str], labels: List[Union[int, str]]) -> dict:
        """Calculate detailed performance metrics.
        
        Args:
            texts: List of text documents
            labels: List of corresponding labels
            
        Returns:
            Dictionary with detailed metrics
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before detailed scoring")
        
        X = self.vectorizer.transform(texts)
        y = np.array(labels)
        
        if hasattr(self.classifier, 'detailed_score'):
            return self.classifier.detailed_score(X, y)
        else:
            # Fallback to basic metrics
            predictions = self.predict(texts)
            from sklearn.metrics import classification_report, confusion_matrix
            
            return {
                'classification_report': classification_report(y, predictions, output_dict=True),
                'confusion_matrix': confusion_matrix(y, predictions).tolist(),
                'accuracy': self.score(texts, labels)
            }
    
    def save(self, model_dir: str, save_embedding_plot: bool = False) -> None:
        """Save the entire pipeline to disk.
        
        Args:
            model_dir: Directory to save the pipeline components
            save_embedding_plot: Whether to save the embedding plot
        """
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted pipeline")
        
        os.makedirs(model_dir, exist_ok=True)
        
        # Save vectorizer
        vectorizer_path = os.path.join(model_dir, "vectorizer.joblib")

        if save_embedding_plot:
            embedding_plot_path = os.path.join(model_dir, "embedding_plot.png")
            self.vectorizer.save_embedding_plot(embedding_plot_path)

        self.vectorizer.save(vectorizer_path)
        
        # Save classifier
        classifier_path = os.path.join(model_dir, "classifier.joblib")
        self.classifier.save(classifier_path)
        
        # Save pipeline metadata
        metadata = {
            'is_fitted': self.is_fitted,
            'vectorizer_type': type(self.vectorizer).__name__,
            'classifier_type': type(self.classifier).__name__
        }
        metadata_path = os.path.join(model_dir, "pipeline_metadata.joblib")
        joblib.dump(metadata, metadata_path)
        return model_dir
    
    @classmethod
    def load(cls, model_dir: str) -> 'TextClassificationPipeline':
        """Load a saved pipeline from disk.
        
        Args:
            model_dir: Directory containing the saved pipeline
            
        Returns:
            Loaded pipeline instance
        """
        # Load vectorizer
        vectorizer_path = os.path.join(model_dir, "vectorizer.joblib")
        vectorizer = BaseVectorizer.load(vectorizer_path)
        
        # Load classifier
        classifier_path = os.path.join(model_dir, "classifier.joblib")
        classifier = BaseClassifier.load(classifier_path)
        
        # Create pipeline instance
        pipeline = cls(vectorizer=vectorizer, classifier=classifier)
        
        # Load metadata
        metadata_path = os.path.join(model_dir, "pipeline_metadata.joblib")
        if os.path.exists(metadata_path):
            metadata = joblib.load(metadata_path)
            pipeline.is_fitted = metadata.get('is_fitted', True)
        
        return pipeline
    
    def get_feature_names(self) -> np.ndarray:
        """Get feature names from the vectorizer.
        
        Returns:
            Array of feature names
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before getting feature names")
        
        if hasattr(self.vectorizer, 'get_feature_names_out'):
            return self.vectorizer.get_feature_names_out()
        else:
            raise AttributeError("Vectorizer does not support feature names")
    
    def get_feature_importance(self) -> Optional[np.ndarray]:
        """Get feature importance from the classifier.
        
        Returns:
            Feature importance array or None if not supported
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before getting feature importance")
        
        if hasattr(self.classifier, 'get_feature_importance'):
            return self.classifier.get_feature_importance()
        else:
            return None
    
    def save_embedding_plot(self, filepath: str, method: str = 'pca', figsize: tuple = (10, 8)) -> None:
        """Save 2D embedding visualization of training data.
        
        Args:
            filepath: Path to save the PNG file
            method: Dimensionality reduction method ('pca', 'tsne', 'umap')
            figsize: Figure size for the plot
        """
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before creating embedding plot")
        
        if self._training_texts is None or self._training_labels is None:
            raise ValueError("No training data available for embedding plot")
        
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')  # Use non-interactive backend
        
        # Transform training texts to vectors
        X = self.vectorizer.transform(self._training_texts)
        labels = np.array(self._training_labels)
        
        # Apply dimensionality reduction
        if method.lower() == 'pca':
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=2, random_state=42)
            X_2d = reducer.fit_transform(X.toarray() if hasattr(X, 'toarray') else X)
            xlabel, ylabel = "PC1", "PC2"
            
        elif method.lower() == 'tsne':
            from sklearn.manifold import TSNE
            reducer = TSNE(n_components=2, random_state=42, perplexity=min(30, len(X)-1))
            X_2d = reducer.fit_transform(X.toarray() if hasattr(X, 'toarray') else X)
            xlabel, ylabel = "t-SNE 1", "t-SNE 2"
            
        elif method.lower() == 'umap':
            try:
                import umap
                reducer = umap.UMAP(n_components=2, random_state=42)
                X_2d = reducer.fit_transform(X.toarray() if hasattr(X, 'toarray') else X)
                xlabel, ylabel = "UMAP 1", "UMAP 2"
            except ImportError:
                raise ImportError("UMAP not available. Install with: pip install umap-learn")
        else:
            raise ValueError(f"Unknown method: {method}. Choose from 'pca', 'tsne', 'umap'")
        
        # Create the plot
        plt.figure(figsize=figsize)
        
        # Get unique labels and assign colors
        unique_labels = np.unique(labels)
        colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
        label_names = {0: 'safe', 1: 'harmful'}  # Default binary classification
        
        # Plot each class separately
        for i, label in enumerate(unique_labels):
            mask = labels == label
            label_name = label_names.get(label, f'class_{label}')
            color = colors[i % len(colors)]
            
            plt.scatter(X_2d[mask, 0], X_2d[mask, 1], 
                       c=color, label=f'{label_name} (n={np.sum(mask)})', 
                       alpha=0.7, s=50)
        
        # Customize the plot
        plt.xlabel(xlabel, fontsize=12)
        plt.ylabel(ylabel, fontsize=12)
        
        # Create title with vectorizer parameters
        title_parts = [f"2D {method.upper()} Projection of Text Embeddings"]
        if hasattr(self.vectorizer, 'max_features'):
            title_parts.append(f"Max Features: {self.vectorizer.max_features}")
        if hasattr(self.vectorizer, 'ngram_range'):
            title_parts.append(f"N-grams: {self.vectorizer.ngram_range}")
        
        plt.title('\n'.join(title_parts), fontsize=14, pad=20)
        plt.legend(fontsize=10, loc='best')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save the plot
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Embedding plot saved to: {filepath}")
    
    def evaluate(self, X_test: List[str], y_test: List[Union[int, str]], 
                 output_dir: Optional[str] = None, run_name: Optional[str] = None) -> Dict[str, Any]:
        """Comprehensive evaluation of the pipeline.
        
        Args:
            X_test: Test texts
            y_test: Test labels
            output_dir: Directory to save results (optional)
            run_name: Name for this evaluation run (optional)
            
        Returns:
            Dictionary containing all computed metrics
        """
        from backend.src.evaluation.metrics import ModelEvaluator
        from backend.src.evaluation.results_storage import ResultsStorage
        from backend.src.evaluation.visualizations import save_all_visualizations
        
        if not self.is_fitted:
            raise ValueError("Pipeline must be fitted before evaluation")
        
        # Create evaluator and compute metrics
        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate(
            pipeline=self,
            X_test=X_test,
            y_test=y_test,
            X_train=self._training_texts,
            y_train=self._training_labels
        )
        
        # Save results if output directory provided
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            
            # Generate run name if not provided
            if run_name is None:
                from datetime import datetime
                run_name = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Save all formats
            storage = ResultsStorage()
            saved_files = storage.save_all(metrics, output_dir, run_name)
            
            # Save visualizations
            try:
                # Get predictions and probabilities for ROC/PR curves
                predictions = self.predict(X_test)
                probabilities = self.predict_proba(X_test)
                
                viz_files = save_all_visualizations(
                    metrics, output_dir, 
                    y_true=np.array(y_test),
                    y_prob=probabilities
                )
                saved_files.update(viz_files)
                
                logger.info(f"Evaluation results saved to: {output_dir}")
                logger.info(f"Files created: {list(saved_files.keys())}")
                
            except Exception as e:
                logger.info(f"Warning: Could not create visualizations: {e}")
        
        return metrics
