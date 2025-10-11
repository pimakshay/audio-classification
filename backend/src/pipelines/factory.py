"""
Factory class for creating text classification pipelines with different combinations.
"""

from typing import Optional, Dict, Any
from backend.src.pipelines.classifier_pipeline import TextClassificationPipeline
from backend.src.classifiers.ml.logistic_regression import LogisticRegressionClassifier
from backend.src.vectorizers.nlp.tfidf_vectorizer import TfidfTextVectorizer
from backend.src.classifiers.ml.lda import LDAClassifier
from backend.src.classifiers.ml.naive_bayes import NaiveBayesClassifier


class TextClassifierFactory:
    """Factory for creating text classification pipelines."""
    
    @staticmethod
    def create_pipeline(vectorizer_type: str = "tfidf",
                       classifier_type: str = "logistic_regression",
                       vectorizer_params: Optional[Dict[str, Any]] = None,
                       classifier_params: Optional[Dict[str, Any]] = None) -> TextClassificationPipeline:
        """Create a text classification pipeline with specified components.
        
        Args:
            vectorizer_type: Type of vectorizer ("tfidf")
            classifier_type: Type of classifier ("logistic_regression")
            vectorizer_params: Parameters for the vectorizer
            classifier_params: Parameters for the classifier
            
        Returns:
            Configured TextClassificationPipeline instance
        """
        # Default parameters
        vectorizer_params = vectorizer_params or {}
        classifier_params = classifier_params or {}
        
        # Create vectorizer
        if vectorizer_type == "tfidf":
            vectorizer = TfidfTextVectorizer(**vectorizer_params)
        else:
            raise ValueError(f"Unknown vectorizer type: {vectorizer_type}")
        
        # Create classifier
        if classifier_type == "logistic_regression":
            classifier = LogisticRegressionClassifier(**classifier_params)
        elif classifier_type == "lda":
            classifier = LDAClassifier(**classifier_params)
        elif classifier_type == "naive_bayes":
            classifier = NaiveBayesClassifier(**classifier_params)
        else:
            raise ValueError(f"Unknown classifier type: {classifier_type}")
        
        return TextClassificationPipeline(vectorizer=vectorizer, classifier=classifier)
    
    @staticmethod
    def get_available_vectorizers() -> list:
        """Get list of available vectorizer types.
        
        Returns:
            List of available vectorizer type names
        """
        return ["tfidf"]
    
    @staticmethod
    def get_available_classifiers() -> list:
        """Get list of available classifier types.
        
        Returns:
            List of available classifier type names
        """
        return ["logistic_regression", "lda", "naive_bayes"]
    
    @staticmethod
    def create_default_pipeline() -> TextClassificationPipeline:
        """Create a pipeline with default settings.
        
        Returns:
            TextClassificationPipeline with default TF-IDF and Logistic Regression
        """
        return TextClassifierFactory.create_pipeline()
    
    @staticmethod
    def create_high_accuracy_pipeline() -> TextClassificationPipeline:
        """Create a pipeline optimized for high accuracy.
        
        Returns:
            TextClassificationPipeline with optimized parameters
        """
        return TextClassifierFactory.create_pipeline(
            vectorizer_params={
                "max_features": 10000,
                "ngram_range": (1, 3),
                "lowercase": True
            },
            classifier_params={
                "random_state": 42,
                "max_iter": 2000,
                "C": 0.1
            }
        )
    
    @staticmethod
    def create_fast_pipeline() -> TextClassificationPipeline:
        """Create a pipeline optimized for speed.
        
        Returns:
            TextClassificationPipeline with fast parameters
        """
        return TextClassifierFactory.create_pipeline(
            vectorizer_params={
                "max_features": 2000,
                "ngram_range": (1, 1),
                "lowercase": True
            },
            classifier_params={
                "random_state": 42,
                "max_iter": 500,
                "C": 1.0
            }
        )
