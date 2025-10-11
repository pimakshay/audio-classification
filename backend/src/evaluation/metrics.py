"""
Comprehensive evaluation metrics for text classification models.
"""

import time
import psutil
import numpy as np
from typing import List, Dict, Any, Union, Optional
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    precision_recall_curve, roc_curve
)
from datetime import datetime


class ModelEvaluator:
    """Comprehensive model evaluator for text classification pipelines."""
    
    def __init__(self):
        """Initialize the model evaluator."""
        self.metrics = {}
        self.predictions = None
        self.probabilities = None
        self.latency_times = []
        self.memory_usage = []
    
    def evaluate(self, pipeline, X_test: List[str], y_test: List[Union[int, str]], 
                 X_train: Optional[List[str]] = None, y_train: Optional[List[Union[int, str]]] = None) -> Dict[str, Any]:
        """Comprehensive evaluation of a text classification pipeline.
        
        Args:
            pipeline: Trained TextClassificationPipeline
            X_test: Test texts
            y_test: Test labels
            X_train: Training texts (optional, for dataset info)
            y_train: Training labels (optional, for dataset info)
            
        Returns:
            Dictionary containing all computed metrics
        """
        if not pipeline.is_fitted:
            raise ValueError("Pipeline must be fitted before evaluation")
        
        # Convert labels to numpy arrays
        y_test = np.array(y_test)
        if y_train is not None:
            y_train = np.array(y_train)
        
        # Compute all metrics
        self._compute_model_info(pipeline)
        self._compute_dataset_info(X_train, y_train, X_test, y_test)
        self._compute_predictions_and_probabilities(pipeline, X_test)
        self._compute_classification_metrics(y_test)
        self._compute_performance_metrics(pipeline, X_test)
        
        return self.metrics
    
    def _compute_model_info(self, pipeline):
        """Extract model information."""
        self.metrics['model_info'] = {
            'vectorizer': type(pipeline.vectorizer).__name__,
            'classifier': type(pipeline.classifier).__name__,
            'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'vectorizer_params': self._extract_params(pipeline.vectorizer),
            'classifier_params': self._extract_params(pipeline.classifier)
        }
    
    def _extract_params(self, obj) -> Dict[str, Any]:
        """Extract parameters from an object."""
        params = {}
        if hasattr(obj, 'params'):
            params.update(obj.params)
        
        # Extract common parameters
        common_params = ['max_features', 'ngram_range', 'lowercase', 'random_state', 
                        'max_iter', 'C', 'penalty', 'solver']
        
        for param in common_params:
            if hasattr(obj, param):
                params[param] = getattr(obj, param)
        
        return params
    
    def _compute_dataset_info(self, X_train, y_train, X_test, y_test):
        """Compute dataset information."""
        self.metrics['dataset_info'] = {
            'train_size': len(X_train) if X_train is not None else None,
            'test_size': len(X_test),
            'classes': sorted(np.unique(y_test).tolist()),
            'class_distribution': self._compute_class_distribution(y_test),
            'train_class_distribution': self._compute_class_distribution(y_train) if y_train is not None else None
        }
    
    def _compute_class_distribution(self, labels) -> Dict[str, int]:
        """Compute class distribution."""
        if labels is None:
            return {}
        
        unique, counts = np.unique(labels, return_counts=True)
        return {str(label): int(count) for label, count in zip(unique, counts)}
    
    def _compute_predictions_and_probabilities(self, pipeline, X_test):
        """Compute predictions and probabilities with timing."""
        self.latency_times = []
        self.memory_usage = []
        
        # Measure memory before predictions
        process = psutil.Process()
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Make predictions with timing
        predictions = []
        probabilities = []
        
        for text in X_test:
            start_time = time.time()
            
            pred = pipeline.predict([text])
            prob = pipeline.predict_proba([text])
            
            end_time = time.time()
            latency_ms = (end_time - start_time) * 1000
            
            predictions.append(pred[0])
            probabilities.append(prob[0])
            self.latency_times.append(latency_ms)
            
            # Track memory usage
            current_memory = process.memory_info().rss / 1024 / 1024  # MB
            self.memory_usage.append(current_memory)
        
        self.predictions = np.array(predictions)
        self.probabilities = np.array(probabilities)
        
        # Store peak memory
        peak_memory = max(self.memory_usage) if self.memory_usage else initial_memory
        self.metrics['performance_metrics'] = {
            'memory': {
                'initial_mb': initial_memory,
                'peak_mb': peak_memory,
                'avg_mb': np.mean(self.memory_usage) if self.memory_usage else initial_memory
            }
        }
    
    def _compute_classification_metrics(self, y_test):
        """Compute classification metrics."""
        # Basic metrics
        accuracy = accuracy_score(y_test, self.predictions)
        
        # Multi-class metrics
        precision_macro = precision_score(y_test, self.predictions, average='macro', zero_division=0)
        precision_micro = precision_score(y_test, self.predictions, average='micro', zero_division=0)
        precision_weighted = precision_score(y_test, self.predictions, average='weighted', zero_division=0)
        
        recall_macro = recall_score(y_test, self.predictions, average='macro', zero_division=0)
        recall_micro = recall_score(y_test, self.predictions, average='micro', zero_division=0)
        recall_weighted = recall_score(y_test, self.predictions, average='weighted', zero_division=0)
        
        f1_macro = f1_score(y_test, self.predictions, average='macro', zero_division=0)
        f1_micro = f1_score(y_test, self.predictions, average='micro', zero_division=0)
        f1_weighted = f1_score(y_test, self.predictions, average='weighted', zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(y_test, self.predictions, average=None, zero_division=0)
        recall_per_class = recall_score(y_test, self.predictions, average=None, zero_division=0)
        f1_per_class = f1_score(y_test, self.predictions, average=None, zero_division=0)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, self.predictions)
        
        # Per-class metrics dictionary
        unique_classes = np.unique(y_test)
        per_class_metrics = {}
        for i, class_label in enumerate(unique_classes):
            per_class_metrics[str(class_label)] = {
                'precision': float(precision_per_class[i]) if i < len(precision_per_class) else 0.0,
                'recall': float(recall_per_class[i]) if i < len(recall_per_class) else 0.0,
                'f1': float(f1_per_class[i]) if i < len(f1_per_class) else 0.0
            }
        
        # ROC AUC (for binary classification)
        roc_auc = None
        if len(unique_classes) == 2:
            try:
                roc_auc = roc_auc_score(y_test, self.probabilities[:, 1])
            except:
                roc_auc = None
        
        self.metrics['classification_metrics'] = {
            'accuracy': float(accuracy),
            'precision': {
                'macro': float(precision_macro),
                'micro': float(precision_micro),
                'weighted': float(precision_weighted)
            },
            'recall': {
                'macro': float(recall_macro),
                'micro': float(recall_micro),
                'weighted': float(recall_weighted)
            },
            'f1_score': {
                'macro': float(f1_macro),
                'micro': float(f1_micro),
                'weighted': float(f1_weighted)
            },
            'per_class': per_class_metrics,
            'roc_auc': float(roc_auc) if roc_auc is not None else None
        }
        
        self.metrics['confusion_matrix'] = cm.tolist()
        
        # Classification report
        self.metrics['classification_report'] = classification_report(
            y_test, self.predictions, output_dict=True, zero_division=0
        )
    
    def _compute_performance_metrics(self, pipeline, X_test):
        """Compute performance metrics (latency, throughput)."""
        if not self.latency_times:
            return
        
        latency_times = np.array(self.latency_times)
        
        # Latency statistics
        latency_metrics = {
            'mean_ms': float(np.mean(latency_times)),
            'std_ms': float(np.std(latency_times)),
            'min_ms': float(np.min(latency_times)),
            'max_ms': float(np.max(latency_times)),
            'p50_ms': float(np.percentile(latency_times, 50)),
            'p95_ms': float(np.percentile(latency_times, 95)),
            'p99_ms': float(np.percentile(latency_times, 99))
        }
        
        # Throughput
        total_time = np.sum(latency_times) / 1000  # Convert to seconds
        throughput = len(X_test) / total_time if total_time > 0 else 0
        
        # Update performance metrics
        self.metrics['performance_metrics'].update({
            'latency': latency_metrics,
            'throughput': {
                'samples_per_second': float(throughput),
                'total_time_seconds': float(total_time)
            }
        })
    
    def get_metrics_dict(self) -> Dict[str, Any]:
        """Get the complete metrics dictionary."""
        return self.metrics
    
    def get_summary(self) -> str:
        """Get a summary of key metrics."""
        if not self.metrics:
            return "No metrics computed yet."
        
        cm = self.metrics['classification_metrics']
        pm = self.metrics['performance_metrics']
        
        summary = f"""
Model Performance Summary:
========================
Accuracy: {cm['accuracy']:.3f}
F1-Score (macro): {cm['f1_score']['macro']:.3f}
Precision (macro): {cm['precision']['macro']:.3f}
Recall (macro): {cm['recall']['macro']:.3f}

Performance:
Mean Latency: {pm['latency']['mean_ms']:.2f} ms
Throughput: {pm['throughput']['samples_per_second']:.1f} samples/sec
Peak Memory: {pm['memory']['peak_mb']:.1f} MB
"""
        return summary
