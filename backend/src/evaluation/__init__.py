"""
Evaluation module for text classification models.
"""

from .metrics import ModelEvaluator
from .results_storage import ResultsStorage
from .visualizations import (
    plot_confusion_matrix,
    plot_metrics_comparison,
    plot_latency_distribution,
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_performance_summary,
    save_all_visualizations
)


__all__ = [
    'ModelEvaluator',
    'ResultsStorage',
    'plot_confusion_matrix',
    'plot_metrics_comparison',
    'plot_latency_distribution',
    'plot_roc_curve',
    'plot_precision_recall_curve',
    'plot_performance_summary',
    'save_all_visualizations',
]
