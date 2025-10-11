"""
Visualization functions for evaluation metrics.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from typing import Dict, Any, List, Optional, Tuple
from sklearn.metrics import roc_curve, precision_recall_curve

# Set non-interactive backend
matplotlib.use('Agg')

# Set style
plt.style.use('default')
sns.set_palette("husl")


def plot_confusion_matrix(metrics: Dict[str, Any], filepath: str, 
                         figsize: Tuple[int, int] = (8, 6)) -> None:
    """Plot confusion matrix as heatmap.
    
    Args:
        metrics: Metrics dictionary
        filepath: Path to save the plot
        figsize: Figure size
    """
    if 'confusion_matrix' not in metrics:
        raise ValueError("Confusion matrix not found in metrics")
    
    cm = np.array(metrics['confusion_matrix'])
    
    plt.figure(figsize=figsize)
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=[f'Predicted {i}' for i in range(cm.shape[1])],
                yticklabels=[f'Actual {i}' for i in range(cm.shape[0])])
    
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    
    # Save plot
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()


def plot_metrics_comparison(metrics: Dict[str, Any], filepath: str,
                           figsize: Tuple[int, int] = (10, 6)) -> None:
    """Plot comparison of precision, recall, and F1-score.
    
    Args:
        metrics: Metrics dictionary
        filepath: Path to save the plot
        figsize: Figure size
    """
    if 'classification_metrics' not in metrics:
        raise ValueError("Classification metrics not found")
    
    cm = metrics['classification_metrics']
    
    # Extract metrics
    precision = cm.get('precision', {})
    recall = cm.get('recall', {})
    f1_score = cm.get('f1_score', {})
    
    # Prepare data
    metrics_names = ['Macro', 'Micro', 'Weighted']
    precision_values = [precision.get('macro', 0), precision.get('micro', 0), precision.get('weighted', 0)]
    recall_values = [recall.get('macro', 0), recall.get('micro', 0), recall.get('weighted', 0)]
    f1_values = [f1_score.get('macro', 0), f1_score.get('micro', 0), f1_score.get('weighted', 0)]
    
    x = np.arange(len(metrics_names))
    width = 0.25
    
    plt.figure(figsize=figsize)
    
    plt.bar(x - width, precision_values, width, label='Precision', alpha=0.8)
    plt.bar(x, recall_values, width, label='Recall', alpha=0.8)
    plt.bar(x + width, f1_values, width, label='F1-Score', alpha=0.8)
    
    plt.xlabel('Metric Type', fontsize=12)
    plt.ylabel('Score', fontsize=12)
    plt.title('Precision, Recall, and F1-Score Comparison', fontsize=14, fontweight='bold')
    plt.xticks(x, metrics_names)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1)
    
    # Add value labels on bars
    for i, (p, r, f) in enumerate(zip(precision_values, recall_values, f1_values)):
        plt.text(i - width, p + 0.01, f'{p:.3f}', ha='center', va='bottom', fontsize=9)
        plt.text(i, r + 0.01, f'{r:.3f}', ha='center', va='bottom', fontsize=9)
        plt.text(i + width, f + 0.01, f'{f:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()


def plot_latency_distribution(metrics: Dict[str, Any], filepath: str,
                             figsize: Tuple[int, int] = (10, 6)) -> None:
    """Plot latency distribution histogram.
    
    Args:
        metrics: Metrics dictionary
        filepath: Path to save the plot
        figsize: Figure size
    """
    if 'performance_metrics' not in metrics or 'latency' not in metrics['performance_metrics']:
        raise ValueError("Latency metrics not found")
    
    latency_metrics = metrics['performance_metrics']['latency']
    
    # Create synthetic latency data based on statistics
    mean = latency_metrics.get('mean_ms', 0)
    std = latency_metrics.get('std_ms', 1)
    min_val = latency_metrics.get('min_ms', 0)
    max_val = latency_metrics.get('max_ms', mean + 3*std)
    
    # Generate synthetic data for visualization
    np.random.seed(42)
    synthetic_data = np.random.normal(mean, std, 1000)
    synthetic_data = np.clip(synthetic_data, min_val, max_val)
    
    plt.figure(figsize=figsize)
    
    plt.hist(synthetic_data, bins=30, alpha=0.7, color='skyblue', edgecolor='black')
    
    # Add vertical lines for statistics
    plt.axvline(mean, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean:.2f} ms')
    plt.axvline(latency_metrics.get('p50_ms', mean), color='green', linestyle='--', linewidth=2, label=f'P50: {latency_metrics.get("p50_ms", mean):.2f} ms')
    plt.axvline(latency_metrics.get('p95_ms', mean + 2*std), color='orange', linestyle='--', linewidth=2, label=f'P95: {latency_metrics.get("p95_ms", mean + 2*std):.2f} ms')
    
    plt.xlabel('Latency (ms)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Latency Distribution', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()


def plot_roc_curve(metrics: Dict[str, Any], y_true: np.ndarray, y_prob: np.ndarray,
                   filepath: str, figsize: Tuple[int, int] = (8, 6)) -> None:
    """Plot ROC curve for binary classification.
    
    Args:
        metrics: Metrics dictionary
        y_true: True labels
        y_prob: Predicted probabilities
        filepath: Path to save the plot
        figsize: Figure size
    """
    if len(np.unique(y_true)) != 2:
        raise ValueError("ROC curve only supported for binary classification")
    
    # Compute ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_prob[:, 1])
    roc_auc = metrics.get('classification_metrics', {}).get('roc_auc', 0)
    
    plt.figure(figsize=figsize)
    
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()


def plot_precision_recall_curve(metrics: Dict[str, Any], y_true: np.ndarray, y_prob: np.ndarray,
                               filepath: str, figsize: Tuple[int, int] = (8, 6)) -> None:
    """Plot Precision-Recall curve for binary classification.
    
    Args:
        metrics: Metrics dictionary
        y_true: True labels
        y_prob: Predicted probabilities
        filepath: Path to save the plot
        figsize: Figure size
    """
    if len(np.unique(y_true)) != 2:
        raise ValueError("Precision-Recall curve only supported for binary classification")
    
    # Compute Precision-Recall curve
    precision, recall, _ = precision_recall_curve(y_true, y_prob[:, 1])
    
    plt.figure(figsize=figsize)
    
    plt.plot(recall, precision, color='blue', lw=2, label='Precision-Recall curve')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    plt.legend(loc="lower left")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()


def plot_performance_summary(metrics: Dict[str, Any], filepath: str,
                            figsize: Tuple[int, int] = (12, 8)) -> None:
    """Plot a comprehensive performance summary.
    
    Args:
        metrics: Metrics dictionary
        filepath: Path to save the plot
        figsize: Figure size
    """
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
    
    # 1. Accuracy and F1-Score
    cm = metrics.get('classification_metrics', {})
    accuracy = cm.get('accuracy', 0)
    f1_macro = cm.get('f1_score', {}).get('macro', 0)
    
    ax1.bar(['Accuracy', 'F1-Score (Macro)'], [accuracy, f1_macro], 
            color=['skyblue', 'lightcoral'], alpha=0.8)
    ax1.set_ylabel('Score')
    ax1.set_title('Model Performance')
    ax1.set_ylim(0, 1)
    ax1.grid(True, alpha=0.3)
    
    # Add value labels
    ax1.text(0, accuracy + 0.02, f'{accuracy:.3f}', ha='center', va='bottom')
    ax1.text(1, f1_macro + 0.02, f'{f1_macro:.3f}', ha='center', va='bottom')
    
    # 2. Latency metrics
    pm = metrics.get('performance_metrics', {})
    latency = pm.get('latency', {})
    
    latency_metrics = ['Mean', 'P50', 'P95', 'P99']
    latency_values = [
        latency.get('mean_ms', 0),
        latency.get('p50_ms', 0),
        latency.get('p95_ms', 0),
        latency.get('p99_ms', 0)
    ]
    
    ax2.bar(latency_metrics, latency_values, color='lightgreen', alpha=0.8)
    ax2.set_ylabel('Latency (ms)')
    ax2.set_title('Latency Statistics')
    ax2.grid(True, alpha=0.3)
    
    # 3. Memory usage
    memory = pm.get('memory', {})
    memory_metrics = ['Initial', 'Peak', 'Average']
    memory_values = [
        memory.get('initial_mb', 0),
        memory.get('peak_mb', 0),
        memory.get('avg_mb', 0)
    ]
    
    ax3.bar(memory_metrics, memory_values, color='gold', alpha=0.8)
    ax3.set_ylabel('Memory (MB)')
    ax3.set_title('Memory Usage')
    ax3.grid(True, alpha=0.3)
    
    # 4. Throughput
    throughput = pm.get('throughput', {})
    throughput_value = throughput.get('samples_per_second', 0)
    
    ax4.bar(['Throughput'], [throughput_value], color='plum', alpha=0.8)
    ax4.set_ylabel('Samples/sec')
    ax4.set_title('Throughput')
    ax4.grid(True, alpha=0.3)
    
    # Add value label
    ax4.text(0, throughput_value + max(throughput_value * 0.05, 1), 
             f'{throughput_value:.1f}', ha='center', va='bottom')
    
    plt.tight_layout()
    
    # Save plot
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    plt.savefig(filepath, dpi=300, bbox_inches='tight')
    plt.close()


def save_all_visualizations(metrics: Dict[str, Any], output_dir: str, 
                           y_true: Optional[np.ndarray] = None,
                           y_prob: Optional[np.ndarray] = None) -> Dict[str, str]:
    """Save all available visualizations.
    
    Args:
        metrics: Metrics dictionary
        output_dir: Output directory
        y_true: True labels (for ROC/PR curves)
        y_prob: Predicted probabilities (for ROC/PR curves)
        
    Returns:
        Dictionary mapping plot names to file paths
    """
    os.makedirs(output_dir, exist_ok=True)
    
    saved_plots = {}
    
    # Confusion matrix
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plot_confusion_matrix(metrics, cm_path)
    saved_plots['confusion_matrix'] = cm_path
    
    # Metrics comparison
    metrics_path = os.path.join(output_dir, "metrics_comparison.png")
    plot_metrics_comparison(metrics, metrics_path)
    saved_plots['metrics_comparison'] = metrics_path
    
    # Latency distribution
    latency_path = os.path.join(output_dir, "latency_distribution.png")
    plot_latency_distribution(metrics, latency_path)
    saved_plots['latency_distribution'] = latency_path
    
    # Performance summary
    summary_path = os.path.join(output_dir, "performance_summary.png")
    plot_performance_summary(metrics, summary_path)
    saved_plots['performance_summary'] = summary_path
    
    # ROC and PR curves (if binary classification)
    if y_true is not None and y_prob is not None and len(np.unique(y_true)) == 2:
        roc_path = os.path.join(output_dir, "roc_curve.png")
        plot_roc_curve(metrics, y_true, y_prob, roc_path)
        saved_plots['roc_curve'] = roc_path
        
        pr_path = os.path.join(output_dir, "precision_recall_curve.png")
        plot_precision_recall_curve(metrics, y_true, y_prob, pr_path)
        saved_plots['precision_recall_curve'] = pr_path
    
    return saved_plots
