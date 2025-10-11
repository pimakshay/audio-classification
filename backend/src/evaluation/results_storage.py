"""
Results storage utilities for saving evaluation metrics in multiple formats.
"""

import json
import csv
import os
from typing import Dict, Any, List, Optional
from datetime import datetime
from tabulate import tabulate


class ResultsStorage:
    """Utility class for saving evaluation results in multiple formats."""
    
    def __init__(self):
        """Initialize the results storage."""
        pass
    
    def save_json(self, metrics: Dict[str, Any], filepath: str) -> None:
        """Save metrics as JSON file.
        
        Args:
            metrics: Metrics dictionary
            filepath: Path to save JSON file
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(metrics, f, indent=2, default=str)
    
    def save_csv(self, metrics: Dict[str, Any], filepath: str) -> None:
        """Save metrics as CSV file for easy comparison.
        
        Args:
            metrics: Metrics dictionary
            filepath: Path to save CSV file
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        # Flatten metrics for CSV format
        flattened = self._flatten_metrics(metrics)
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Metric', 'Value'])
            for key, value in flattened.items():
                writer.writerow([key, value])
    
    def save_markdown(self, metrics: Dict[str, Any], filepath: str) -> None:
        """Save metrics as Markdown report.
        
        Args:
            metrics: Metrics dictionary
            filepath: Path to save Markdown file
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        report = self._generate_markdown_report(metrics)
        
        with open(filepath, 'w') as f:
            f.write(report)
    
    def save_all(self, metrics: Dict[str, Any], output_dir: str, run_name: str) -> Dict[str, str]:
        """Save metrics in all formats.
        
        Args:
            metrics: Metrics dictionary
            output_dir: Output directory
            run_name: Name for this run
            
        Returns:
            Dictionary mapping format names to file paths
        """
        os.makedirs(output_dir, exist_ok=True)
        
        saved_files = {}
        
        # Save JSON
        json_path = os.path.join(output_dir, f"{run_name}_metrics.json")
        self.save_json(metrics, json_path)
        saved_files['json'] = json_path
        
        # Save CSV
        csv_path = os.path.join(output_dir, f"{run_name}_metrics.csv")
        self.save_csv(metrics, csv_path)
        saved_files['csv'] = csv_path
        
        # Save Markdown
        md_path = os.path.join(output_dir, f"{run_name}_report.md")
        self.save_markdown(metrics, md_path)
        saved_files['markdown'] = md_path
        
        return saved_files
    
    def _flatten_metrics(self, metrics: Dict[str, Any], prefix: str = '') -> Dict[str, Any]:
        """Flatten nested metrics dictionary for CSV format.
        
        Args:
            metrics: Nested metrics dictionary
            prefix: Prefix for flattened keys
            
        Returns:
            Flattened dictionary
        """
        flattened = {}
        
        for key, value in metrics.items():
            new_key = f"{prefix}.{key}" if prefix else key
            
            if isinstance(value, dict):
                flattened.update(self._flatten_metrics(value, new_key))
            elif isinstance(value, list):
                flattened[new_key] = str(value)
            else:
                flattened[new_key] = value
        
        return flattened
    
    def _generate_markdown_report(self, metrics: Dict[str, Any]) -> str:
        """Generate a comprehensive Markdown report.
        
        Args:
            metrics: Metrics dictionary
            
        Returns:
            Markdown report string
        """
        report = []
        
        # Header
        report.append("# Model Evaluation Report")
        report.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # Model Information
        if 'model_info' in metrics:
            model_info = metrics['model_info']
            report.append("## Model Information")
            report.append("")
            report.append(f"- **Vectorizer:** {model_info.get('vectorizer', 'N/A')}")
            report.append(f"- **Classifier:** {model_info.get('classifier', 'N/A')}")
            report.append(f"- **Timestamp:** {model_info.get('timestamp', 'N/A')}")
            report.append("")
            
            # Vectorizer parameters
            if 'vectorizer_params' in model_info:
                report.append("### Vectorizer Parameters")
                report.append("")
                for param, value in model_info['vectorizer_params'].items():
                    report.append(f"- **{param}:** {value}")
                report.append("")
            
            # Classifier parameters
            if 'classifier_params' in model_info:
                report.append("### Classifier Parameters")
                report.append("")
                for param, value in model_info['classifier_params'].items():
                    report.append(f"- **{param}:** {value}")
                report.append("")
        
        # Dataset Information
        if 'dataset_info' in metrics:
            dataset_info = metrics['dataset_info']
            report.append("## Dataset Information")
            report.append("")
            report.append(f"- **Training Size:** {dataset_info.get('train_size', 'N/A')}")
            report.append(f"- **Test Size:** {dataset_info.get('test_size', 'N/A')}")
            report.append(f"- **Classes:** {dataset_info.get('classes', 'N/A')}")
            report.append("")
            
            # Class distribution
            if 'class_distribution' in dataset_info:
                report.append("### Test Set Class Distribution")
                report.append("")
                for class_label, count in dataset_info['class_distribution'].items():
                    report.append(f"- **Class {class_label}:** {count} samples")
                report.append("")
        
        # Classification Metrics
        if 'classification_metrics' in metrics:
            cm = metrics['classification_metrics']
            report.append("## Classification Metrics")
            report.append("")
            
            # Overall metrics
            report.append("### Overall Performance")
            report.append("")
            report.append(f"- **Accuracy:** {cm.get('accuracy', 0):.3f}")
            report.append("")
            
            # Precision, Recall, F1
            for metric_name in ['precision', 'recall', 'f1_score']:
                if metric_name in cm:
                    metric_data = cm[metric_name]
                    report.append(f"### {metric_name.title()}")
                    report.append("")
                    report.append(f"- **Macro:** {metric_data.get('macro', 0):.3f}")
                    report.append(f"- **Micro:** {metric_data.get('micro', 0):.3f}")
                    report.append(f"- **Weighted:** {metric_data.get('weighted', 0):.3f}")
                    report.append("")
            
            # Per-class metrics
            if 'per_class' in cm:
                report.append("### Per-Class Metrics")
                report.append("")
                
                # Create table
                table_data = []
                headers = ["Class", "Precision", "Recall", "F1-Score"]
                
                for class_label, class_metrics in cm['per_class'].items():
                    table_data.append([
                        class_label,
                        f"{class_metrics.get('precision', 0):.3f}",
                        f"{class_metrics.get('recall', 0):.3f}",
                        f"{class_metrics.get('f1', 0):.3f}"
                    ])
                
                table = tabulate(table_data, headers=headers, tablefmt="pipe")
                report.append(table)
                report.append("")
            
            # ROC AUC
            if 'roc_auc' in cm and cm['roc_auc'] is not None:
                report.append(f"- **ROC AUC:** {cm['roc_auc']:.3f}")
                report.append("")
        
        # Performance Metrics
        if 'performance_metrics' in metrics:
            pm = metrics['performance_metrics']
            report.append("## Performance Metrics")
            report.append("")
            
            # Latency
            if 'latency' in pm:
                latency = pm['latency']
                report.append("### Latency Statistics")
                report.append("")
                report.append(f"- **Mean:** {latency.get('mean_ms', 0):.2f} ms")
                report.append(f"- **Std:** {latency.get('std_ms', 0):.2f} ms")
                report.append(f"- **Min:** {latency.get('min_ms', 0):.2f} ms")
                report.append(f"- **Max:** {latency.get('max_ms', 0):.2f} ms")
                report.append(f"- **P50:** {latency.get('p50_ms', 0):.2f} ms")
                report.append(f"- **P95:** {latency.get('p95_ms', 0):.2f} ms")
                report.append(f"- **P99:** {latency.get('p99_ms', 0):.2f} ms")
                report.append("")
            
            # Throughput
            if 'throughput' in pm:
                throughput = pm['throughput']
                report.append("### Throughput")
                report.append("")
                report.append(f"- **Samples per second:** {throughput.get('samples_per_second', 0):.1f}")
                report.append(f"- **Total time:** {throughput.get('total_time_seconds', 0):.2f} seconds")
                report.append("")
            
            # Memory
            if 'memory' in pm:
                memory = pm['memory']
                report.append("### Memory Usage")
                report.append("")
                report.append(f"- **Initial:** {memory.get('initial_mb', 0):.1f} MB")
                report.append(f"- **Peak:** {memory.get('peak_mb', 0):.1f} MB")
                report.append(f"- **Average:** {memory.get('avg_mb', 0):.1f} MB")
                report.append("")
        
        # Confusion Matrix
        if 'confusion_matrix' in metrics:
            cm = metrics['confusion_matrix']
            report.append("## Confusion Matrix")
            report.append("")
            
            # Create confusion matrix table
            if isinstance(cm, list) and len(cm) > 0:
                n_classes = len(cm)
                headers = [f"Predicted {i}" for i in range(n_classes)]
                headers.insert(0, "Actual")
                
                table_data = []
                for i, row in enumerate(cm):
                    table_row = [f"Class {i}"] + [str(val) for val in row]
                    table_data.append(table_row)
                
                table = tabulate(table_data, headers=headers, tablefmt="pipe")
                report.append(table)
                report.append("")
        
        return "\n".join(report)
