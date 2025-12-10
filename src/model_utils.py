"""
Model Utilities Module
Helper functions for model evaluation and metrics
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
import matplotlib.pyplot as plt
import seaborn as sns


def evaluate_model(y_true, y_pred, y_pred_proba=None, model_name="Model"):
    """
    Evaluate model performance with comprehensive metrics
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        y_pred_proba: Predicted probabilities (for ROC-AUC)
        model_name: Name of the model for display
        
    Returns:
        Dictionary with all metrics
    """
    metrics = {
        'Model': model_name,
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'Recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'F1-Score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }
    
    # Add ROC-AUC if probabilities are provided
    if y_pred_proba is not None:
        try:
            # Handle binary and multiclass cases
            if len(np.unique(y_true)) == 2:
                metrics['ROC-AUC'] = roc_auc_score(y_true, y_pred_proba[:, 1] if y_pred_proba.ndim > 1 else y_pred_proba)
            else:
                metrics['ROC-AUC'] = roc_auc_score(y_true, y_pred_proba, multi_class='ovr', average='weighted')
        except Exception as e:
            print(f"Warning: Could not calculate ROC-AUC: {e}")
            metrics['ROC-AUC'] = None
    
    return metrics


def print_metrics(metrics):
    """Print metrics in a formatted way"""
    print(f"\n{'='*50}")
    model_name = metrics.get('Model', 'Unknown Model')
    print(f"Model: {model_name}")
    print(f"{'='*50}")
    for key, value in metrics.items():
        if key != 'Model' and value is not None:
            if isinstance(value, float):
                print(f"{key:15s}: {value:.4f}")
            else:
                print(f"{key:15s}: {value}")
    print(f"{'='*50}\n")


def plot_confusion_matrix(y_true, y_pred, model_name="Model", save_path=None):
    """
    Plot confusion matrix
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        model_name: Name of the model
        save_path: Path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Rejected', 'Approved'],
                yticklabels=['Rejected', 'Approved'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Confusion matrix saved to {save_path}")
    
    plt.show()


def compare_models(metrics_list):
    """
    Compare multiple models and create a comparison DataFrame
    
    Args:
        metrics_list: List of metric dictionaries
        
    Returns:
        DataFrame with model comparisons
    """
    df = pd.DataFrame(metrics_list)
    df = df.set_index('Model')
    return df


def plot_model_comparison(metrics_list, save_path=None):
    """
    Create a bar plot comparing models
    
    Args:
        metrics_list: List of metric dictionaries
        save_path: Path to save the plot
    """
    df = compare_models(metrics_list)
    
    # Select numeric columns for plotting
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    for idx, metric in enumerate(numeric_cols[:4]):
        df[metric].plot(kind='bar', ax=axes[idx], color='steelblue')
        axes[idx].set_title(f'{metric} Comparison')
        axes[idx].set_ylabel(metric)
        axes[idx].set_xlabel('Model')
        axes[idx].tick_params(axis='x', rotation=45)
        axes[idx].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Model comparison plot saved to {save_path}")
    
    plt.show()


def get_classification_report(y_true, y_pred, target_names=None):
    """
    Get detailed classification report
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        target_names: Names of target classes
        
    Returns:
        Classification report as string
    """
    if target_names is None:
        target_names = ['Rejected', 'Approved']
    
    report = classification_report(y_true, y_pred, target_names=target_names)
    return report

