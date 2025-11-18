#!/usr/bin/env python3
"""
Plot metrics from all completed trained models
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def load_metrics(model_path):
    """Load training metrics from a model directory"""
    metrics_file = Path(model_path) / "training_metrics.json"
    if metrics_file.exists():
        with open(metrics_file) as f:
            content = f.read()
            # Replace NaN with a small value for plotting (0.0001)
            content = content.replace('NaN', '0.0001')
            return json.loads(content)
    return None

def plot_model_comparison():
    """Compare all completed models with validation metrics"""

    # Define models to compare - including ALL 50 epoch models
    models = {
        # Graded Delta NLI models
        'RoBERTa Overlap': 'models/roberta_overlap/graded_delta_nli',
        'RoBERTa Overlap 50ep': 'models/roberta_overlap_50epochs/graded_delta_nli',
        'RoBERTa Heuristic': 'models/roberta_heuristic/graded_delta_nli',
        'RoBERTa Graded Delta': 'models/roberta_graded_delta/graded_delta_nli',

        # Graded MultiNLI models (50 epochs)
        'RoBERTa MultiNLI 50ep': 'models/roberta_graded_multinli_50epochs/graded_multinli',

        # Graded SNLI models (50 epochs)
        'RoBERTa SNLI 50ep': 'models/roberta_graded_snli_50epochs/graded_snli',

        # Large language models
        'Falcon 7B': 'models/falcon7b_graded_delta_nli/graded_delta_nli',
        'MPT 7B': 'models/mpt7b_graded_delta_nli/graded_delta_nli',
        'Phi-2': 'models/phi2_graded_delta_nli/graded_delta_nli',

        # Ranking loss models (from train_all_loss_functions.sh)
        'ListNet': 'models/ranking_listnet',
        'RankNet': 'models/ranking_ranknet',
        'ApproxNDCG': 'models/ranking_approxndcg',
        'MSE Baseline': 'models/ranking_reward',
        'MSE 50ep': 'models/ranking_reward_50epochs',
    }

    # Load all metrics
    all_metrics = {}
    for name, path in models.items():
        metrics = load_metrics(path)
        if metrics and len(metrics) > 0:
            # Check if metrics have validation scores
            if 'ndcg@3' in metrics[0] or 'ndcg@3' in metrics[-1]:
                all_metrics[name] = metrics

    if not all_metrics:
        print("No models with validation metrics found!")
        return

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Training Metrics Comparison - All Completed Models', fontsize=16, fontweight='bold')

    # Plot 1: NDCG@3
    ax = axes[0, 0]
    for name, metrics in all_metrics.items():
        epochs = [m['epoch'] for m in metrics if 'ndcg@3' in m]
        ndcg3 = [m['ndcg@3'] for m in metrics if 'ndcg@3' in m]
        if epochs and ndcg3:
            ax.plot(epochs, ndcg3, marker='o', label=name, linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('NDCG@3', fontsize=12)
    ax.set_title('NDCG@3 over Training', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)

    # Plot 2: NDCG@5
    ax = axes[0, 1]
    for name, metrics in all_metrics.items():
        epochs = [m['epoch'] for m in metrics if 'ndcg@5' in m]
        ndcg5 = [m['ndcg@5'] for m in metrics if 'ndcg@5' in m]
        if epochs and ndcg5:
            ax.plot(epochs, ndcg5, marker='o', label=name, linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('NDCG@5', fontsize=12)
    ax.set_title('NDCG@5 over Training', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)

    # Plot 3: Spearman Correlation
    ax = axes[1, 0]
    for name, metrics in all_metrics.items():
        epochs = [m['epoch'] for m in metrics if 'spearman' in m]
        spearman = [m['spearman'] for m in metrics if 'spearman' in m]
        if epochs and spearman:
            ax.plot(epochs, spearman, marker='o', label=name, linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Spearman Correlation', fontsize=12)
    ax.set_title('Spearman Correlation over Training', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)

    # Plot 4: Training Loss
    ax = axes[1, 1]
    for name, metrics in all_metrics.items():
        epochs = [m['epoch'] for m in metrics if 'train_loss' in m]
        loss = [m['train_loss'] for m in metrics if 'train_loss' in m]
        if epochs and loss:
            ax.plot(epochs, loss, marker='o', label=name, linewidth=2)
    ax.set_xlabel('Epoch', fontsize=12)
    ax.set_ylabel('Training Loss', fontsize=12)
    ax.set_title('Training Loss over Epochs', fontsize=14, fontweight='bold')
    ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')  # Log scale for better visualization

    plt.tight_layout()

    # Save figure
    output_file = 'plots/all_models_comparison.png'
    Path('plots').mkdir(exist_ok=True)
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\n✓ Saved plot to: {output_file}")

    # Print final metrics table
    print("\n" + "="*80)
    print("FINAL METRICS SUMMARY")
    print("="*80)
    print(f"{'Model':<25} {'NDCG@3':>10} {'NDCG@5':>10} {'Spearman':>10} {'Epochs':>8}")
    print("-"*80)

    for name, metrics in all_metrics.items():
        last = metrics[-1]
        ndcg3 = last.get('ndcg@3', 'N/A')
        ndcg5 = last.get('ndcg@5', 'N/A')
        spearman = last.get('spearman', 'N/A')
        epochs = len(metrics)

        if ndcg3 != 'N/A':
            print(f"{name:<25} {ndcg3:>10.4f} {ndcg5:>10.4f} {spearman:>10.4f} {epochs:>8}")
        else:
            print(f"{name:<25} {ndcg3:>10} {ndcg5:>10} {spearman:>10} {epochs:>8}")

    print("="*80)

    return fig

if __name__ == '__main__':
    print("Loading metrics from completed models...")
    plot_model_comparison()
    print("\nDone!")