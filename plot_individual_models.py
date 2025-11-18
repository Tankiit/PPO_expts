#!/usr/bin/env python3
"""
Create individual plots for each trained model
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

def plot_individual_model(name, metrics, output_dir='plots/individual'):
    """Create a detailed plot for a single model"""

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Check what metrics are available
    has_validation = 'ndcg@3' in metrics[0] if metrics else False

    if not has_validation:
        # Only training loss available
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        epochs = [m['epoch'] for m in metrics]
        loss = [m['train_loss'] for m in metrics]

        ax.plot(epochs, loss, marker='o', linewidth=2, markersize=6, color='blue')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Training Loss', fontsize=12)
        ax.set_title(f'{name} - Training Loss', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)

        # Add final value annotation
        ax.annotate(f'Final: {loss[-1]:.6f}',
                   xy=(epochs[-1], loss[-1]),
                   xytext=(10, 10),
                   textcoords='offset points',
                   bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                   fontsize=10)
    else:
        # Full metrics available
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'{name} - Training Metrics', fontsize=16, fontweight='bold')

        epochs = [m['epoch'] for m in metrics]

        # Plot 1: NDCG@3
        ax = axes[0, 0]
        ndcg3 = [m.get('ndcg@3', np.nan) for m in metrics]
        ndcg3_std = [m.get('ndcg@3_std', 0) for m in metrics]
        ax.plot(epochs, ndcg3, marker='o', linewidth=2, markersize=6, color='green', label='NDCG@3')
        if any(ndcg3_std):
            ax.fill_between(epochs,
                           np.array(ndcg3) - np.array(ndcg3_std),
                           np.array(ndcg3) + np.array(ndcg3_std),
                           alpha=0.2, color='green')
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel('NDCG@3', fontsize=11)
        ax.set_title('NDCG@3 Score', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([max(0, min(ndcg3) - 0.05), 1.05])

        # Annotate final value
        ax.annotate(f'Final: {ndcg3[-1]:.4f}',
                   xy=(epochs[-1], ndcg3[-1]),
                   xytext=(10, -20),
                   textcoords='offset points',
                   bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                   fontsize=9)

        # Plot 2: NDCG@5
        ax = axes[0, 1]
        ndcg5 = [m.get('ndcg@5', np.nan) for m in metrics]
        ndcg5_std = [m.get('ndcg@5_std', 0) for m in metrics]
        ax.plot(epochs, ndcg5, marker='o', linewidth=2, markersize=6, color='blue', label='NDCG@5')
        if any(ndcg5_std):
            ax.fill_between(epochs,
                           np.array(ndcg5) - np.array(ndcg5_std),
                           np.array(ndcg5) + np.array(ndcg5_std),
                           alpha=0.2, color='blue')
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel('NDCG@5', fontsize=11)
        ax.set_title('NDCG@5 Score', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([max(0, min(ndcg5) - 0.05), 1.05])

        # Annotate final value
        ax.annotate(f'Final: {ndcg5[-1]:.4f}',
                   xy=(epochs[-1], ndcg5[-1]),
                   xytext=(10, -20),
                   textcoords='offset points',
                   bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                   fontsize=9)

        # Plot 3: Spearman Correlation
        ax = axes[1, 0]
        spearman = [m.get('spearman', np.nan) for m in metrics]
        spearman_std = [m.get('spearman_std', 0) for m in metrics]
        ax.plot(epochs, spearman, marker='o', linewidth=2, markersize=6, color='red', label='Spearman')
        if any(spearman_std):
            ax.fill_between(epochs,
                           np.array(spearman) - np.array(spearman_std),
                           np.array(spearman) + np.array(spearman_std),
                           alpha=0.2, color='red')
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel('Spearman Correlation', fontsize=11)
        ax.set_title('Spearman Correlation', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([max(0, min(spearman) - 0.1), 1.05])

        # Annotate final value
        ax.annotate(f'Final: {spearman[-1]:.4f}',
                   xy=(epochs[-1], spearman[-1]),
                   xytext=(10, -20),
                   textcoords='offset points',
                   bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                   fontsize=9)

        # Plot 4: Training Loss
        ax = axes[1, 1]
        loss = [m.get('train_loss', np.nan) for m in metrics]
        ax.plot(epochs, loss, marker='o', linewidth=2, markersize=6, color='purple', label='Train Loss')
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel('Training Loss', fontsize=11)
        ax.set_title('Training Loss', fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')

        # Annotate final value
        ax.annotate(f'Final: {loss[-1]:.6f}',
                   xy=(epochs[-1], loss[-1]),
                   xytext=(10, 10),
                   textcoords='offset points',
                   bbox=dict(boxstyle='round,pad=0.5', fc='yellow', alpha=0.7),
                   fontsize=9)

    plt.tight_layout()

    # Save figure
    filename = name.replace(' ', '_').replace('/', '_').lower()
    output_file = f'{output_dir}/{filename}.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    return output_file

def main():
    """Generate individual plots for all models"""

    # Define all models
    models = {
        # Graded Delta NLI models
        'RoBERTa Overlap 10ep': 'models/roberta_overlap/graded_delta_nli',
        'RoBERTa Overlap 50ep': 'models/roberta_overlap_50epochs/graded_delta_nli',
        'RoBERTa Heuristic': 'models/roberta_heuristic/graded_delta_nli',
        'RoBERTa Graded Delta': 'models/roberta_graded_delta/graded_delta_nli',

        # Graded MultiNLI models
        'RoBERTa MultiNLI 10ep': 'models/roberta_graded_multinli/graded_multinli',
        'RoBERTa MultiNLI 50ep': 'models/roberta_graded_multinli_50epochs/graded_multinli',

        # Graded SNLI models
        'RoBERTa SNLI 10ep': 'models/roberta_graded_snli/graded_snli',
        'RoBERTa SNLI 50ep': 'models/roberta_graded_snli_50epochs/graded_snli',

        # Natural Questions
        'RoBERTa Natural Questions': 'models/roberta_nq/natural_questions',

        # Delta NLI and WinoWhy
        'RoBERTa Delta NLI': 'models/roberta_ranking/delta_nli',
        'RoBERTa WinoWhy': 'models/roberta_ranking/winowhy',

        # Large language models
        'Falcon 7B': 'models/falcon7b_graded_delta_nli/graded_delta_nli',
        'MPT 7B': 'models/mpt7b_graded_delta_nli/graded_delta_nli',
        'Phi-2': 'models/phi2_graded_delta_nli/graded_delta_nli',

        # Ranking loss models
        'ListNet (Ranking Loss)': 'models/ranking_listnet',
    }

    print("=" * 80)
    print("Generating Individual Model Plots")
    print("=" * 80)
    print()

    successful = []
    failed = []

    for name, path in models.items():
        metrics = load_metrics(path)

        if metrics and len(metrics) > 0:
            try:
                output_file = plot_individual_model(name, metrics)
                successful.append((name, output_file, len(metrics)))
                print(f"✓ {name:<35} → {output_file}")
            except Exception as e:
                failed.append((name, str(e)))
                print(f"✗ {name:<35} → ERROR: {e}")
        else:
            failed.append((name, "No metrics found"))
            print(f"⊘ {name:<35} → No metrics")

    print()
    print("=" * 80)
    print(f"Summary: {len(successful)} plots created, {len(failed)} failed/skipped")
    print("=" * 80)

    if successful:
        print("\nSuccessfully plotted models:")
        for name, path, epochs in successful:
            print(f"  ✓ {name} ({epochs} epochs)")

    if failed:
        print("\nFailed/Skipped:")
        for name, reason in failed:
            print(f"  ✗ {name}: {reason}")

if __name__ == '__main__':
    main()
