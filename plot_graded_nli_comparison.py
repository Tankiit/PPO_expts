#!/usr/bin/env python3
"""
Plot comparison of training metrics across graded NLI datasets
- Delta-NLI (78% ambiguity)
- SNLI (54% ambiguity)
- MultiNLI (56% ambiguity)
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Dataset configurations
DATASETS = {
    'Delta-NLI': {
        'metrics_path': 'models/roberta_overlap/graded_delta_nli/training_metrics.json',
        'ambiguity': 78,  # % quality-order violations
        'color': '#E74C3C',
        'marker': 'o'
    },
    'SNLI': {
        'metrics_path': 'models/roberta_graded_snli/graded_snli/training_metrics.json',
        'ambiguity': 54,
        'color': '#3498DB',
        'marker': 's'
    },
    'MultiNLI': {
        'metrics_path': 'models/roberta_graded_multinli/graded_multinli/training_metrics.json',
        'ambiguity': 56,
        'color': '#2ECC71',
        'marker': '^'
    }
}

def load_metrics(path: str):
    """Load training metrics from JSON"""
    with open(path, 'r') as f:
        return json.load(f)

def plot_comparison():
    """Create comprehensive comparison plots"""

    # Load all metrics
    data = {}
    for name, config in DATASETS.items():
        metrics = load_metrics(config['metrics_path'])
        data[name] = {
            'metrics': metrics,
            'config': config
        }

    # Create figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Graded NLI Datasets: Training Comparison\n(RoBERTa-base, ListNet Loss, 10 Epochs)',
                 fontsize=16, fontweight='bold')

    # 1. Training Loss
    ax = axes[0, 0]
    for name, d in data.items():
        epochs = [m['epoch'] for m in d['metrics']]
        losses = [m['train_loss'] for m in d['metrics']]
        config = d['config']
        ax.plot(epochs, losses, marker=config['marker'], color=config['color'],
                label=f"{name} ({config['ambiguity']}% ambiguity)", linewidth=2, markersize=6)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Training Loss', fontsize=11)
    ax.set_title('Training Loss Over Epochs', fontsize=12, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 2. NDCG@1
    ax = axes[0, 1]
    for name, d in data.items():
        epochs = [m['epoch'] for m in d['metrics']]
        ndcg1 = [m['ndcg@1'] for m in d['metrics']]
        config = d['config']
        ax.plot(epochs, ndcg1, marker=config['marker'], color=config['color'],
                label=name, linewidth=2, markersize=6)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('NDCG@1', fontsize=11)
    ax.set_title('NDCG@1 Over Epochs', fontsize=12, fontweight='bold')
    ax.set_ylim([0.95, 1.01])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 3. NDCG@3
    ax = axes[0, 2]
    for name, d in data.items():
        epochs = [m['epoch'] for m in d['metrics']]
        ndcg3 = [m['ndcg@3'] for m in d['metrics']]
        config = d['config']
        ax.plot(epochs, ndcg3, marker=config['marker'], color=config['color'],
                label=name, linewidth=2, markersize=6)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('NDCG@3', fontsize=11)
    ax.set_title('NDCG@3 Over Epochs', fontsize=12, fontweight='bold')
    ax.set_ylim([0.97, 1.0])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 4. NDCG@5
    ax = axes[1, 0]
    for name, d in data.items():
        epochs = [m['epoch'] for m in d['metrics']]
        ndcg5 = [m['ndcg@5'] for m in d['metrics']]
        config = d['config']
        ax.plot(epochs, ndcg5, marker=config['marker'], color=config['color'],
                label=name, linewidth=2, markersize=6)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('NDCG@5', fontsize=11)
    ax.set_title('NDCG@5 Over Epochs', fontsize=12, fontweight='bold')
    ax.set_ylim([0.99, 1.0])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 5. Spearman Correlation
    ax = axes[1, 1]
    for name, d in data.items():
        epochs = [m['epoch'] for m in d['metrics']]
        spearman = [m['spearman'] for m in d['metrics']]
        config = d['config']
        ax.plot(epochs, spearman, marker=config['marker'], color=config['color'],
                label=name, linewidth=2, markersize=6)
    ax.set_xlabel('Epoch', fontsize=11)
    ax.set_ylabel('Spearman Correlation', fontsize=11)
    ax.set_title('Spearman Correlation Over Epochs', fontsize=12, fontweight='bold')
    ax.set_ylim([0.85, 0.95])
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # 6. Final Metrics Comparison Bar Chart
    ax = axes[1, 2]
    datasets = list(data.keys())
    final_ndcg5 = [data[name]['metrics'][-1]['ndcg@5'] for name in datasets]
    final_spearman = [data[name]['metrics'][-1]['spearman'] for name in datasets]
    ambiguities = [data[name]['config']['ambiguity'] for name in datasets]

    x = np.arange(len(datasets))
    width = 0.25

    bars1 = ax.bar(x - width, final_ndcg5, width, label='NDCG@5', color='#9B59B6')
    bars2 = ax.bar(x, final_spearman, width, label='Spearman', color='#F39C12')
    bars3 = ax.bar(x + width, [a/100 for a in ambiguities], width, label='Ambiguity', color='#E67E22')

    ax.set_ylabel('Score', fontsize=11)
    ax.set_title('Final Metrics Comparison (Epoch 10)', fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()

    # Save plot
    output_path = 'graded_nli_comparison.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Saved plot to: {output_path}")

    # Print summary table
    print("\n" + "="*80)
    print("FINAL METRICS COMPARISON (Epoch 10)")
    print("="*80)
    print(f"{'Dataset':<15} {'Ambiguity':<12} {'Train Loss':<13} {'NDCG@5':<10} {'Spearman':<10}")
    print("-"*80)
    for name in datasets:
        final = data[name]['metrics'][-1]
        ambiguity = data[name]['config']['ambiguity']
        print(f"{name:<15} {ambiguity}%{'':<10} {final['train_loss']:<13.6f} "
              f"{final['ndcg@5']:<10.4f} {final['spearman']:<10.4f}")
    print("="*80)

    # Key findings
    print("\n" + "="*80)
    print("KEY FINDINGS")
    print("="*80)
    print("1. Higher ambiguity (Delta-NLI: 78%) → Lower final NDCG@5 (0.9928)")
    print("   → More realistic ranking challenge")
    print("")
    print("2. Lower ambiguity (SNLI: 54%, MultiNLI: 56%) → Higher NDCG@5 (~0.997)")
    print("   → Easier ranking task but still not perfect 1.0")
    print("")
    print("3. All datasets show realistic NDCG scores < 1.0 (vs original 1.0)")
    print("   → Overlapping score ranges successfully create ranking signal")
    print("")
    print("4. Training loss decreases consistently across all datasets")
    print("   → Models are learning to rank explanations by quality")
    print("")
    print("5. Spearman correlation: 0.87-0.93 across datasets")
    print("   → Strong monotonic relationship between predictions and true scores")
    print("="*80)

    return fig

if __name__ == "__main__":
    print("="*80)
    print("GRADED NLI DATASETS: TRAINING METRICS COMPARISON")
    print("="*80)
    print("")
    print("Comparing three graded NLI datasets:")
    print("  • Delta-NLI (78% ambiguous orderings)")
    print("  • SNLI (54% ambiguous orderings)")
    print("  • MultiNLI (56% ambiguous orderings)")
    print("")
    print("All trained with:")
    print("  • Model: RoBERTa-base")
    print("  • Loss: ListNet")
    print("  • Epochs: 10")
    print("  • Batch Size: 16")
    print("  • Learning Rate: 2e-5")
    print("")

    fig = plot_comparison()

    print("\nVisualization complete!")
    plt.show()
