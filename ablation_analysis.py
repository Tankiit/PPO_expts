#!/usr/bin/env python3
"""
Identify and plot ablation studies from trained models
"""
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import defaultdict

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

# ============================================================================
# ABLATION STUDY 1: Training Epochs (10 vs 50)
# ============================================================================
def ablation_training_epochs():
    """Compare effect of training for 10 vs 50 epochs"""

    comparisons = [
        ('RoBERTa Overlap',
         'models/roberta_overlap/graded_delta_nli',
         'models/roberta_overlap_50epochs/graded_delta_nli'),
        ('RoBERTa MultiNLI',
         'models/roberta_graded_multinli/graded_multinli',
         'models/roberta_graded_multinli_50epochs/graded_multinli'),
        ('RoBERTa SNLI',
         'models/roberta_graded_snli/graded_snli',
         'models/roberta_graded_snli_50epochs/graded_snli'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Ablation Study: Training Duration (10 vs 50 epochs)',
                 fontsize=16, fontweight='bold')

    metrics_summary = []

    for name, path_10, path_50 in comparisons:
        metrics_10 = load_metrics(path_10)
        metrics_50 = load_metrics(path_50)

        if metrics_10 and metrics_50:
            # Extract metrics
            epochs_10 = [m['epoch'] for m in metrics_10]
            epochs_50 = [m['epoch'] for m in metrics_50]

            # NDCG@3
            ax = axes[0, 0]
            ndcg3_10 = [m.get('ndcg@3', np.nan) for m in metrics_10]
            ndcg3_50 = [m.get('ndcg@3', np.nan) for m in metrics_50]
            ax.plot(epochs_10, ndcg3_10, marker='o', label=f'{name} 10ep', linewidth=2)
            ax.plot(epochs_50, ndcg3_50, marker='s', label=f'{name} 50ep', linewidth=2, linestyle='--')

            # NDCG@5
            ax = axes[0, 1]
            ndcg5_10 = [m.get('ndcg@5', np.nan) for m in metrics_10]
            ndcg5_50 = [m.get('ndcg@5', np.nan) for m in metrics_50]
            ax.plot(epochs_10, ndcg5_10, marker='o', label=f'{name} 10ep', linewidth=2)
            ax.plot(epochs_50, ndcg5_50, marker='s', label=f'{name} 50ep', linewidth=2, linestyle='--')

            # Spearman
            ax = axes[1, 0]
            spear_10 = [m.get('spearman', np.nan) for m in metrics_10]
            spear_50 = [m.get('spearman', np.nan) for m in metrics_50]
            ax.plot(epochs_10, spear_10, marker='o', label=f'{name} 10ep', linewidth=2)
            ax.plot(epochs_50, spear_50, marker='s', label=f'{name} 50ep', linewidth=2, linestyle='--')

            # Training Loss
            ax = axes[1, 1]
            loss_10 = [m.get('train_loss', np.nan) for m in metrics_10]
            loss_50 = [m.get('train_loss', np.nan) for m in metrics_50]
            ax.plot(epochs_10, loss_10, marker='o', label=f'{name} 10ep', linewidth=2)
            ax.plot(epochs_50, loss_50, marker='s', label=f'{name} 50ep', linewidth=2, linestyle='--')

            # Store summary
            metrics_summary.append({
                'model': name,
                'ndcg3_10': ndcg3_10[-1] if ndcg3_10 else None,
                'ndcg3_50': ndcg3_50[-1] if ndcg3_50 else None,
                'ndcg5_10': ndcg5_10[-1] if ndcg5_10 else None,
                'ndcg5_50': ndcg5_50[-1] if ndcg5_50 else None,
                'spear_10': spear_10[-1] if spear_10 else None,
                'spear_50': spear_50[-1] if spear_50 else None,
            })

    # Format axes
    axes[0, 0].set_xlabel('Epoch', fontsize=11)
    axes[0, 0].set_ylabel('NDCG@3', fontsize=11)
    axes[0, 0].set_title('NDCG@3 Progression', fontsize=12, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_xlabel('Epoch', fontsize=11)
    axes[0, 1].set_ylabel('NDCG@5', fontsize=11)
    axes[0, 1].set_title('NDCG@5 Progression', fontsize=12, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].set_xlabel('Epoch', fontsize=11)
    axes[1, 0].set_ylabel('Spearman Correlation', fontsize=11)
    axes[1, 0].set_title('Spearman Correlation', fontsize=12, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].set_xlabel('Epoch', fontsize=11)
    axes[1, 1].set_ylabel('Training Loss', fontsize=11)
    axes[1, 1].set_title('Training Loss', fontsize=12, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_yscale('log')

    plt.tight_layout()

    output_file = 'plots/ablation_training_epochs.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    return output_file, metrics_summary

# ============================================================================
# ABLATION STUDY 2: Dataset Ablation (Different NLI Datasets)
# ============================================================================
def ablation_dataset():
    """Compare effect of training on different datasets"""

    # Compare models trained on different datasets
    datasets = [
        ('Graded Delta NLI', 'models/roberta_overlap/graded_delta_nli'),
        ('MultiNLI', 'models/roberta_graded_multinli_50epochs/graded_multinli'),
        ('SNLI', 'models/roberta_graded_snli_50epochs/graded_snli'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Ablation Study: Training Dataset Comparison',
                 fontsize=16, fontweight='bold')

    metrics_summary = []

    for name, path in datasets:
        metrics = load_metrics(path)

        if metrics:
            epochs = [m['epoch'] for m in metrics]

            # NDCG@3
            ax = axes[0, 0]
            ndcg3 = [m.get('ndcg@3', np.nan) for m in metrics]
            ax.plot(epochs, ndcg3, marker='o', label=name, linewidth=2, markersize=4)

            # NDCG@5
            ax = axes[0, 1]
            ndcg5 = [m.get('ndcg@5', np.nan) for m in metrics]
            ax.plot(epochs, ndcg5, marker='o', label=name, linewidth=2, markersize=4)

            # Spearman
            ax = axes[1, 0]
            spear = [m.get('spearman', np.nan) for m in metrics]
            ax.plot(epochs, spear, marker='o', label=name, linewidth=2, markersize=4)

            # Training Loss
            ax = axes[1, 1]
            loss = [m.get('train_loss', np.nan) for m in metrics]
            ax.plot(epochs, loss, marker='o', label=name, linewidth=2, markersize=4)

            metrics_summary.append({
                'dataset': name,
                'epochs': len(epochs),
                'final_ndcg3': ndcg3[-1] if ndcg3 else None,
                'final_ndcg5': ndcg5[-1] if ndcg5 else None,
                'final_spearman': spear[-1] if spear else None,
            })

    # Format axes
    axes[0, 0].set_xlabel('Epoch', fontsize=11)
    axes[0, 0].set_ylabel('NDCG@3', fontsize=11)
    axes[0, 0].set_title('NDCG@3 by Dataset', fontsize=12, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_xlabel('Epoch', fontsize=11)
    axes[0, 1].set_ylabel('NDCG@5', fontsize=11)
    axes[0, 1].set_title('NDCG@5 by Dataset', fontsize=12, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].set_xlabel('Epoch', fontsize=11)
    axes[1, 0].set_ylabel('Spearman Correlation', fontsize=11)
    axes[1, 0].set_title('Spearman by Dataset', fontsize=12, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    axes[1, 1].set_xlabel('Epoch', fontsize=11)
    axes[1, 1].set_ylabel('Training Loss', fontsize=11)
    axes[1, 1].set_title('Training Loss by Dataset', fontsize=12, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_yscale('log')

    plt.tight_layout()

    output_file = 'plots/ablation_dataset.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    return output_file, metrics_summary

# ============================================================================
# ABLATION STUDY 3: Data Creation Method (Overlap vs Heuristic vs Graded)
# ============================================================================
def ablation_data_creation_method():
    """Compare different methods of creating graded data"""

    methods = [
        ('Overlap-based', 'models/roberta_overlap/graded_delta_nli'),
        ('Heuristic-based', 'models/roberta_heuristic/graded_delta_nli'),
        ('Graded Delta', 'models/roberta_graded_delta/graded_delta_nli'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Ablation Study: Data Creation Method Comparison',
                 fontsize=16, fontweight='bold')

    metrics_summary = []

    for name, path in methods:
        metrics = load_metrics(path)

        if metrics:
            epochs = [m['epoch'] for m in metrics]

            # NDCG@3
            ax = axes[0, 0]
            ndcg3 = [m.get('ndcg@3', np.nan) for m in metrics]
            ax.plot(epochs, ndcg3, marker='o', label=name, linewidth=2.5, markersize=6)

            # NDCG@5
            ax = axes[0, 1]
            ndcg5 = [m.get('ndcg@5', np.nan) for m in metrics]
            ax.plot(epochs, ndcg5, marker='o', label=name, linewidth=2.5, markersize=6)

            # Spearman
            ax = axes[1, 0]
            spear = [m.get('spearman', np.nan) for m in metrics]
            ax.plot(epochs, spear, marker='o', label=name, linewidth=2.5, markersize=6)

            # Training Loss
            ax = axes[1, 1]
            loss = [m.get('train_loss', np.nan) for m in metrics]
            ax.plot(epochs, loss, marker='o', label=name, linewidth=2.5, markersize=6)

            metrics_summary.append({
                'method': name,
                'epochs': len(epochs),
                'final_ndcg3': ndcg3[-1] if ndcg3 else None,
                'final_ndcg5': ndcg5[-1] if ndcg5 else None,
                'final_spearman': spear[-1] if spear else None,
            })

    # Format axes
    for ax in axes.flat:
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)

    axes[0, 0].set_xlabel('Epoch', fontsize=11)
    axes[0, 0].set_ylabel('NDCG@3', fontsize=11)
    axes[0, 0].set_title('NDCG@3 by Data Creation Method', fontsize=12, fontweight='bold')

    axes[0, 1].set_xlabel('Epoch', fontsize=11)
    axes[0, 1].set_ylabel('NDCG@5', fontsize=11)
    axes[0, 1].set_title('NDCG@5 by Data Creation Method', fontsize=12, fontweight='bold')

    axes[1, 0].set_xlabel('Epoch', fontsize=11)
    axes[1, 0].set_ylabel('Spearman Correlation', fontsize=11)
    axes[1, 0].set_title('Spearman by Data Creation Method', fontsize=12, fontweight='bold')

    axes[1, 1].set_xlabel('Epoch', fontsize=11)
    axes[1, 1].set_ylabel('Training Loss', fontsize=11)
    axes[1, 1].set_title('Training Loss by Data Creation Method', fontsize=12, fontweight='bold')
    axes[1, 1].set_yscale('log')

    plt.tight_layout()

    output_file = 'plots/ablation_data_creation_method.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    return output_file, metrics_summary

# ============================================================================
# ABLATION STUDY 4: Model Size (RoBERTa vs 7B LLMs)
# ============================================================================
def ablation_model_size():
    """Compare RoBERTa (base) vs larger 7B models"""

    models = [
        ('RoBERTa-base (355M)', 'models/roberta_graded_delta/graded_delta_nli'),
        ('Falcon-7B', 'models/falcon7b_graded_delta_nli/graded_delta_nli'),
        ('MPT-7B', 'models/mpt7b_graded_delta_nli/graded_delta_nli'),
        ('Phi-2 (2.7B)', 'models/phi2_graded_delta_nli/graded_delta_nli'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Ablation Study: Model Size Comparison',
                 fontsize=16, fontweight='bold')

    metrics_summary = []

    for name, path in models:
        metrics = load_metrics(path)

        if metrics:
            epochs = [m['epoch'] for m in metrics]
            loss = [m.get('train_loss', 0.0001) for m in metrics]

            # Training Loss - Linear scale
            axes[0, 0].plot(epochs, loss, marker='o', label=name, linewidth=2, markersize=4)

            # Training Loss - Log scale
            axes[0, 1].plot(epochs, loss, marker='o', label=name, linewidth=2, markersize=4)

            # MAP (Mean Average Precision)
            map_vals = [m.get('map', np.nan) for m in metrics]
            if not all(np.isnan(map_vals)):
                axes[1, 0].plot(epochs, map_vals, marker='o', label=name, linewidth=2, markersize=4)

            # MRR (Mean Reciprocal Rank)
            mrr_vals = [m.get('mrr', np.nan) for m in metrics]
            if not all(np.isnan(mrr_vals)):
                axes[1, 1].plot(epochs, mrr_vals, marker='o', label=name, linewidth=2, markersize=4)

            # Check what metrics are available
            has_ndcg = 'ndcg@3' in metrics[-1] if metrics else False
            has_map = 'map' in metrics[-1] if metrics else False

            metrics_summary.append({
                'model': name,
                'epochs': len(epochs),
                'final_loss': loss[-1] if loss else None,
                'final_map': metrics[-1].get('map', None) if metrics else None,
                'final_mrr': metrics[-1].get('mrr', None) if metrics else None,
                'has_ndcg': has_ndcg,
                'has_map': has_map,
            })

    # Format axes
    axes[0, 0].set_xlabel('Epoch', fontsize=11)
    axes[0, 0].set_ylabel('Training Loss', fontsize=11)
    axes[0, 0].set_title('Training Loss (Linear Scale)', fontsize=12, fontweight='bold')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].set_xlabel('Epoch', fontsize=11)
    axes[0, 1].set_ylabel('Training Loss (log scale)', fontsize=11)
    axes[0, 1].set_title('Training Loss (Log Scale)', fontsize=12, fontweight='bold')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_yscale('log')

    axes[1, 0].set_xlabel('Epoch', fontsize=11)
    axes[1, 0].set_ylabel('MAP (Mean Average Precision)', fontsize=11)
    axes[1, 0].set_title('MAP Validation Metric', fontsize=12, fontweight='bold')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim([0, 1.05])

    axes[1, 1].set_xlabel('Epoch', fontsize=11)
    axes[1, 1].set_ylabel('MRR (Mean Reciprocal Rank)', fontsize=11)
    axes[1, 1].set_title('MRR Validation Metric', fontsize=12, fontweight='bold')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].set_ylim([0, 1.05])

    plt.tight_layout()

    output_file = 'plots/ablation_model_size.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

    return output_file, metrics_summary

# ============================================================================
# Main
# ============================================================================
def main():
    print("=" * 80)
    print("ABLATION STUDIES ANALYSIS")
    print("=" * 80)
    print()

    Path('plots').mkdir(exist_ok=True)

    # Study 1: Training Epochs
    print("1. Training Epochs Ablation (10 vs 50 epochs)...")
    output1, summary1 = ablation_training_epochs()
    print(f"   ✓ Saved: {output1}")
    print("\n   Results:")
    for item in summary1:
        improvement_ndcg3 = ((item['ndcg3_50'] - item['ndcg3_10']) / item['ndcg3_10'] * 100) if item['ndcg3_50'] and item['ndcg3_10'] else 0
        print(f"   {item['model']}: NDCG@3 {item['ndcg3_10']:.4f}→{item['ndcg3_50']:.4f} ({improvement_ndcg3:+.2f}%)")
    print()

    # Study 2: Dataset Ablation
    print("2. Dataset Ablation (Delta NLI vs MultiNLI vs SNLI)...")
    output2, summary2 = ablation_dataset()
    print(f"   ✓ Saved: {output2}")
    print("\n   Results:")
    for item in summary2:
        print(f"   {item['dataset']}: NDCG@3={item['final_ndcg3']:.4f}, Spearman={item['final_spearman']:.4f}")
    print()

    # Study 3: Data Creation Method
    print("3. Data Creation Method Ablation (Overlap vs Heuristic vs Graded)...")
    output3, summary3 = ablation_data_creation_method()
    print(f"   ✓ Saved: {output3}")
    print("\n   Results:")
    for item in summary3:
        print(f"   {item['method']}: NDCG@3={item['final_ndcg3']:.4f}, Spearman={item['final_spearman']:.4f}")
    print()

    # Study 4: Model Size
    print("4. Model Size Ablation (RoBERTa vs 7B models)...")
    output4, summary4 = ablation_model_size()
    print(f"   ✓ Saved: {output4}")
    print("\n   Results:")
    for item in summary4:
        if item['has_map']:
            print(f"   {item['model']}: Loss={item['final_loss']:.6f}, MAP={item['final_map']:.4f}, MRR={item['final_mrr']:.4f}")
        else:
            print(f"   {item['model']}: Loss={item['final_loss']:.6f}")
    print()

    print("=" * 80)
    print("SUMMARY OF ABLATION STUDIES")
    print("=" * 80)
    print("""
1. Training Duration (10 vs 50 epochs)
   - Tests: Does longer training improve performance?
   - Models: Overlap, MultiNLI, SNLI

2. Dataset Comparison
   - Tests: Which NLI dataset works best?
   - Datasets: Delta NLI, MultiNLI, SNLI

3. Data Creation Method
   - Tests: Which method of creating graded data is most effective?
   - Methods: Overlap-based, Heuristic-based, Graded Delta

4. Model Size
   - Tests: Do larger models perform better?
   - Models: RoBERTa (355M) vs Falcon/MPT (7B) vs Phi-2 (2.7B)
   - Note: Only training loss available for 7B models
    """)

    print("\nADDITIONAL ABLATION STUDIES POSSIBLE:")
    print("=" * 80)
    print("""
5. Loss Function Ablation (PENDING - waiting for models to finish)
   - ListNet vs RankNet vs ApproxNDCG vs MSE
   - Currently: ListNet complete, RankNet in progress, ApproxNDCG queued

6. Learning Rate Ablation (FUTURE)
   - Would need to train models with different learning rates

7. Batch Size Ablation (FUTURE)
   - Would need to train models with different batch sizes

8. Architecture Ablation (FUTURE)
   - Compare different transformer architectures
    """)
    print("=" * 80)

if __name__ == '__main__':
    main()
