"""
Analyze existing trained models using their training metrics
Comprehensive analysis without requiring dataset loading
"""
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from existing_models_loader import ExistingModelsLoader


class ExistingModelsAnalyzer:
    """Analyzer for existing trained models using training metrics"""

    def __init__(self, models_dir: str = "models"):
        self.loader = ExistingModelsLoader(models_dir)
        self.training_metrics = self._collect_all_training_metrics()

    def _collect_all_training_metrics(self):
        """Collect training metrics from all models"""
        metrics = {}

        for model_name, model_info in self.loader.available_models.items():
            if model_info['final_metrics']:
                # Convert list of epoch metrics to DataFrame
                df = pd.DataFrame(model_info['metrics'])
                metrics[model_name] = {
                    'final_metrics': model_info['final_metrics'],
                    'all_metrics': df,
                    'model_info': model_info,
                    'best_epoch': df['train_loss'].idxmin() + 1 if len(df) > 0 else 1,
                    'best_loss': df['train_loss'].min() if len(df) > 0 else 0
                }

        return metrics

    def analyze_training_progress(self):
        """Analyze training progress across models"""
        print("="*80)
        print("TRAINING PROGRESS ANALYSIS")
        print("="*80)

        for model_name, model_data in self.training_metrics.items():
            df = model_data['all_metrics']

            if len(df) > 0:
                print(f"\n{model_name}:")
                print(f"  Epochs trained: {len(df)}")
                print(f"  Initial loss: {df.iloc[0]['train_loss']:.6f}")
                print(f"  Final loss: {df.iloc[-1]['train_loss']:.6f}")
                print(f"  Best loss: {model_data['best_loss']:.6f} (epoch {model_data['best_epoch']})")
                print(f"  Final NDCG@5: {model_data['final_metrics'].get('ndcg@5', 0):.4f}")
                print(f"  Final Spearman: {model_data['final_metrics'].get('spearman', 0):.4f}")

    def compare_model_families(self):
        """Compare different model families and configurations"""
        print(f"\n{'='*80}")
        print("MODEL FAMILY COMPARISON")
        print(f"{'='*80}")

        # Group models by their characteristics
        model_groups = self._group_models_by_characteristics()

        for group_name, models in model_groups.items():
            print(f"\n{group_name} ({len(models)} models):")

            group_metrics = []
            for model_name in models:
                if model_name in self.training_metrics:
                    model_data = self.training_metrics[model_name]
                    final_metrics = model_data['final_metrics']
                    group_metrics.append({
                        'name': model_name,
                        'ndcg5': final_metrics.get('ndcg@5', 0),
                        'spearman': final_metrics.get('spearman', 0),
                        'epochs': len(model_data['all_metrics']),
                        'final_loss': final_metrics.get('train_loss', 0)
                    })

            if group_metrics:
                group_df = pd.DataFrame(group_metrics)
                print(f"  Average NDCG@5: {group_df['ndcg5'].mean():.4f} ± {group_df['ndcg5'].std():.4f}")
                print(f"  Average Spearman: {group_df['spearman'].mean():.4f} ± {group_df['spearman'].std():.4f}")
                print(f"  Average epochs: {group_df['epochs'].mean():.1f}")

                # Top 3 models in this group
                top_models = group_df.nlargest(3, 'ndcg5')
                for i, (_, row) in enumerate(top_models.iterrows(), 1):
                    print(f"    {i}. {row['name']}: NDCG@5={row['ndcg5']:.4f}, Spearman={row['spearman']:.4f}")

    def _group_models_by_characteristics(self):
        """Group models by their training characteristics"""
        groups = {
            'RoBERTa Models': [],
            'Large Language Models (7B+)': [],
            'Different Datasets': {}
        }

        for model_name, model_data in self.loader.available_models.items():
            # Group by base model type
            if 'roberta' in model_name.lower():
                groups['RoBERTa Models'].append(model_name)
            elif any(size in model_name.lower() for size in ['7b', '12b', '70b']):
                groups['Large Language Models (7B+)'].append(model_name)

            # Group by dataset
            dataset = model_data.get('dataset', 'unknown')
            if dataset != 'unknown' and dataset not in groups['Different Datasets']:
                groups['Different Datasets'][dataset] = []
            if dataset != 'unknown':
                groups['Different Datasets'][dataset].append(model_name)

        return groups

    def analyze_convergence_patterns(self):
        """Analyze convergence patterns and training efficiency"""
        print(f"\n{'='*80}")
        print("TRAINING CONVERGENCE ANALYSIS")
        print(f"{'='*80}")

        convergence_data = []

        for model_name, model_data in self.training_metrics.items():
            df = model_data['all_metrics']

            if len(df) > 5:  # Only analyze models with sufficient epochs
                # Calculate convergence metrics
                initial_loss = df.iloc[0]['train_loss']
                final_loss = df.iloc[-1]['train_loss']
                reduction = (initial_loss - final_loss) / initial_loss

                # Estimate convergence epoch (when improvement slows down)
                losses = df['train_loss'].values
                if len(losses) > 3:
                    # Simple convergence detection: when improvement is small
                    improvements = np.diff(losses)
                    small_improvements = np.abs(improvements) < 0.001 * initial_loss
                    if np.any(small_improvements):
                        convergence_epochs = np.where(small_improvements)[0] + 1
                        convergence_epoch = float(convergence_epochs[0])  # Take first occurrence
                    else:
                        convergence_epoch = float(len(losses))
                else:
                    convergence_epoch = float(len(losses))

                convergence_data.append({
                    'model': model_name,
                    'epochs': len(df),
                    'initial_loss': initial_loss,
                    'final_loss': final_loss,
                    'loss_reduction': reduction,
                    'convergence_epoch': convergence_epoch,
                    'efficiency': reduction / len(df),  # Loss reduction per epoch
                    'final_ndcg5': model_data['final_metrics'].get('ndcg@5', 0),
                    'final_spearman': model_data['final_metrics'].get('spearman', 0)
                })

        if convergence_data:
            conv_df = pd.DataFrame(convergence_data)

            print(f"Analyzed {len(convergence_data)} models with sufficient training data:")
            print(f"Average epochs trained: {conv_df['epochs'].mean():.1f}")
            print(f"Average loss reduction: {conv_df['loss_reduction'].mean():.2%}")
            if len(conv_df['convergence_epoch'].dropna()) > 0:
                print(f"Average convergence epoch: {conv_df['convergence_epoch'].dropna().mean():.1f}")
            else:
                print(f"Average convergence epoch: N/A")

            # Find most efficient models (highest loss reduction per epoch)
            efficient_models = conv_df.nlargest(5, 'efficiency')
            print(f"\nMost efficient training (loss reduction per epoch):")
            for i, (_, row) in enumerate(efficient_models.iterrows(), 1):
                print(f"  {i}. {row['model']}: {row['efficiency']:.4f} per epoch, "
                      f"NDCG@5: {row['final_ndcg5']:.4f}")

    def create_visualizations(self):
        """Create comprehensive visualizations"""
        output_dir = Path("model_analysis_results")
        output_dir.mkdir(exist_ok=True)

        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

        if not self.training_metrics:
            print("No training metrics to visualize!")
            return

        # 1. Final Performance Comparison
        final_metrics = []
        for model_name, model_data in self.training_metrics.items():
            final_metrics.append({
                'model': model_name,
                'ndcg5': model_data['final_metrics'].get('ndcg@5', 0),
                'spearman': model_data['final_metrics'].get('spearman', 0),
                'map': model_data['final_metrics'].get('map', 0),
                'epochs': len(model_data['all_metrics'])
            })

        final_df = pd.DataFrame(final_metrics)

        # Final performance scatter plot
        plt.figure(figsize=(12, 8))
        scatter = plt.scatter(final_df['epochs'], final_df['ndcg5'],
                          c=final_df['spearman'], s=100, alpha=0.6, cmap='viridis')
        plt.colorbar(scatter, label='Spearman Correlation')
        plt.xlabel('Training Epochs')
        plt.ylabel('Final NDCG@5')
        plt.title('Training Duration vs Final Performance')

        # Add annotations for top performers
        top_performers = final_df.nlargest(3, 'ndcg5')
        for _, row in top_performers.iterrows():
            plt.annotate(row['model'], (row['epochs'], row['ndcg5']),
                        xytext=(5, 5), textcoords='offset points')

        plt.tight_layout()
        plt.savefig(output_dir / "training_vs_performance.png", dpi=300, bbox_inches='tight')
        plt.close()

        # 2. Training Curves
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()

        # Plot training curves for top 4 models
        top_models = final_df.nlargest(4, 'ndcg5')
        colors = plt.cm.Set1(np.linspace(0, 1, len(top_models)))

        for i, (_, row) in enumerate(top_models.iterrows()):
            model_name = row['model']
            if model_name in self.training_metrics:
                df = self.training_metrics[model_name]['all_metrics']

                # Training loss
                axes[0].plot(df.index + 1, df['train_loss'],
                           label=model_name, color=colors[i], linewidth=2)

                # NDCG@5
                if 'ndcg@5' in df.columns:
                    axes[1].plot(df.index + 1, df['ndcg@5'],
                               label=model_name, color=colors[i], linewidth=2)

                # Spearman
                if 'spearman' in df.columns:
                    axes[2].plot(df.index + 1, df['spearman'],
                               label=model_name, color=colors[i], linewidth=2)

                # MAP
                if 'map' in df.columns:
                    axes[3].plot(df.index + 1, df['map'],
                               label=model_name, color=colors[i], linewidth=2)

        axes[0].set_title('Training Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)

        axes[1].set_title('NDCG@5')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('NDCG@5')
        axes[1].legend()
        axes[1].grid(True)

        axes[2].set_title('Spearman Correlation')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Spearman')
        axes[2].legend()
        axes[2].grid(True)

        axes[3].set_title('Mean Average Precision')
        axes[3].set_xlabel('Epoch')
        axes[3].set_ylabel('MAP')
        axes[3].legend()
        axes[3].grid(True)

        plt.tight_layout()
        plt.savefig(output_dir / "training_curves_top4.png", dpi=300, bbox_inches='tight')
        plt.close()

        # 3. Performance distribution
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        metrics = ['ndcg5', 'spearman', 'map']
        colors = ['skyblue', 'lightcoral', 'palegreen']

        for i, metric in enumerate(metrics):
            if metric in final_df.columns:
                axes[i//2, i%2].hist(final_df[metric], bins=10, alpha=0.7, color=colors[i], edgecolor='black')
                axes[i//2, i%2].set_title(f'Distribution of Final {metric.upper().replace("@5", "@5")}')
                axes[i//2, i%2].set_xlabel(metric.upper().replace("@5", "@5"))
                axes[i//2, i%2].set_ylabel('Frequency')
                axes[i//2, i%2].axvline(final_df[metric].mean(), color='red', linestyle='--',
                                     label=f'Mean: {final_df[metric].mean():.3f}')
                axes[i//2, i%2].legend()
                axes[i//2, i%2].grid(True)

        # Remove unused subplot
        axes[1, 1].remove()

        plt.tight_layout()
        plt.savefig(output_dir / "performance_distributions.png", dpi=300, bbox_inches='tight')
        plt.close()

        print(f"Visualizations saved to: {output_dir}")

    def save_analysis_report(self):
        """Save comprehensive analysis report"""
        output_dir = Path("model_analysis_results")
        output_dir.mkdir(exist_ok=True)

        # Collect analysis results
        final_metrics = []
        for model_name, model_data in self.training_metrics.items():
            final_metrics.append({
                'model': model_name,
                'dataset': model_data['model_info'].get('dataset', 'unknown'),
                'epochs_trained': len(model_data['all_metrics']),
                'initial_loss': model_data['all_metrics'].iloc[0]['train_loss'] if len(model_data['all_metrics']) > 0 else 0,
                'final_loss': model_data['final_metrics'].get('train_loss', 0),
                'loss_reduction': 0,
                'best_epoch': model_data['best_epoch'],
                'final_ndcg5': model_data['final_metrics'].get('ndcg@5', 0),
                'final_spearman': model_data['final_metrics'].get('spearman', 0),
                'final_map': model_data['final_metrics'].get('map', 0)
            })

            # Calculate loss reduction
            if final_metrics[-1]['initial_loss'] > 0:
                final_metrics[-1]['loss_reduction'] = (
                    (final_metrics[-1]['initial_loss'] - final_metrics[-1]['final_loss']) /
                    final_metrics[-1]['initial_loss']
                )

        results_df = pd.DataFrame(final_metrics)

        # Save detailed results
        results_df.to_csv(output_dir / "comprehensive_model_analysis.csv", index=False)

        # Calculate summary statistics
        summary = {
            'total_models_analyzed': len(results_df),
            'performance_summary': {
                'avg_ndcg5': float(results_df['final_ndcg5'].mean()),
                'avg_spearman': float(results_df['final_spearman'].mean()),
                'avg_map': float(results_df['final_map'].mean()),
                'avg_epochs': float(results_df['epochs_trained'].mean()),
                'avg_loss_reduction': float(results_df['loss_reduction'].mean())
            },
            'top_performers': {
                'by_ndcg5': results_df.nlargest(5, 'final_ndcg5')[
                    ['model', 'dataset', 'final_ndcg5', 'epochs_trained']
                ].to_dict('records'),
                'by_spearman': results_df.nlargest(5, 'final_spearman')[
                    ['model', 'dataset', 'final_spearman', 'epochs_trained']
                ].to_dict('records')
            },
            'dataset_comparison': {}
        }

        # Add dataset comparison separately to avoid tuple keys
        dataset_comparison = results_df.groupby('dataset').agg({
            'final_ndcg5': ['mean', 'std', 'count'],
            'final_spearman': ['mean', 'std', 'count'],
            'epochs_trained': ['mean', 'count']
        }).round(4)

        # Convert to JSON-serializable format
        for dataset in dataset_comparison.index:
            summary['dataset_comparison'][dataset] = {
                'ndcg5_mean': float(dataset_comparison.loc[dataset, ('final_ndcg5', 'mean')]),
                'ndcg5_std': float(dataset_comparison.loc[dataset, ('final_ndcg5', 'std')]),
                'ndcg5_count': int(dataset_comparison.loc[dataset, ('final_ndcg5', 'count')]),
                'spearman_mean': float(dataset_comparison.loc[dataset, ('final_spearman', 'mean')]),
                'spearman_std': float(dataset_comparison.loc[dataset, ('final_spearman', 'std')]),
                'spearman_count': int(dataset_comparison.loc[dataset, ('final_spearman', 'count')]),
                'epochs_mean': float(dataset_comparison.loc[dataset, ('epochs_trained', 'mean')]),
                'epochs_count': int(dataset_comparison.loc[dataset, ('epochs_trained', 'count')])
            }

        with open(output_dir / "analysis_summary.json", 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\nAnalysis report saved to:")
        print(f"  - Detailed results: {output_dir / 'comprehensive_model_analysis.csv'}")
        print(f"  - Summary statistics: {output_dir / 'analysis_summary.json'}")
        print(f"  - Visualizations: {output_dir}")

        return summary


def main():
    """Main analysis function"""
    analyzer = ExistingModelsAnalyzer()

    print("Analyzing existing trained models...")
    print(f"Found {len(analyzer.training_metrics)} models with training metrics")

    # Run comprehensive analysis
    analyzer.analyze_training_progress()
    analyzer.compare_model_families()
    analyzer.analyze_convergence_patterns()
    analyzer.create_visualizations()
    summary = analyzer.save_analysis_report()

    print(f"\n{'='*80}")
    print("COMPREHENSIVE ANALYSIS COMPLETED")
    print(f"{'='*80}")
    print(f"Models analyzed: {summary['total_models_analyzed']}")
    print(f"Average final NDCG@5: {summary['performance_summary']['avg_ndcg5']:.4f}")
    print(f"Average final Spearman: {summary['performance_summary']['avg_spearman']:.4f}")
    print(f"Average final MAP: {summary['performance_summary']['avg_map']:.4f}")
    print(f"Average training epochs: {summary['performance_summary']['avg_epochs']:.1f}")


if __name__ == "__main__":
    main()