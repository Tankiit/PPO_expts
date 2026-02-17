"""
Comprehensive evaluation of existing trained models
Analyzes performance across datasets, models, and training configurations
"""
import torch
import json
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Tuple
import warnings
warnings.filterwarnings('ignore')

from existing_models_loader import ExistingModelsLoader
from ranking_models import RankingRewardModel
from ranking_evaluator import RankingEvaluator


class ExistingModelsEvaluator:
    """Comprehensive evaluator for existing trained models"""

    def __init__(self, models_dir: str = "models"):
        self.loader = ExistingModelsLoader(models_dir)
        self.evaluator = RankingEvaluator()
        self.results = []

    def load_model_safely(self, model_name: str, base_model_override: str = None):
        """Load model with error handling and base model override"""
        try:
            if base_model_override:
                # Force specific base model
                model = RankingRewardModel(base_model=base_model_override, output_mode="regression", dropout=0.0)

                # Load checkpoint
                model_info = self.loader.available_models[model_name]
                best_model_file = model_info['model_files'][0]  # Use first available file

                checkpoint = torch.load(best_model_file, map_location='cpu')

                # Try to load state dict
                if 'model_state_dict' in checkpoint:
                    model.load_state_dict(checkpoint['model_state_dict'], strict=False)
                else:
                    model.load_state_dict(checkpoint, strict=False)
            else:
                model, model_info = self.loader.load_model(model_name, device='cpu')

            model.eval()
            return model, model_info

        except Exception as e:
            print(f"Error loading {model_name}: {str(e)}")
            return None, None

    def evaluate_model_on_dataset(self, model, model_info, dataset_name: str, max_examples: int = 100):
        """Evaluate a model on a specific dataset"""
        try:
            # Load dataset
            if dataset_name == "graded_delta_nli":
                from graded_delta_nli_loader import load_graded_delta_nli_data
                data = load_graded_delta_nli_data()
            elif dataset_name == "heuristic":
                from graded_delta_nli_loader import load_graded_delta_nli_data
                data = load_graded_delta_nli_data()  # Same loader
            elif dataset_name == "overlap":
                from graded_delta_nli_loader import load_graded_delta_nli_data
                data = load_graded_delta_nli_data()
            elif dataset_name == "multinli":
                from graded_multinli_loader import load_graded_multinli_data
                data = load_graded_multinli_data()
            elif dataset_name == "snli":
                from graded_snli_loader import load_graded_snli_data
                data = load_graded_snli_data()
            else:
                print(f"Skipping unknown dataset: {dataset_name}")
                return None

            # Limit examples for evaluation
            if len(data['test']) > max_examples:
                data['test'] = data['test'][:max_examples]

            # Create ranking format
            ranking_examples = []
            for example in data['test']:
                if 'query' in example and 'explanations' in example:
                    ranking_examples.append({
                        'query': example['query'],
                        'explanations': example['explanations'],
                        'scores': example.get('scores', [0.5] * len(example['explanations'])),
                        'num_candidates': len(example['explanations'])
                    })

            if len(ranking_examples) == 0:
                print(f"No valid examples found for {dataset_name}")
                return None

            # Evaluate
            evaluation_results = self.evaluator.evaluate(model, ranking_examples)

            return {
                'model_name': model_info['name'],
                'dataset': dataset_name,
                'num_examples': len(ranking_examples),
                **evaluation_results
            }

        except Exception as e:
            print(f"Error evaluating {model_info['name']} on {dataset_name}: {str(e)}")
            return None

    def run_comprehensive_evaluation(self):
        """Run evaluation on all available models"""
        print("="*80)
        print("COMPREHENSIVE EVALUATION OF EXISTING MODELS")
        print("="*80)

        # Evaluate each model on relevant datasets
        for model_name, model_info in self.loader.available_models.items():
            print(f"\nEvaluating {model_name}...")

            # Determine appropriate base model
            base_model_override = None
            if 'roberta' not in model_name.lower():
                # Force RoBERTa as base model for consistency
                base_model_override = "roberta-base"

            # Load model
            model, loaded_info = self.load_model_safely(model_name, base_model_override)
            if model is None:
                print(f"Skipping {model_name} due to loading error")
                continue

            # Determine which datasets to evaluate on
            dataset_name = model_info.get('dataset', '')
            if 'graded_delta' in dataset_name or 'heuristic' in dataset_name or 'overlap' in dataset_name:
                datasets_to_test = ['graded_delta_nli']
            elif 'multinli' in dataset_name:
                datasets_to_test = ['multinli']
            elif 'snli' in dataset_name:
                datasets_to_test = ['snli']
            else:
                datasets_to_test = ['graded_delta_nli']  # Default

            # Evaluate on each relevant dataset
            for dataset in datasets_to_test:
                result = self.evaluate_model_on_dataset(model, loaded_info, dataset)
                if result:
                    self.results.append(result)
                    print(f"  ✅ {dataset}: NDCG@5={result.get('ndcg@5', 0):.4f}, Spearman={result.get('spearman', 0):.4f}")
                else:
                    print(f"  ❌ {dataset}: Evaluation failed")

    def analyze_results(self):
        """Analyze and visualize evaluation results"""
        if not self.results:
            print("No evaluation results to analyze!")
            return

        print(f"\n{'='*80}")
        print("EVALUATION RESULTS ANALYSIS")
        print(f"{'='*80}")

        # Create DataFrame
        df = pd.DataFrame(self.results)

        # Summary statistics
        print(f"\nSummary Statistics:")
        print(f"Total evaluations: {len(df)}")
        print(f"Models evaluated: {df['model_name'].nunique()}")
        print(f"Datasets used: {df['dataset'].nunique()}")

        print(f"\nOverall Performance:")
        print(f"Average NDCG@5: {df['ndcg@5'].mean():.4f} ± {df['ndcg@5'].std():.4f}")
        print(f"Average Spearman: {df['spearman'].mean():.4f} ± {df['spearman'].std():.4f}")
        print(f"Average MAP: {df['map'].mean():.4f} ± {df['map'].std():.4f}")

        # Best performing models
        print(f"\nTop 5 Models by NDCG@5:")
        top_models = df.nlargest(5, 'ndcg@5')[['model_name', 'dataset', 'ndcg@5', 'spearman']]
        for i, (_, row) in enumerate(top_models.iterrows(), 1):
            print(f"  {i}. {row['model_name']} on {row['dataset']}: NDCG@5={row['ndcg@5']:.4f}, Spearman={row['spearman']:.4f}")

        # Performance by dataset
        print(f"\nPerformance by Dataset:")
        dataset_stats = df.groupby('dataset').agg({
            'ndcg@5': ['mean', 'std'],
            'spearman': ['mean', 'std'],
            'map': ['mean', 'std'],
            'model_name': 'count'
        }).round(4)
        print(dataset_stats)

        # Create visualizations
        self._create_visualizations(df)

    def _create_visualizations(self, df: pd.DataFrame):
        """Create comprehensive visualizations"""
        output_dir = Path("evaluation_results")
        output_dir.mkdir(exist_ok=True)

        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

        # 1. NDCG@5 Distribution
        plt.figure(figsize=(12, 8))
        sns.boxplot(data=df, x='dataset', y='ndcg@5')
        plt.title('NDCG@5 Performance by Dataset')
        plt.ylabel('NDCG@5')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(output_dir / "ndcg5_by_dataset.png", dpi=300, bbox_inches='tight')
        plt.close()

        # 2. Model Performance Comparison
        plt.figure(figsize=(15, 10))
        model_avg = df.groupby('model_name').agg({
            'ndcg@5': 'mean',
            'spearman': 'mean',
            'map': 'mean'
        }).reset_index()

        # Create subplots
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        metrics = ['ndcg@5', 'spearman', 'map']
        for i, metric in enumerate(metrics):
            top_models = model_avg.nlargest(10, metric)
            axes[i].bar(range(len(top_models)), top_models[metric])
            axes[i].set_title(f'Top 10 Models by {metric.upper()}')
            axes[i].set_ylabel(metric.upper())
            axes[i].set_xticks(range(len(top_models)))
            axes[i].set_xticklabels(top_models['model_name'].str.replace('_', '\n'), rotation=45, ha='right')

        plt.tight_layout()
        plt.savefig(output_dir / "top_models_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()

        # 3. Correlation Heatmap
        plt.figure(figsize=(10, 8))
        metrics_df = df[['ndcg@5', 'spearman', 'map', 'kendall_tau', 'mrr', 'precision@1', 'recall@5']]
        correlation_matrix = metrics_df.corr()

        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.3f')
        plt.title('Correlation Between Ranking Metrics')
        plt.tight_layout()
        plt.savefig(output_dir / "metrics_correlation.png", dpi=300, bbox_inches='tight')
        plt.close()

        # 4. Training vs Performance Analysis
        # Add training metrics from existing models
        training_data = []
        for model_name, model_info in self.loader.available_models.items():
            if model_info['final_metrics']:
                training_data.append({
                    'model_name': model_name,
                    'epochs_trained': model_info['epochs_trained'],
                    'final_loss': model_info['final_loss']
                })

        if training_data:
            training_df = pd.DataFrame(training_data)
            merged_df = pd.merge(df, training_df, on='model_name', how='inner')

            if len(merged_df) > 0:
                plt.figure(figsize=(12, 8))

                # Scatter plot: epochs vs NDCG@5
                plt.subplot(1, 2, 1)
                sns.scatter(data=merged_df, x='epochs_trained', y='ndcg@5', alpha=0.6)
                plt.xlabel('Epochs Trained')
                plt.ylabel('NDCG@5')
                plt.title('Training Duration vs Performance')

                # Scatter plot: final loss vs NDCG@5
                plt.subplot(1, 2, 2)
                sns.scatter(data=merged_df, x='final_loss', y='ndcg@5', alpha=0.6)
                plt.xlabel('Final Training Loss')
                plt.ylabel('NDCG@5')
                plt.title('Training Loss vs Performance')

                plt.tight_layout()
                plt.savefig(output_dir / "training_vs_performance.png", dpi=300, bbox_inches='tight')
                plt.close()

        print(f"Visualizations saved to: {output_dir}")

    def save_results(self):
        """Save evaluation results to files"""
        output_dir = Path("evaluation_results")
        output_dir.mkdir(exist_ok=True)

        # Save detailed results
        results_df = pd.DataFrame(self.results)
        results_df.to_csv(output_dir / "detailed_evaluation_results.csv", index=False)

        # Save summary statistics
        summary_stats = {
            'total_evaluations': len(self.results),
            'models_evaluated': len(set(r['model_name'] for r in self.results)),
            'datasets_evaluated': len(set(r['dataset'] for r in self.results)),
            'overall_performance': {
                'avg_ndcg5': float(results_df['ndcg@5'].mean()),
                'avg_spearman': float(results_df['spearman'].mean()),
                'avg_map': float(results_df['map'].mean())
            },
            'top_performing_models': results_df.nlargest(5, 'ndcg@5')[['model_name', 'dataset', 'ndcg@5']].to_dict('records')
        }

        with open(output_dir / "evaluation_summary.json", 'w') as f:
            json.dump(summary_stats, f, indent=2)

        print(f"\nResults saved to:")
        print(f"  - Detailed results: {output_dir / 'detailed_evaluation_results.csv'}")
        print(f"  - Summary statistics: {output_dir / 'evaluation_summary.json'}")
        print(f"  - Visualizations: {output_dir}")

        return summary_stats


def main():
    """Main evaluation function"""
    evaluator = ExistingModelsEvaluator()

    # Print model summary
    evaluator.loader.print_model_summary()

    # Run comprehensive evaluation
    evaluator.run_comprehensive_evaluation()

    # Analyze results
    evaluator.analyze_results()

    # Save results
    summary = evaluator.save_results()

    print(f"\n{'='*80}")
    print("EVALUATION COMPLETED")
    print(f"{'='*80}")
    print(f"Total evaluations: {summary['total_evaluations']}")
    print(f"Models evaluated: {summary['models_evaluated']}")
    print(f"Average NDCG@5: {summary['overall_performance']['avg_ndcg5']:.4f}")
    print(f"Average Spearman: {summary['overall_performance']['avg_spearman']:.4f}")
    print(f"Average MAP: {summary['overall_performance']['avg_map']:.4f}")


if __name__ == "__main__":
    main()