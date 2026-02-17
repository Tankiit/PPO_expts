"""
Comprehensive Evaluation and Visualization System
Advanced metrics and visualizations for ranking model comparison
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Any, Tuple, Optional
from pathlib import Path
import json
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.offline as pyo
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import ndcg_score, average_precision_score


class RankingMetrics:
    """Comprehensive ranking evaluation metrics"""

    @staticmethod
    def ndcg_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 5) -> float:
        """Normalized Discounted Cumulative Gain at k"""
        if len(y_true) == 0:
            return 0.0
        try:
            return ndcg_score([y_true], [y_score], k=k)
        except:
            return 0.0

    @staticmethod
    def precision_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 5) -> float:
        """Precision at k"""
        if len(y_true) == 0:
            return 0.0

        # Get top k indices
        top_k_indices = np.argsort(y_score)[-k:][::-1]
        top_k_true = y_true[top_k_indices]

        # Consider items with score > 0.5 as relevant
        relevant = np.sum(top_k_true > 0.5)
        return relevant / k

    @staticmethod
    def recall_at_k(y_true: np.ndarray, y_score: np.ndarray, k: int = 5) -> float:
        """Recall at k"""
        if len(y_true) == 0:
            return 0.0

        # Get top k indices
        top_k_indices = np.argsort(y_score)[-k:][::-1]
        top_k_true = y_true[top_k_indices]

        # Consider items with score > 0.5 as relevant
        relevant_retrieved = np.sum(top_k_true > 0.5)
        total_relevant = np.sum(y_true > 0.5)

        return relevant_retrieved / total_relevant if total_relevant > 0 else 0.0

    @staticmethod
    def map_score(y_true: np.ndarray, y_score: np.ndarray) -> float:
        """Mean Average Precision"""
        if len(y_true) == 0:
            return 0.0

        # Convert to binary relevance (score > 0.5)
        binary_true = (y_true > 0.5).astype(int)
        return average_precision_score(binary_true, y_score)

    @staticmethod
    def mean_reciprocal_rank(y_true: np.ndarray, y_score: np.ndarray) -> float:
        """Mean Reciprocal Rank"""
        if len(y_true) == 0:
            return 0.0

        # Sort by predicted score
        sorted_indices = np.argsort(y_score)[::-1]
        sorted_true = y_true[sorted_indices]

        # Find first relevant (score > 0.5)
        for i, score in enumerate(sorted_true):
            if score > 0.5:
                return 1.0 / (i + 1)

        return 0.0

    @staticmethod
    def spearman_correlation(y_true: np.ndarray, y_score: np.ndarray) -> float:
        """Spearman rank correlation"""
        if len(y_true) < 2:
            return 0.0

        correlation, _ = spearmanr(y_true, y_score)
        return correlation if not np.isnan(correlation) else 0.0

    @staticmethod
    def kendall_tau(y_true: np.ndarray, y_score: np.ndarray) -> float:
        """Kendall's Tau correlation"""
        if len(y_true) < 2:
            return 0.0

        correlation, _ = kendalltau(y_true, y_score)
        return correlation if not np.isnan(correlation) else 0.0

    @staticmethod
    def compute_all_metrics(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
        """Compute all ranking metrics"""
        return {
            "ndcg@1": RankingMetrics.ndcg_at_k(y_true, y_score, k=1),
            "ndcg@3": RankingMetrics.ndcg_at_k(y_true, y_score, k=3),
            "ndcg@5": RankingMetrics.ndcg_at_k(y_true, y_score, k=5),
            "ndcg@10": RankingMetrics.ndcg_at_k(y_true, y_score, k=10),
            "precision@1": RankingMetrics.precision_at_k(y_true, y_score, k=1),
            "precision@3": RankingMetrics.precision_at_k(y_true, y_score, k=3),
            "precision@5": RankingMetrics.precision_at_k(y_true, y_score, k=5),
            "recall@5": RankingMetrics.recall_at_k(y_true, y_score, k=5),
            "recall@10": RankingMetrics.recall_at_k(y_true, y_score, k=10),
            "map": RankingMetrics.map_score(y_true, y_score),
            "mrr": RankingMetrics.mean_reciprocal_rank(y_true, y_score),
            "spearman": RankingMetrics.spearman_correlation(y_true, y_score),
            "kendall_tau": RankingMetrics.kendall_tau(y_true, y_score),
            "mae": np.mean(np.abs(y_true - y_score)),
            "rmse": np.sqrt(np.mean((y_true - y_score) ** 2))
        }


class ComprehensiveEvaluator:
    """Comprehensive evaluation system for ranking experiments"""

    def __init__(self, results_file: str, output_dir: str = "evaluations"):
        self.results_file = Path(results_file)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load results
        with open(self.results_file, 'r') as f:
            self.data = json.load(f)

        self.results = self.data.get("results", [])
        self.config = self.data.get("config", {})
        self.summary = self.data.get("summary", {})

        # Create results DataFrame
        self.df = self.create_results_dataframe()

    def create_results_dataframe(self) -> pd.DataFrame:
        """Create pandas DataFrame from results"""
        rows = []

        for result in self.results:
            if result.get("status") == "success":
                row = {
                    "experiment": result["experiment_name"],
                    "dataset": result["dataset"],
                    "model": result["model"],
                    "loss_function": result["loss_function"],
                    "training_time": result.get("training_time", 0)
                }

                # Add metrics
                metrics = result.get("metrics", {})
                for key, value in metrics.items():
                    if not key.endswith("_std"):  # Skip std deviations for now
                        row[key] = value

                rows.append(row)

        return pd.DataFrame(rows)

    def generate_summary_statistics(self) -> Dict[str, Any]:
        """Generate comprehensive summary statistics"""
        if self.df.empty:
            return {}

        stats = {}

        # Overall statistics
        stats["total_experiments"] = len(self.df)
        stats["datasets"] = list(self.df["dataset"].unique())
        stats["models"] = list(self.df["model"].unique())
        stats["loss_functions"] = list(self.df["loss_function"].unique())

        # Best performing experiments
        metrics_to_consider = ["ndcg@5", "map", "spearman", "mrr"]

        for metric in metrics_to_consider:
            if metric in self.df.columns:
                best_experiments = self.df.nlargest(5, metric)[["experiment", metric, "dataset", "model", "loss_function"]]
                stats[f"top_5_{metric}"] = best_experiments.to_dict("records")

        # Dataset-wise analysis
        dataset_stats = {}
        for dataset in self.df["dataset"].unique():
            dataset_df = self.df[self.df["dataset"] == dataset]
            dataset_stats[dataset] = {
                "experiments": len(dataset_df),
                "models": list(dataset_df["model"].unique()),
                "loss_functions": list(dataset_df["loss_function"].unique())
            }

            # Best model for each metric
            for metric in metrics_to_consider:
                if metric in dataset_df.columns:
                    best_idx = dataset_df[metric].idxmax()
                    best_model = dataset_df.loc[best_idx, "model"]
                    best_score = dataset_df.loc[best_idx, metric]
                    dataset_stats[dataset][f"best_model_{metric}"] = {"model": best_model, "score": best_score}

        stats["dataset_analysis"] = dataset_stats

        # Model-wise analysis
        model_stats = {}
        for model in self.df["model"].unique():
            model_df = self.df[self.df["model"] == model]
            model_stats[model] = {
                "experiments": len(model_df),
                "datasets": list(model_df["dataset"].unique())
            }

            # Average performance
            for metric in metrics_to_consider:
                if metric in model_df.columns:
                    avg_score = model_df[metric].mean()
                    model_stats[model][f"avg_{metric}"] = avg_score

        stats["model_analysis"] = model_stats

        # Loss function analysis
        loss_stats = {}
        for loss_fn in self.df["loss_function"].unique():
            loss_df = self.df[self.df["loss_function"] == loss_fn]
            loss_stats[loss_fn] = {
                "experiments": len(loss_df)
            }

            for metric in metrics_to_consider:
                if metric in loss_df.columns:
                    avg_score = loss_df[metric].mean()
                    loss_stats[loss_fn][f"avg_{metric}"] = avg_score

        stats["loss_function_analysis"] = loss_stats

        return stats

    def create_visualization_plots(self) -> Dict[str, str]:
        """Create comprehensive visualization plots"""
        plot_paths = {}

        if self.df.empty:
            return plot_paths

        # Set style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

        # 1. Overall Performance Comparison (NDCG@5)
        fig, ax = plt.subplots(figsize=(12, 8))
        top_experiments = self.df.nlargest(15, "ndcg@5")
        bars = ax.bar(range(len(top_experiments)), top_experiments["ndcg@5"])
        ax.set_xlabel('Experiments')
        ax.set_ylabel('NDCG@5')
        ax.set_title('Top 15 Experiments by NDCG@5')
        ax.set_xticks(range(len(top_experiments)))
        ax.set_xticklabels(top_experiments["experiment"], rotation=45, ha='right')

        # Color bars by model
        model_colors = {}
        for i, (_, row) in enumerate(top_experiments.iterrows()):
            model = row["model"]
            if model not in model_colors:
                model_colors[model] = plt.cm.tab10(len(model_colors))
            bars[i].set_color(model_colors[model])

        # Add legend
        legend_elements = [plt.Rectangle((0,0),1,1, fc=color, label=model)
                          for model, color in model_colors.items()]
        ax.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left')

        plt.tight_layout()
        ndcg_plot_path = self.output_dir / "top_experiments_ndcg5.png"
        plt.savefig(ndcg_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        plot_paths["ndcg5_comparison"] = str(ndcg_plot_path)

        # 2. Model Performance Comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        metrics = ["ndcg@5", "map", "spearman", "mrr"]

        for i, metric in enumerate(metrics):
            if metric in self.df.columns:
                ax = axes[i//2, i%2]
                sns.boxplot(data=self.df, x="model", y=metric, ax=ax)
                ax.set_title(f'{metric.upper()} by Model')
                ax.set_xlabel('Model')
                ax.set_ylabel(metric.upper())
                ax.tick_params(axis='x', rotation=45)

        plt.suptitle('Model Performance Comparison Across Metrics', fontsize=16)
        plt.tight_layout()
        model_comparison_path = self.output_dir / "model_comparison_metrics.png"
        plt.savefig(model_comparison_path, dpi=300, bbox_inches='tight')
        plt.close()
        plot_paths["model_comparison"] = str(model_comparison_path)

        # 3. Dataset vs Model Heatmap
        if "ndcg@5" in self.df.columns:
            pivot_table = self.df.pivot_table(values="ndcg@5", index="dataset", columns="model", aggfunc="mean")

            fig, ax = plt.subplots(figsize=(12, 8))
            sns.heatmap(pivot_table, annot=True, cmap="YlOrRd", ax=ax, fmt=".3f")
            ax.set_title('NDCG@5 Performance: Datasets vs Models')
            ax.set_xlabel('Model')
            ax.set_ylabel('Dataset')

            plt.tight_layout()
            heatmap_path = self.output_dir / "dataset_model_heatmap.png"
            plt.savefig(heatmap_path, dpi=300, bbox_inches='tight')
            plt.close()
            plot_paths["dataset_model_heatmap"] = str(heatmap_path)

        # 4. Loss Function Comparison
        if len(self.df["loss_function"].unique()) > 1:
            fig, axes = plt.subplots(2, 2, figsize=(15, 12))

            for i, metric in enumerate(metrics):
                if metric in self.df.columns:
                    ax = axes[i//2, i%2]
                    sns.boxplot(data=self.df, x="loss_function", y=metric, ax=ax)
                    ax.set_title(f'{metric.upper()} by Loss Function')
                    ax.set_xlabel('Loss Function')
                    ax.set_ylabel(metric.upper())

            plt.suptitle('Loss Function Comparison Across Metrics', fontsize=16)
            plt.tight_layout()
            loss_comparison_path = self.output_dir / "loss_function_comparison.png"
            plt.savefig(loss_comparison_path, dpi=300, bbox_inches='tight')
            plt.close()
            plot_paths["loss_comparison"] = str(loss_comparison_path)

        # 5. Training Time vs Performance
        if "training_time" in self.df.columns and "ndcg@5" in self.df.columns:
            fig, ax = plt.subplots(figsize=(10, 6))

            scatter = ax.scatter(self.df["training_time"], self.df["ndcg@5"],
                               c=range(len(self.df)), cmap="viridis", alpha=0.6)
            ax.set_xlabel('Training Time (seconds)')
            ax.set_ylabel('NDCG@5')
            ax.set_title('Training Time vs Performance')

            # Add model labels for best performers
            top_5_idx = self.df["ndcg@5"].nlargest(5).index
            for idx in top_5_idx:
                ax.annotate(self.df.loc[idx, "model"],
                           (self.df.loc[idx, "training_time"], self.df.loc[idx, "ndcg@5"]),
                           xytext=(5, 5), textcoords='offset points')

            plt.colorbar(scatter, label='Experiment Index')
            plt.tight_layout()
            time_vs_performance_path = self.output_dir / "training_time_vs_performance.png"
            plt.savefig(time_vs_performance_path, dpi=300, bbox_inches='tight')
            plt.close()
            plot_paths["time_vs_performance"] = str(time_vs_performance_path)

        return plot_paths

    def create_interactive_plots(self) -> Dict[str, str]:
        """Create interactive Plotly visualizations"""
        interactive_paths = {}

        if self.df.empty:
            return interactive_paths

        # 1. Interactive Scatter Plot: Models vs Performance
        if "ndcg@5" in self.df.columns:
            fig = px.scatter(self.df, x="model", y="ndcg@5", color="dataset",
                           size="training_time" if "training_time" in self.df.columns else None,
                           hover_data=["experiment", "loss_function"],
                           title="Model Performance by Dataset (NDCG@5)")
            fig.update_layout(height=600)
            scatter_path = self.output_dir / "interactive_performance_scatter.html"
            fig.write_html(str(scatter_path))
            interactive_paths["performance_scatter"] = str(scatter_path)

        # 2. Interactive Bar Chart: Top Experiments
        if "ndcg@5" in self.df.columns:
            top_experiments = self.df.nlargest(20, "ndcg@5")
            fig = px.bar(top_experiments, x="experiment", y="ndcg@5",
                        color="model", hover_data=["dataset", "loss_function"],
                        title="Top 20 Experiments by NDCG@5")
            fig.update_layout(height=600, xaxis_tickangle=-45)
            bar_path = self.output_dir / "interactive_top_experiments.html"
            fig.write_html(str(bar_path))
            interactive_paths["top_experiments"] = str(bar_path)

        # 3. Interactive Comparison Matrix
        if len(self.df["model"].unique()) > 1 and len(self.df["dataset"].unique()) > 1:
            pivot_table = self.df.pivot_table(values="ndcg@5", index="dataset", columns="model", aggfunc="mean")

            fig = px.imshow(pivot_table, text_auto=True, aspect="auto",
                          title="NDCG@5 Performance Matrix (Models vs Datasets)",
                          labels=dict(x="Model", y="Dataset", color="NDCG@5"))
            fig.update_layout(height=500)
            matrix_path = self.output_dir / "interactive_performance_matrix.html"
            fig.write_html(str(matrix_path))
            interactive_paths["performance_matrix"] = str(matrix_path)

        return interactive_paths

    def generate_report(self) -> str:
        """Generate comprehensive HTML report"""
        stats = self.generate_summary_statistics()
        plot_paths = self.create_visualization_plots()
        interactive_paths = self.create_interactive_plots()

        html_template = """
<!DOCTYPE html>
<html>
<head>
    <title>Ranking Experiment Evaluation Report</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 40px; }
        .header { text-align: center; margin-bottom: 40px; }
        .summary { background-color: #f5f5f5; padding: 20px; border-radius: 5px; margin-bottom: 30px; }
        .section { margin-bottom: 30px; }
        .plot-container { text-align: center; margin: 20px 0; }
        .plot-container img { max-width: 100%; height: auto; }
        table { border-collapse: collapse; width: 100%; margin: 20px 0; }
        th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
        th { background-color: #f2f2f2; }
        .best-score { color: green; font-weight: bold; }
        .interactive-link { color: #0066cc; text-decoration: none; font-weight: bold; }
    </style>
</head>
<body>
    <div class="header">
        <h1>Ranking Experiment Evaluation Report</h1>
        <p>Generated on: {timestamp}</p>
        <p>Experiment: {experiment_name}</p>
    </div>

    <div class="summary">
        <h2>Summary Statistics</h2>
        <ul>
            <li>Total Experiments: {total_experiments}</li>
            <li>Datasets: {datasets}</li>
            <li>Models: {models}</li>
            <li>Loss Functions: {loss_functions}</li>
            <li>Success Rate: {success_rate:.1%}</li>
            <li>Total Training Time: {total_time:.1f} hours</li>
        </ul>
    </div>

    <div class="section">
        <h2>Top Performing Experiments</h2>
        {top_experiments_table}
    </div>

    <div class="section">
        <h2>Performance Visualizations</h2>
        {plots_html}
    </div>

    <div class="section">
        <h2>Interactive Visualizations</h2>
        {interactive_html}
    </div>

    <div class="section">
        <h2>Dataset Analysis</h2>
        {dataset_analysis_table}
    </div>

    <div class="section">
        <h2>Model Analysis</h2>
        {model_analysis_table}
    </div>

</body>
</html>
        """

        # Generate top experiments table
        top_experiments_html = ""
        if "top_5_ndcg@5" in stats:
            top_experiments_html += "<h3>Top Experiments by NDCG@5</h3><table>"
            top_experiments_html += "<tr><th>Experiment</th><th>Dataset</th><th>Model</th><th>Loss Function</th><th>NDCG@5</th></tr>"
            for exp in stats["top_5_ndcg@5"]:
                top_experiments_html += f"""
                <tr>
                    <td>{exp['experiment']}</td>
                    <td>{exp['dataset']}</td>
                    <td>{exp['model']}</td>
                    <td>{exp['loss_function']}</td>
                    <td class="best-score">{exp['ndcg@5']:.4f}</td>
                </tr>
                """
            top_experiments_html += "</table>"

        # Generate plots HTML
        plots_html = ""
        for plot_name, plot_path in plot_paths.items():
            plot_filename = Path(plot_path).name
            plots_html += f"""
            <div class="plot-container">
                <h3>{plot_name.replace('_', ' ').title()}</h3>
                <img src="{plot_filename}" alt="{plot_name}">
            </div>
            """

        # Generate interactive plots HTML
        interactive_html = ""
        for plot_name, plot_path in interactive_paths.items():
            plot_filename = Path(plot_path).name
            interactive_html += f"""
            <p><a href="{plot_filename}" class="interactive-link">View {plot_name.replace('_', ' ').title()} (Interactive)</a></p>
            """

        # Generate dataset analysis table
        dataset_analysis_html = "<table>"
        dataset_analysis_html += "<tr><th>Dataset</th><th>Experiments</th><th>Best Model (NDCG@5)</th><th>Best Score</th></tr>"
        for dataset, data in stats.get("dataset_analysis", {}).items():
            best_model_info = data.get("best_model_ndcg@5", {"model": "N/A", "score": 0})
            dataset_analysis_html += f"""
            <tr>
                <td>{dataset}</td>
                <td>{data['experiments']}</td>
                <td>{best_model_info['model']}</td>
                <td>{best_model_info['score']:.4f}</td>
            </tr>
            """
        dataset_analysis_html += "</table>"

        # Generate model analysis table
        model_analysis_html = "<table>"
        model_analysis_html += "<tr><th>Model</th><th>Experiments</th><th>Avg NDCG@5</th><th>Avg MAP</th></tr>"
        for model, data in stats.get("model_analysis", {}).items():
            avg_ndcg = data.get("avg_ndcg@5", 0)
            avg_map = data.get("avg_map", 0)
            model_analysis_html += f"""
            <tr>
                <td>{model}</td>
                <td>{data['experiments']}</td>
                <td>{avg_ndcg:.4f}</td>
                <td>{avg_map:.4f}</td>
            </tr>
            """
        model_analysis_html += "</table>"

        # Fill template
        html_content = html_template.format(
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            experiment_name=self.config.get("name", "Unknown"),
            total_experiments=stats.get("total_experiments", 0),
            datasets=", ".join(stats.get("datasets", [])),
            models=", ".join(stats.get("models", [])),
            loss_functions=", ".join(stats.get("loss_functions", [])),
            success_rate=self.summary.get("success_rate", 0),
            total_time=self.summary.get("total_training_time", 0) / 3600,
            top_experiments_table=top_experiments_html,
            plots_html=plots_html,
            interactive_html=interactive_html,
            dataset_analysis_table=dataset_analysis_html,
            model_analysis_table=model_analysis_html
        )

        # Save report
        report_path = self.output_dir / "evaluation_report.html"
        with open(report_path, 'w') as f:
            f.write(html_content)

        return str(report_path)

    def save_evaluation_results(self):
        """Save all evaluation results"""
        print("Generating comprehensive evaluation...")

        # Generate statistics
        stats = self.generate_summary_statistics()
        stats_path = self.output_dir / "evaluation_stats.json"
        with open(stats_path, 'w') as f:
            json.dump(stats, f, indent=2)
        print(f"Statistics saved to: {stats_path}")

        # Generate plots
        plot_paths = self.create_visualization_plots()
        print(f"Static plots saved: {list(plot_paths.keys())}")

        # Generate interactive plots
        interactive_paths = self.create_interactive_plots()
        print(f"Interactive plots saved: {list(interactive_paths.keys())}")

        # Generate HTML report
        report_path = self.generate_report()
        print(f"Evaluation report saved to: {report_path}")

        # Save results DataFrame as CSV
        if not self.df.empty:
            csv_path = self.output_dir / "results.csv"
            self.df.to_csv(csv_path, index=False)
            print(f"Results CSV saved to: {csv_path}")

        return {
            "stats_path": str(stats_path),
            "plot_paths": plot_paths,
            "interactive_paths": interactive_paths,
            "report_path": report_path
        }


def main():
    """Main evaluation function"""
    import argparse

    parser = argparse.ArgumentParser(description="Comprehensive evaluation of ranking experiments")
    parser.add_argument("--results", type=str, required=True, help="Path to results.json file")
    parser.add_argument("--output_dir", type=str, default="evaluations", help="Output directory for evaluations")
    parser.add_argument("--create_plots", action="store_true", help="Create visualization plots")
    parser.add_argument("--interactive", action="store_true", help="Create interactive plots")

    args = parser.parse_args()

    # Create evaluator
    evaluator = ComprehensiveEvaluator(args.results, args.output_dir)

    # Generate evaluation
    results = evaluator.save_evaluation_results()

    print(f"\nEvaluation complete! Results saved to: {args.output_dir}")
    print(f"Open {results['report_path']} in a web browser to view the full report.")


if __name__ == "__main__":
    main()