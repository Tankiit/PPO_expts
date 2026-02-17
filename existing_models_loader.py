"""
Load and integrate existing pre-trained models for comprehensive evaluation
"""
import torch
import json
import os
from pathlib import Path
from typing import Dict, List, Any
import glob

from ranking_models import RankingRewardModel


class ExistingModelsLoader:
    """Loader for existing pre-trained ranking models"""

    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.available_models = {}
        self._scan_existing_models()

    def _scan_existing_models(self):
        """Scan the models directory to find all available models"""
        print("Scanning for existing models...")

        # Find all training_metrics.json files
        metrics_files = list(self.models_dir.rglob("training_metrics.json"))

        for metrics_file in metrics_files:
            try:
                # Load metrics
                with open(metrics_file, 'r') as f:
                    metrics = json.load(f)

                # Determine model directory path
                model_dir = metrics_file.parent

                # Find .pt model files
                model_files = list(model_dir.glob("*.pt"))
                if not model_files:
                    continue

                # Extract model information
                model_info = self._extract_model_info(model_dir, metrics)
                if model_info:
                    self.available_models[model_info['name']] = model_info

            except Exception as e:
                print(f"Error loading {metrics_file}: {e}")

        print(f"Found {len(self.available_models)} existing models")

    def _extract_model_info(self, model_dir: Path, metrics: List[Dict]) -> Dict[str, Any]:
        """Extract model information from directory path and metrics"""
        # Parse directory structure to get model details
        path_parts = model_dir.parts

        model_info = {
            'path': str(model_dir),
            'metrics': metrics,
            'final_metrics': metrics[-1] if metrics else {},
            'model_files': [str(f) for f in model_dir.glob("*.pt")]
        }

        # Extract model name and details from path
        parent_dir = model_dir.name
        grandparent_dir = model_dir.parent.name

        # Try to identify model type and dataset
        model_info['name'] = f"{grandparent_dir}_{parent_dir}"
        model_info['dataset'] = grandparent_dir
        model_info['model_type'] = parent_dir

        # Extract key metrics
        if metrics:
            final_metrics = metrics[-1]
            model_info.update({
                'final_ndcg5': final_metrics.get('ndcg@5', 0),
                'final_spearman': final_metrics.get('spearman', 0),
                'final_loss': final_metrics.get('train_loss', 0),
                'epochs_trained': len(metrics)
            })

        return model_info

    def load_model(self, model_name: str, device: str = "cuda"):
        """Load a specific pre-trained model"""
        if model_name not in self.available_models:
            raise ValueError(f"Model '{model_name}' not found. Available models: {list(self.available_models.keys())}")

        model_info = self.available_models[model_name]

        # Find the best model file (best_model.pt preferred)
        model_files = model_info['model_files']
        best_model_file = None

        for file_path in model_files:
            if 'best_model.pt' in file_path:
                best_model_file = file_path
                break
        else:
            # Use first available .pt file
            best_model_file = model_files[0]

        print(f"Loading model {model_name} from {best_model_file}")

        # Determine base model from model name/dataset
        base_model = self._infer_base_model(model_name)

        # Create ranking model
        model = RankingRewardModel(
            base_model=base_model,
            output_mode="regression",
            dropout=0.1  # Set dropout to 0 for inference
        )

        # Load pretrained weights
        checkpoint = torch.load(best_model_file, map_location=device)

        # Handle different checkpoint formats
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model.to(device)
        model.eval()

        print(f"Successfully loaded {model_name} on {device}")
        print(f"Final NDCG@5: {model_info['final_ndcg5']:.4f}")
        print(f"Final Spearman: {model_info['final_spearman']:.4f}")

        return model, model_info

    def _infer_base_model(self, model_name: str) -> str:
        """Infer the base model from the model name"""
        model_name_lower = model_name.lower()

        # Check for specific model indicators
        if 'roberta' in model_name_lower:
            return "roberta-base"
        elif 'llama' in model_name_lower:
            # Try to determine Llama variant
            if '7b' in model_name_lower:
                return "meta-llama/Llama-2-7b-hf"
            else:
                return "meta-llama/Llama-2-7b-hf"
        elif 'mistral' in model_name_lower:
            return "mistralai/Mistral-7B-v0.1"
        elif 'falcon' in model_name_lower:
            return "tiiuae/falcon-7b"
        elif 'gemma' in model_name_lower:
            return "google/gemma-7b"
        elif 'mpt' in model_name_lower:
            return "mosaicml/mpt-7b"
        elif 'phi' in model_name_lower:
            return "microsoft/phi-2"
        else:
            # Default to RoBERTa as it's most common in your dataset
            return "roberta-base"

    def get_model_summary(self) -> Dict[str, Any]:
        """Get a summary of all available models"""
        summary = {
            'total_models': len(self.available_models),
            'models_by_dataset': {},
            'best_models': {
                'by_ndcg5': [],
                'by_spearman': [],
                'by_lowest_loss': []
            },
            'model_details': {}
        }

        # Group models by dataset
        for model_name, model_info in self.available_models.items():
            dataset = model_info['dataset']
            if dataset not in summary['models_by_dataset']:
                summary['models_by_dataset'][dataset] = []
            summary['models_by_dataset'][dataset].append(model_name)

        # Find best performing models
        models_with_metrics = [
            (name, info) for name, info in self.available_models.items()
            if info['final_metrics']
        ]

        if models_with_metrics:
            # Sort by NDCG@5
            sorted_by_ndcg5 = sorted(models_with_metrics, key=lambda x: x[1]['final_ndcg5'], reverse=True)
            summary['best_models']['by_ndcg5'] = [
                {'name': name, 'ndcg5': info['final_ndcg5'], 'dataset': info['dataset']}
                for name, info in sorted_by_ndcg5[:5]
            ]

            # Sort by Spearman
            sorted_by_spearman = sorted(models_with_metrics, key=lambda x: x[1]['final_spearman'], reverse=True)
            summary['best_models']['by_spearman'] = [
                {'name': name, 'spearman': info['final_spearman'], 'dataset': info['dataset']}
                for name, info in sorted_by_spearman[:5]
            ]

            # Sort by lowest loss
            sorted_by_loss = sorted(models_with_metrics, key=lambda x: x[1]['final_loss'])
            summary['best_models']['by_lowest_loss'] = [
                {'name': name, 'loss': info['final_loss'], 'dataset': info['dataset']}
                for name, info in sorted_by_loss[:5]
            ]

        summary['model_details'] = {
            name: {
                'dataset': info['dataset'],
                'model_type': info['model_type'],
                'epochs_trained': info['epochs_trained'],
                'final_ndcg5': info['final_ndcg5'],
                'final_spearman': info['final_spearman'],
                'final_loss': info['final_loss'],
                'path': info['path']
            }
            for name, info in self.available_models.items()
        }

        return summary

    def print_model_summary(self):
        """Print a formatted summary of available models"""
        summary = self.get_model_summary()

        print(f"\n{'='*80}")
        print(f"EXISTING MODELS SUMMARY")
        print(f"{'='*80}")
        print(f"Total models found: {summary['total_models']}")

        print(f"\nModels by dataset:")
        for dataset, models in summary['models_by_dataset'].items():
            print(f"  {dataset}: {len(models)} models")
            for model in models[:3]:  # Show first 3
                info = summary['model_details'][model]
                print(f"    - {model} (NDCG@5: {info['final_ndcg5']:.3f})")
            if len(models) > 3:
                print(f"    ... and {len(models) - 3} more")

        print(f"\nTop 5 models by NDCG@5:")
        for i, model in enumerate(summary['best_models']['by_ndcg5'], 1):
            print(f"  {i}. {model['name']} - {model['dataset']}: {model['ndcg5']:.4f}")

        print(f"\nTop 5 models by Spearman:")
        for i, model in enumerate(summary['best_models']['by_spearman'], 1):
            print(f"  {i}. {model['name']} - {model['dataset']}: {model['spearman']:.4f}")

        print(f"{'='*80}")


if __name__ == "__main__":
    # Test the loader
    loader = ExistingModelsLoader()
    loader.print_model_summary()

    # Try loading a model
    if loader.available_models:
        first_model = list(loader.available_models.keys())[0]
        print(f"\nAttempting to load: {first_model}")
        try:
            model, info = loader.load_model(first_model)
            print("✅ Model loaded successfully!")
        except Exception as e:
            print(f"❌ Error loading model: {e}")