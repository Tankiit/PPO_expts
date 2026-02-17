#!/usr/bin/env python3
"""
Extract predicted scores from trained model and visualize score compression.
This script loads a trained ranking model and evaluates it on validation data
grouped by quality levels to show how well the model separates different qualities.
"""

import torch
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
import argparse

from ranking_models import RankingRewardModel


def load_model(checkpoint_path, device='cuda'):
    """Load trained model from checkpoint"""
    print(f"Loading model from: {checkpoint_path}")

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Try to extract model config from checkpoint
    if isinstance(checkpoint, dict):
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            config = checkpoint.get('config', {})
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            config = checkpoint.get('config', {})
        else:
            state_dict = checkpoint
            config = {}
    else:
        print("Warning: Checkpoint format not recognized, trying to load as state dict")
        state_dict = checkpoint
        config = {}

    # Get model configuration
    base_model = config.get('base_model', 'bert-base-uncased')
    output_mode = config.get('output_mode', 'regression')
    dropout = config.get('dropout', 0.1)

    print(f"Model config: base_model={base_model}, output_mode={output_mode}")

    # Create model
    model = RankingRewardModel(
        base_model=base_model,
        output_mode=output_mode,
        dropout=dropout
    )

    # Load state dict
    # Remove 'module.' prefix if present (from DataParallel)
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k.replace('module.', '')
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict, strict=False)
    model.to(device)
    model.eval()

    print("Model loaded successfully!")
    return model


def load_validation_data(data_path):
    """Load validation data with quality labels"""
    print(f"Loading validation data from: {data_path}")

    with open(data_path, 'r') as f:
        data = json.load(f)

    print(f"Loaded {len(data)} examples")
    return data


def extract_predictions_by_quality(model, data, device='cuda', max_examples=50):
    """
    Extract predictions grouped by quality level.

    Args:
        model: Trained RankingRewardModel
        data: Validation data with quality_levels
        device: Device to run inference on
        max_examples: Maximum examples per quality level to evaluate

    Returns:
        Dictionary with quality level as key and list of (pred, true_score) tuples
    """
    model.eval()

    # Quality level mapping
    quality_map = {
        'gold': 5,
        'good': 4,
        'fair': 3,
        'poor': 2,
        'nonsense': 1
    }

    # Group by quality
    quality_predictions = {q: [] for q in quality_map.keys()}

    print("\nExtracting predictions...")

    with torch.no_grad():
        for example in tqdm(data, desc="Processing examples"):
            query = example['query']
            explanations = example['explanations']
            quality_levels = example.get('quality_levels', [])
            scores = example.get('scores', [])

            # Process each explanation
            for exp, quality, true_score in zip(explanations, quality_levels, scores):
                if quality not in quality_map:
                    continue

                # Limit examples per quality
                if len(quality_predictions[quality]) >= max_examples:
                    continue

                # Tokenize input
                inputs = model.tokenizer(
                    query,
                    exp,
                    padding='max_length',
                    truncation=True,
                    max_length=512,
                    return_tensors='pt'
                )

                input_ids = inputs['input_ids'].to(device)
                attention_mask = inputs['attention_mask'].to(device)
                token_type_ids = inputs.get('token_type_ids', None)

                if token_type_ids is not None:
                    token_type_ids = token_type_ids.to(device)

                # Get prediction
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    token_type_ids=token_type_ids
                )

                pred_score = outputs.item() if isinstance(outputs, torch.Tensor) else outputs

                quality_predictions[quality].append({
                    'predicted': pred_score,
                    'true': true_score,
                    'query': query[:100],  # Truncate for storage
                    'explanation': exp[:100]
                })

    # Print statistics
    print("\n=== Prediction Statistics ===")
    for quality in quality_map.keys():
        preds = [p['predicted'] for p in quality_predictions[quality]]
        trues = [p['true'] for p in quality_predictions[quality]]
        print(f"{quality:12s}: n={len(preds):3d}, "
              f"pred_mean={np.mean(preds):.3f} (±{np.std(preds):.3f}), "
              f"true_mean={np.mean(trues):.3f}")

    return quality_predictions


def compute_separation_metrics(quality_predictions):
    """
    Compute separation metrics for visualization.

    Returns:
        Dictionary with metrics for each quality level
    """
    quality_order = ['gold', 'good', 'fair', 'poor', 'nonsense']

    results = {
        'ground_truth': [],
        'predicted': [],
        'quality_labels': []
    }

    for quality in quality_order:
        preds = [p['predicted'] for p in quality_predictions[quality]]
        trues = [p['true'] for p in quality_predictions[quality]]

        # Average prediction for this quality level
        avg_pred = np.mean(preds)
        avg_true = np.mean(trues)

        results['predicted'].append(avg_pred)
        results['ground_truth'].append(avg_true)
        results['quality_labels'].append(quality)

    # Compute separation ratio
    pred_range = max(results['predicted']) - min(results['predicted'])
    gt_range = max(results['ground_truth']) - min(results['ground_truth'])
    separation_ratio = pred_range / gt_range if gt_range > 0 else 0

    print(f"\n=== Separation Metrics ===")
    print(f"Ground truth range: {gt_range:.3f}")
    print(f"Predicted range: {pred_range:.3f}")
    print(f"Separation ratio: {separation_ratio:.3f}")

    return results, separation_ratio


def save_predictions(quality_predictions, output_path):
    """Save predictions to JSON file"""
    # Convert to serializable format
    serializable_data = {}
    for quality, items in quality_predictions.items():
        serializable_data[quality] = [
            {
                'predicted': float(p['predicted']),
                'true': float(p['true']),
                'query': p['query'],
                'explanation': p['explanation']
            }
            for p in items
        ]

    with open(output_path, 'w') as f:
        json.dump(serializable_data, f, indent=2)

    print(f"\nPredictions saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Extract score compression data from trained model')
    parser.add_argument('--checkpoint', type=str,
                       default='minimal_working_dir/models/simple_ranking/best_model.pt',
                       help='Path to model checkpoint')
    parser.add_argument('--data', type=str,
                       default='data/graded_delta_nli/validation_graded.json',
                       help='Path to validation data with quality labels')
    parser.add_argument('--output', type=str,
                       default='score_compression_predictions.json',
                       help='Output path for predictions')
    parser.add_argument('--max_examples', type=int, default=50,
                       help='Maximum examples per quality level')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')

    args = parser.parse_args()

    # Check if CUDA is available
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'

    # Load model
    model = load_model(args.checkpoint, device=args.device)

    # Load data
    data = load_validation_data(args.data)

    # Extract predictions
    quality_predictions = extract_predictions_by_quality(
        model, data, device=args.device, max_examples=args.max_examples
    )

    # Compute metrics
    results, separation_ratio = compute_separation_metrics(quality_predictions)

    # Save predictions
    save_predictions(quality_predictions, args.output)

    # Print summary for plotting
    print("\n=== Data for Plotting ===")
    print("Quality levels (Q5 to Q1):")
    quality_names = ['Q5 (Gold)', 'Q4 (Good)', 'Q3 (Fair)', 'Q2 (Poor)', 'Q1 (None)']
    for i, (name, gt, pred) in enumerate(zip(quality_names, results['ground_truth'], results['predicted'])):
        print(f"  {name:15s}: GT={gt:.3f}, Pred={pred:.3f}")

    return results


if __name__ == '__main__':
    main()
