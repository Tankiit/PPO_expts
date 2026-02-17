#!/bin/bash
# Complete pipeline: Extract predictions from models and generate score compression plot
#
# This script:
# 1. Extracts predictions from trained model checkpoints
# 2. Aggregates predictions by quality level
# 3. Generates publication-quality score compression visualization
#
# Usage:
#   ./analyze_and_plot_score_compression.sh
#   or
#   ./analyze_and_plot_score_compression.sh --checkpoint path/to/model.pt

set -e  # Exit on error

# Configuration
CHECKPOINT="${1:-minimal_working_dir/models/simple_ranking/best_model.pt}"
DATA_PATH="data/graded_delta_nli/validation_graded.json"
OUTPUT_DIR="score_compression_analysis"
PREDICTIONS_FILE="$OUTPUT_DIR/predictions.json"
FIGURE_PATH="$OUTPUT_DIR/score_compression.pdf"

# Create output directory
mkdir -p "$OUTPUT_DIR"

echo "========================================="
echo "Score Compression Analysis Pipeline"
echo "========================================="
echo "Checkpoint: $CHECKPOINT"
echo "Data: $DATA_PATH"
echo "Output: $OUTPUT_DIR"
echo ""

# Step 1: Extract predictions
echo "Step 1: Extracting predictions from trained model..."
python3 extract_score_compression.py \
    --checkpoint "$CHECKPOINT" \
    --data "$DATA_PATH" \
    --output "$PREDICTIONS_FILE" \
    --max_examples 50

echo ""

# Step 2: Generate visualization
echo "Step 2: Generating score compression visualization..."
python3 plot_score_compression.py \
    --predictions "$PREDICTIONS_FILE" \
    --model_names "Trained_Model" \
    --output "$FIGURE_PATH"

echo ""
echo "========================================="
echo "Analysis complete!"
echo "========================================="
echo "Results saved to: $OUTPUT_DIR"
echo "  - Predictions: $PREDICTIONS_FILE"
echo "  - Figure: $FIGURE_PATH"
echo ""
echo "To view the figure:"
echo "  - PDF: $FIGURE_PATH"
echo "  - PNG: ${FIGURE_PATH%.pdf}.png"
echo ""

# Display summary statistics
echo "Summary Statistics:"
python3 - <<EOF
import json
import numpy as np

with open("$PREDICTIONS_FILE", 'r') as f:
    data = json.load(f)

quality_order = ['gold', 'good', 'fair', 'poor', 'nonsense']
names = ['Q5 (Gold)', 'Q4 (Good)', 'Q3 (Fair)', 'Q2 (Poor)', 'Q1 (None)']

print("\nQuality Level  |  Mean Pred  |  Std Dev  |  True Score  |  Samples")
print("-" * 75)

for quality, name in zip(quality_order, names):
    if quality in data:
        preds = [p['predicted'] for p in data[quality]]
        true = data[quality][0]['true'] if data[quality] else 0
        print(f"{name:14s}  |  {np.mean(preds):.3f}     |  {np.std(preds):.3f}    |  {true:.3f}       |  {len(preds):3d}")

preds_all = [p['predicted'] for quality in quality_order for p in data.get(quality, [])]
print(f"\nOverall Statistics:")
print(f"  Total predictions: {len(preds_all)}")
print(f"  Mean prediction: {np.mean(preds_all):.3f}")
print(f"  Std deviation: {np.std(preds_all):.3f}")
print(f"  Range: {np.max(preds_all) - np.min(preds_all):.3f}")

# Compute separation ratio
quality_means = [np.mean([p['predicted'] for p in data.get(q, [])]) for q in quality_order]
pred_range = max(quality_means) - min(quality_means)
separation_ratio = pred_range / 1.0  # Ground truth range is 1.0
print(f"  Separation ratio: {separation_ratio:.3f}")

if separation_ratio < 0.1:
    print(f"\n  ⚠️  SEVERE SCORE COMPRESSION DETECTED (ratio < 0.1)")
    print(f"      Model fails to separate different quality levels!")
elif separation_ratio < 0.5:
    print(f"\n  ⚠️  MODERATE SCORE COMPRESSION (ratio < 0.5)")
    print(f"      Model has limited ability to separate quality levels.")
else:
    print(f"\n  ✓ Good separation (ratio >= 0.5)")
EOF

echo ""
