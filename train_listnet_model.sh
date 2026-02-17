#!/bin/bash
# Train ranking model with ListNet loss to avoid score compression
#
# This script trains a model using ListNet loss which has been shown
# to achieve 92% separation compared to MSE's 8.9% separation.
#
# Usage:
#   ./train_listnet_model.sh
#   or
#   ./train_listnet_model.sh --epochs 10 --batch_size 32

set -e  # Exit on error

echo "========================================="
echo "Training ListNet Model"
echo "========================================="

# Configuration
BASE_MODEL="bert-base-uncased"
DATASET="ds_critique"  # Has 100 examples, good for quick training
LOSS_FUNCTION="listnet"
OUTPUT_DIR="models/ranking_listnet"
NUM_EPOCHS="${1:-10}"  # Default 10 epochs
BATCH_SIZE="${2:-16}"
LEARNING_RATE="${3:-2e-5}"
USE_CUDA="true"

echo "Configuration:"
echo "  Base Model: $BASE_MODEL"
echo "  Dataset: $DATASET"
echo "  Loss Function: $LOSS_FUNCTION"
echo "  Epochs: $NUM_EPOCHS"
echo "  Batch Size: $BATCH_SIZE"
echo "  Learning Rate: $LEARNING_RATE"
echo "  Output: $OUTPUT_DIR"
echo ""

# Check if CUDA is available
if [ "$USE_CUDA" = "true" ]; then
    if command -v nvidia-smi &> /dev/null; then
        echo "GPU detected:"
        nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
        echo ""
    else
        echo "Warning: CUDA requested but nvidia-smi not found. Using CPU."
        USE_CUDA="false"
    fi
fi

# Create output directory
mkdir -p "$OUTPUT_DIR"

# Start training
echo "Starting training..."
echo "This may take a while depending on your GPU/CPU..."
echo ""

python3 train_ranking_model.py \
    --base_model "$BASE_MODEL" \
    --dataset "$DATASET" \
    --loss_function "$LOSS_FUNCTION" \
    --output_dir "$OUTPUT_DIR" \
    --num_epochs "$NUM_EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --learning_rate "$LEARNING_RATE" \
    --use_tensorboard \
    --val_frequency 1 \
    $( [ "$USE_CUDA" = "true" ] && echo "--use_cuda" ) \
    2>&1 | tee "$OUTPUT_DIR/training_log.txt"

echo ""
echo "========================================="
echo "Training Complete!"
echo "========================================="
echo "Model saved to: $OUTPUT_DIR"
echo "Training log: $OUTPUT_DIR/training_log.txt"
echo ""

# Check if model files were created
if [ -f "$OUTPUT_DIR/best_model.pt" ]; then
    echo "✓ Best model: $OUTPUT_DIR/best_model.pt"
    MODEL_SIZE=$(du -h "$OUTPUT_DIR/best_model.pt" | cut -f1)
    echo "  Size: $MODEL_SIZE"
fi

if [ -f "$OUTPUT_DIR/final_model.pt" ]; then
    echo "✓ Final model: $OUTPUT_DIR/final_model.pt"
fi

if [ -f "$OUTPUT_DIR/training_metrics.json" ]; then
    echo "✓ Training metrics: $OUTPUT_DIR/training_metrics.json"
    echo ""
    echo "Training Summary:"
    python3 -c "
import json
with open('$OUTPUT_DIR/training_metrics.json', 'r') as f:
    metrics = json.load(f)

if metrics:
    last_epoch = metrics[-1]
    print(f\"  Epochs completed: {len(metrics)}\")
    if 'ndcg@5' in last_epoch:
        print(f\"  Final NDCG@5: {last_epoch['ndcg@5']:.4f}\")
    if 'spearman' in last_epoch:
        print(f\"  Final Spearman: {last_epoch['spearman']:.4f}\")
    if 'loss' in last_epoch:
        print(f\"  Final Loss: {last_epoch['loss']:.4f}\")
"
fi

echo ""
echo "Next steps:"
echo "  1. Extract predictions:"
echo "     python3 extract_score_compression.py \\"
echo "         --checkpoint $OUTPUT_DIR/best_model.pt \\"
echo "         --output listnet_predictions.json"
echo ""
echo "  2. Generate comparison plot:"
echo "     python3 plot_with_extracted_data.py \\"
echo "         --predictions listnet_predictions.json \\"
echo "         --model_name 'ListNet'"
echo ""
echo "========================================="
