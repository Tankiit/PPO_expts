#!/bin/bash
# Monitor ListNet training progress in real-time

echo "========================================="
echo "ListNet Training Monitor"
echo "========================================="
echo ""

# Check if training is running
if ps aux | grep -v grep | grep "train_listnet_model.sh" > /dev/null; then
    echo "✓ Training is RUNNING"
    echo ""
else
    echo "⚠️  Training is NOT running"
    echo ""
fi

# Check output directory
if [ -d "models/ranking_listnet" ]; then
    echo "Output directory: models/ranking_listnet"
    echo ""

    # Check for model files
    if [ -f "models/ranking_listnet/best_model.pt" ]; then
        echo "✓ best_model.pt exists"
        ls -lh models/ranking_listnet/best_model.pt | awk '{print "   Size: " $5}'
    else
        echo "⏳ best_model.pt: not yet saved"
    fi

    if [ -f "models/ranking_listnet/final_model.pt" ]; then
        echo "✓ final_model.pt exists"
    else
        echo "⏳ final_model.pt: not yet saved"
    fi

    # Check for training metrics
    if [ -f "models/ranking_listnet/training_metrics.json" ]; then
        echo ""
        echo "=== Training Metrics ==="
        python3 -c "
import json
try:
    with open('models/ranking_listnet/training_metrics.json', 'r') as f:
        metrics = json.load(f)

    if metrics:
        last = metrics[-1]
        print(f\"Epochs completed: {len(metrics)}/5\")
        if 'ndcg@5' in last:
            print(f\"Latest NDCG@5: {last['ndcg@5']:.4f}\")
        if 'spearman' in last:
            print(f\"Latest Spearman: {last['spearman']:.4f}\")
        if 'loss' in last:
            print(f\"Latest Loss: {last['loss']:.4f}\")
except:
    print('Metrics not yet available')
" 2>/dev/null
    fi

    # Check TensorBoard logs
    if [ -d "models/ranking_listnet/tensorboard_logs" ]; then
        echo ""
        echo "✓ TensorBoard logs available"
        echo "   View with: tensorboard --logdir models/ranking_listnet/tensorboard_logs"
    fi
else
    echo "⏳ Output directory not yet created"
fi

echo ""
echo "========================================="
echo "Training Log (last 20 lines)"
echo "========================================="

if [ -f "models/ranking_listnet/training_log.txt" ]; then
    tail -20 models/ranking_listnet/training_log.txt
else
    echo "Training log not yet available"
fi

echo ""
echo "========================================="
echo "Next Steps (after training completes)"
echo "========================================="
echo "1. Extract predictions:"
echo "   python3 extract_score_compression.py \\"
echo "       --checkpoint models/ranking_listnet/best_model.pt \\"
echo "       --output listnet_predictions.json"
echo ""
echo "2. Generate comparison:"
echo "   python3 plot_with_extracted_data.py \\"
echo "       --predictions listnet_predictions.json \\"
echo "       --model_name 'ListNet'"
echo "========================================="
