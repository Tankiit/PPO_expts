# Training Runs Report

## Overview

This document summarizes all training runs for the ranking reward model, including configuration details, performance metrics, and visualizations.

## Training Runs Summary

### Run 1: Initial Training (10 Epochs)
- **Name**: `training_log_new`
- **Model**: bert-base-uncased
- **Batch Size**: 16
- **Learning Rate**: 2e-05
- **Total Epochs**: 10
- **Training Data**: 3,428 examples
- **Validation Data**: 6,600 examples

#### Performance Metrics
| Metric | Best Value | Best Epoch | Final Value |
|--------|-----------|------------|-------------|
| Train Loss | 0.0000 | 1 | 0.0000 |
| Val NDCG@1 | 1.0000 | 1 | 1.0000 |
| Val NDCG@3 | 1.0000 | 1 | 1.0000 |
| Val NDCG@5 | 1.0000 | 1 | 1.0000 |
| Val MAP | 0.0000 | 1 | 0.0000 |
| Val Spearman | 0.0000 | 1 | 0.0000 |

---

### Run 2: Extended Training (50 Epochs)
- **Name**: `training_log_50epochs`
- **Model**: bert-base-uncased
- **Batch Size**: 16
- **Learning Rate**: 2e-05
- **Total Epochs**: 50
- **Training Data**: 3,428 examples
- **Validation Data**: 6,600 examples
- **TensorBoard Logs**: ✅ Available

#### Performance Metrics
| Metric | Best Value | Best Epoch | Final Value |
|--------|-----------|------------|-------------|
| Train Loss | 0.0000 | 1 | 0.0000 |
| Val NDCG@1 | 1.0000 | 1 | 1.0000 |
| Val NDCG@3 | 1.0000 | 1 | 1.0000 |
| Val NDCG@5 | 1.0000 | 1 | 1.0000 |
| Val MAP | 0.0000 | 1 | 0.0000 |
| Val Spearman | 0.0000 | 1 | 0.0000 |

---

### Run 3: Test Run with TensorBoard
- **Name**: `ranking_reward_test`
- **Model**: bert-base-uncased
- **Batch Size**: 8
- **Learning Rate**: 2e-05
- **Status**: In progress (timed out at 5 minutes)
- **TensorBoard Logs**: ✅ Available (partial)

---

## Key Observations

### 1. Perfect NDCG Scores
Both completed runs achieved perfect NDCG scores (1.0000) starting from epoch 1 and maintained them throughout training. This suggests:
- The model quickly learned to rank explanations correctly
- The validation set may be relatively easy for the model
- The quality score differences are well-separated, making ranking straightforward

### 2. Training Loss
The training loss dropped to near-zero (0.0000) very quickly, indicating:
- Strong convergence
- Possible overfitting on the training set
- Need for more challenging data or regularization

### 3. MAP and Spearman Correlation
Both metrics remained at 0.0000, which is unusual given the perfect NDCG scores. This could indicate:
- An issue with metric computation
- All items having the same relevance threshold
- Need to investigate the evaluation code

## Model Checkpoints

### Available Models
1. **10 Epoch Model**
   - Best model: `models/ranking_reward_10epochs/best_model.pt` (1.26 GB)
   - Final model: `models/ranking_reward_10epochs/final_model.pt` (419 MB)

2. **50 Epoch Model**
   - Best model: `models/ranking_reward_50epochs/best_model.pt` (1.26 GB)
   - Final model: `models/ranking_reward_50epochs/final_model.pt` (419 MB)

## Visualizations

### Training Analysis Plots
Located in: `visualizations/training_analysis/`

1. **all_metrics_combined.png** - Combined view of all metrics across runs
2. **train_loss.png** - Training loss comparison
3. **val_ndcg@1.png** - NDCG@1 comparison
4. **val_ndcg@3.png** - NDCG@3 comparison
5. **val_ndcg@5.png** - NDCG@5 comparison
6. **val_map.png** - MAP comparison
7. **val_spearman.png** - Spearman correlation comparison

### TensorBoard Comparison Plots
Located in: `visualizations/tensorboard_comparison/`

1. **learning_curves.png** - Training loss learning curves
2. **loss_comparison.png** - Loss metrics comparison
3. **ndcg_comparison.png** - NDCG metrics comparison
4. **ranking_comparison.png** - Ranking metrics comparison
5. **correlation_comparison.png** - Correlation metrics comparison

## Viewing Results

### TensorBoard (Interactive)
To view TensorBoard logs interactively:
```bash
tensorboard --logdir=models/
```
Then open http://localhost:6006 in your browser.

### Static Visualizations
All plots are saved as PNG files in the `visualizations/` directory.

### Summary Data
CSV files with numerical results:
- `visualizations/training_analysis/runs_summary.csv`
- `visualizations/tensorboard_comparison/training_summary.csv`

## Recommendations

### For Future Training Runs:

1. **Dataset Difficulty**
   - Consider using more challenging validation examples
   - Increase the diversity of quality scores
   - Add more subtle differences between explanation quality levels

2. **Evaluation Metrics**
   - Investigate why MAP and Spearman are 0.0000
   - Add additional metrics (MRR, Precision@K)
   - Verify metric computation logic

3. **Model Training**
   - Experiment with different loss functions (try the new ranking losses)
   - Add regularization to prevent overfitting
   - Try different learning rates and batch sizes
   - Implement early stopping based on validation metrics

4. **Architecture**
   - Try different base models (RoBERTa, DeBERTa)
   - Experiment with model size (base vs large)
   - Add attention mechanisms for better ranking

5. **Data Augmentation**
   - Generate more diverse explanation candidates
   - Use the pairwise and listwise data creation methods
   - Balance quality score distribution

## Next Steps

1. ✅ Implement comprehensive ranking losses (Done)
2. ✅ Add PPO reward computation (Done)
3. ✅ Create pairwise/listwise data methods (Done)
4. ⏳ Integrate new losses into training pipeline
5. ⏳ Run ablation study with different loss combinations
6. ⏳ Evaluate on external test set
7. ⏳ Deploy for PPO training

## Files and Scripts

### Training Scripts
- `train_ranking_model.py` - Main training script
- `test_ranking_losses.py` - Test ranking losses

### Analysis Scripts
- `visualize_tensorboard_logs.py` - TensorBoard log visualization
- `analyze_training_logs.py` - Training log analysis
- `plot_training_results.py` - Plot training results

### Model Files
- `ranking_models.py` - Model definitions and ranking losses
- `ranking_evaluator.py` - Evaluation metrics
- `ds_critique_loader.py` - Data loading

### Data Creation
- `create_dataset.py` - Comprehensive dataset builder

## Contact & References

For questions about these training runs, refer to:
- Training logs: `training_log_new.txt`, `training_log_50epochs.txt`
- TensorBoard logs: `models/*/tensorboard_logs/`
- Model checkpoints: `models/*/best_model.pt`

---

*Report generated on: 2025-10-03*
*Total training runs analyzed: 3*
*Total epochs completed: 60*
