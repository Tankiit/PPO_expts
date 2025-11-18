# OpenLLaMA NaN Loss - Diagnosis & Fixes

## Problem
OpenLLaMA (7B) with 4-bit quantization produces **loss=nan** starting from batch 2.

## Root Cause
`ranking_models.py:348` - ListNet loss with quantized models:
```python
y_pred = torch.softmax(scores / temp, dim=-1)
```

**Issue Chain**:
1. **4-bit NF4 quantization** → reduced precision (float16)
2. **Sigmoid output** → scores in [0, 1], often very small initially
3. **Softmax(small_scores)** → numerical instability
4. **Quantization errors** amplify the problem
5. **NaN** propagates through gradients

## Evidence from Logs
```
Epoch 1/50:   0%|  | 0/2500 [loss=0.125]  # First batch OK
Epoch 1/50:   0%|  | 1/2500 [loss=nan]     # Second batch NaN!
```

## Fixes

### Fix 1: Disable Quantization (Easiest)
Train without quantization if GPU memory allows:

```bash
python train_all_datasets.py \
    --datasets delta_nli \
    --base_model openlm-research/open_llama_7b \
    --use_cuda \
    # Remove --use_quantization flag
```

### Fix 2: Add Gradient Clipping + Numerical Stability
Edit `ranking_models.py`:

```python
@staticmethod
def listnet_loss(scores, labels, temp=1.0):
    """ListNet loss - numerically stable for quantized models"""
    # Clamp scores to prevent extreme values
    scores = torch.clamp(scores, min=1e-7, max=1.0 - 1e-7)
    labels = torch.clamp(labels, min=1e-7, max=1.0 - 1e-7)

    # Use log-softmax for numerical stability
    log_y_pred = torch.log_softmax(scores / temp, dim=-1)
    log_y_true = torch.log_softmax(labels / temp, dim=-1)

    # KL divergence in log space
    y_true = torch.exp(log_y_true)
    return torch.sum(y_true * (log_y_true - log_y_pred), dim=-1).mean()
```

### Fix 3: Use BFloat16 Instead of Float16
Edit `ranking_models.py:52`:

```python
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,  # Changed from float16
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)
```

BFloat16 has better numerical range than Float16.

### Fix 4: Lower Learning Rate
Quantized models need lower LR:

```bash
--learning_rate 5e-6  # Instead of 2e-5
```

### Fix 5: Use MSE Loss Instead of ListNet
ListNet is more sensitive to numerical issues. Try MSE:

```bash
--loss_function mse
```

## Recommended Solution
**Combination approach**:

1. **Use BFloat16** (Fix 3)
2. **Add numerical stability** to ListNet (Fix 2)
3. **Enable gradient clipping** in training:

```python
# In train_ranking_model.py
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

4. **Lower learning rate** to 5e-6

## Alternative: Skip OpenLLaMA
If none of the above work, **RoBERTa-base** works perfectly without quantization and trains faster.

## Test Command
```bash
python -c "
import torch
from ranking_models import RankingLosses

# Simulate quantized model output
scores = torch.tensor([0.1, 0.05, 0.02], dtype=torch.float16)
labels = torch.tensor([1.0, 0.5, 0.0])

loss = RankingLosses.listnet_loss(scores, labels)
print(f'Loss: {loss}')
assert not torch.isnan(loss), 'NaN detected!'
"
```
