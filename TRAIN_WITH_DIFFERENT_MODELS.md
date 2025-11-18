# Training Ranking Models with Different LLMs

This guide shows how to train ranking reward models using various base models including BERT, RoBERTa, Mistral, and Llama.

## Supported Models

The training framework automatically detects and handles:

### Encoder Models (Fast, CPU-friendly)
- ✅ **BERT variants**: `bert-base-uncased`, `bert-large-uncased`
- ✅ **RoBERTa**: `roberta-base`, `roberta-large`
- ✅ **DeBERTa**: `microsoft/deberta-v3-base`, `microsoft/deberta-v3-large`
- ✅ **ALBERT**: `albert-base-v2`, `albert-large-v2`

### Decoder Models (Require GPU + Quantization)
- ✅ **Mistral**: `mistralai/Mistral-7B-v0.1`, `mistralai/Mistral-7B-Instruct-v0.2`
- ✅ **Llama 2**: `meta-llama/Llama-2-7b-hf`, `meta-llama/Llama-2-13b-hf`
- ✅ **Llama 3**: `meta-llama/Meta-Llama-3-8B`, `meta-llama/Meta-Llama-3-70B`
- ✅ **Phi**: `microsoft/phi-2`, `microsoft/phi-3-mini`
- ✅ **Mixtral**: `mistralai/Mixtral-8x7B-v0.1`

## Training Examples

### 1. BERT (Baseline - Fast Training)

```bash
python train_all_datasets.py \
    --datasets delta_nli winowhy \
    --base_model bert-base-uncased \
    --batch_size 16 \
    --num_epochs 50 \
    --learning_rate 2e-5 \
    --loss_function listnet \
    --output_dir models/bert_ranking
```

**Characteristics:**
- Fast training (~22 it/s on GPU)
- Low memory usage (~1GB VRAM)
- Good baseline performance
- Works on CPU

---

### 2. RoBERTa (Better Performance)

```bash
python train_all_datasets.py \
    --datasets delta_nli winowhy \
    --base_model roberta-base \
    --batch_size 16 \
    --num_epochs 50 \
    --learning_rate 2e-5 \
    --loss_function listnet \
    --use_cuda \
    --output_dir models/roberta_ranking
```

**Characteristics:**
- Better performance than BERT
- Similar speed and memory
- Pre-trained on more data

---

### 3. Mistral-7B (Large Decoder Model)

```bash
python train_all_datasets.py \
    --datasets delta_nli winowhy \
    --base_model mistralai/Mistral-7B-v0.1 \
    --batch_size 4 \
    --num_epochs 50 \
    --learning_rate 1e-5 \
    --loss_function listnet \
    --use_cuda \
    --use_quantization \
    --output_dir models/mistral_ranking
```

**Characteristics:**
- 4-bit quantization (NF4)
- ~12-16GB VRAM required
- Slower training (~5-8 it/s)
- Potentially better understanding
- Requires HuggingFace token

**Setup:**
```bash
# Login to HuggingFace
huggingface-cli login

# Install bitsandbytes for quantization
pip install bitsandbytes accelerate
```

---

### 4. Llama 2-7B (Meta's Model)

```bash
python train_all_datasets.py \
    --datasets delta_nli winowhy \
    --base_model meta-llama/Llama-2-7b-hf \
    --batch_size 4 \
    --num_epochs 50 \
    --learning_rate 1e-5 \
    --loss_function listnet \
    --use_cuda \
    --use_quantization \
    --output_dir models/llama2_ranking
```

**Characteristics:**
- 4-bit quantization (NF4)
- ~12-16GB VRAM required
- Requires model access approval from Meta
- Strong base model

**Setup:**
```bash
# 1. Request access at: https://huggingface.co/meta-llama/Llama-2-7b-hf
# 2. Login to HuggingFace
huggingface-cli login

# 3. Install dependencies
pip install bitsandbytes accelerate
```

---

### 5. DeBERTa-v3 (State-of-the-art Encoder)

```bash
python train_all_datasets.py \
    --datasets delta_nli winowhy \
    --base_model microsoft/deberta-v3-base \
    --batch_size 12 \
    --num_epochs 50 \
    --learning_rate 2e-5 \
    --loss_function listnet \
    --use_cuda \
    --output_dir models/deberta_ranking
```

**Characteristics:**
- Best encoder-only performance
- Moderate speed (~15 it/s)
- ~4GB VRAM
- No quantization needed

---

## Model Comparison

| Model | Type | VRAM | Speed | Quantization | Setup |
|-------|------|------|-------|--------------|-------|
| BERT-base | Encoder | ~1GB | Fast (22 it/s) | No | Easy |
| RoBERTa-base | Encoder | ~1GB | Fast (20 it/s) | No | Easy |
| DeBERTa-v3 | Encoder | ~4GB | Medium (15 it/s) | No | Easy |
| Mistral-7B | Decoder | ~14GB | Slow (6 it/s) | 4-bit | Requires HF token |
| Llama-2-7B | Decoder | ~14GB | Slow (6 it/s) | 4-bit | Requires approval |
| Llama-3-8B | Decoder | ~16GB | Slow (5 it/s) | 4-bit | Requires approval |

---

## Advanced Configuration

### Custom Loss Functions

```bash
# ListNet (default - good for ranking)
--loss_function listnet

# RankNet (pairwise ranking)
--loss_function ranknet

# ApproxNDCG (directly optimizes NDCG)
--loss_function approxndcg

# MSE (simple regression)
--loss_function mse
```

### Batch Size Recommendations

- **BERT/RoBERTa**: 16-32
- **DeBERTa**: 8-16
- **Mistral-7B (quantized)**: 2-4
- **Llama-7B (quantized)**: 2-4
- **Larger models**: 1-2

### Memory Optimization

```bash
# Gradient accumulation for effective larger batch size
python train_all_datasets.py \
    --base_model mistralai/Mistral-7B-v0.1 \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \  # Effective batch = 2 * 8 = 16
    --use_cuda \
    --use_quantization
```

---

## Monitoring Training

### View logs in real-time
```bash
tail -f training_log_*.txt
```

### Check GPU usage
```bash
watch -n 1 nvidia-smi
```

### View process status
```bash
ps aux | grep train_all_datasets
```

---

## Expected Performance

### Delta-NLI Dataset
- Train examples: 10,000
- Val examples: 1,785
- Typical NDCG@5: 0.65-0.75 (after 50 epochs)

### Winowhy Dataset
- Train examples: varies
- Typical NDCG@5: 0.60-0.70 (after 50 epochs)

---

## Troubleshooting

### Out of Memory
```bash
# Reduce batch size
--batch_size 2

# Enable quantization
--use_quantization

# Use gradient accumulation
--gradient_accumulation_steps 4
```

### Model Not Found
```bash
# Login to HuggingFace
huggingface-cli login

# Request access to gated models (Llama)
# Visit: https://huggingface.co/meta-llama
```

### Slow Training
```bash
# Use smaller model
--base_model bert-base-uncased

# Or reduce validation frequency
--val_frequency 5  # Validate every 5 epochs
```

---

## Best Practices

1. **Start with BERT** for quick experiments
2. **Use RoBERTa or DeBERTa** for better performance
3. **Try Mistral/Llama** if you need stronger language understanding
4. **Always use quantization** for 7B+ models
5. **Monitor NDCG@5** as the primary metric
6. **Use ListNet or ApproxNDCG** loss for ranking tasks

---

## Example: Full Training Pipeline

```bash
# 1. Train with BERT (baseline)
python train_all_datasets.py \
    --datasets delta_nli winowhy \
    --base_model bert-base-uncased \
    --batch_size 16 \
    --num_epochs 50 \
    --output_dir models/bert_baseline

# 2. Train with DeBERTa (better encoder)
python train_all_datasets.py \
    --datasets delta_nli winowhy \
    --base_model microsoft/deberta-v3-base \
    --batch_size 12 \
    --num_epochs 50 \
    --use_cuda \
    --output_dir models/deberta_v3

# 3. Train with Mistral (large decoder)
python train_all_datasets.py \
    --datasets delta_nli winowhy \
    --base_model mistralai/Mistral-7B-v0.1 \
    --batch_size 4 \
    --num_epochs 50 \
    --use_cuda \
    --use_quantization \
    --output_dir models/mistral_7b

# 4. Compare results
python compare_models.py \
    --models models/bert_baseline models/deberta_v3 models/mistral_7b
```

---

## Questions?

- Check training logs: `training_log_*.txt`
- View model outputs: `models/*/training_metrics.json`
- Monitor with: `tensorboard --logdir models/`
