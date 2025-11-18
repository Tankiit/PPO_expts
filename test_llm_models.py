#!/usr/bin/env python3
"""
Test script to verify training works with Mistral and Llama models
"""

import torch
from ranking_models import RankingRewardModel

# Test models
TEST_MODELS = [
    "bert-base-uncased",  # Baseline encoder model
    "mistralai/Mistral-7B-v0.1",  # Mistral 7B
    "meta-llama/Llama-2-7b-hf",  # Llama 2 7B
    "microsoft/phi-2",  # Smaller decoder model for testing
]

def test_model_initialization(model_name: str, use_quantization: bool = False):
    """Test if a model can be initialized"""
    print(f"\n{'='*80}")
    print(f"Testing: {model_name}")
    print(f"Quantization: {use_quantization}")
    print(f"{'='*80}")

    try:
        model = RankingRewardModel(
            base_model=model_name,
            output_mode="regression",
            dropout=0.1,
            use_quantization=use_quantization,
            trust_remote_code=True
        )

        print(f"Model initialized successfully!")
        print(f"   Model type: {model.model_type}")
        print(f"   Hidden size: {model.encoder.config.hidden_size}")
        print(f"   Tokenizer vocab size: {len(model.tokenizer)}")
        print(f"   Pad token: {model.tokenizer.pad_token}")

        # Test forward pass
        test_input = model.tokenizer(
            "Test query [SEP] Test explanation",
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=128
        )

        if torch.cuda.is_available() and not use_quantization:
            model = model.cuda()
            test_input = {k: v.cuda() for k, v in test_input.items()}

        with torch.no_grad():
            output = model(
                input_ids=test_input['input_ids'],
                attention_mask=test_input['attention_mask']
            )

        print(f"   Forward pass successful! Output shape: {output.shape}")
        print(f"   Sample score: {output.item():.4f}")

        return True

    except Exception as e:
        print(f"Model initialization failed: {e}")
        return False

def main():
    print("="*80)
    print("MODEL COMPATIBILITY TEST")
    print("="*80)

    results = {}

    # Test encoder model (BERT)
    print("\nTesting encoder models (BERT-style)...")
    results['bert-base-uncased'] = test_model_initialization("bert-base-uncased")

    # Test decoder models with quantization if CUDA available
    if torch.cuda.is_available():
        print("\nTesting decoder models (Llama/Mistral-style) with quantization...")

        # Test Phi-2 (smaller, faster to download)
        print("\n📦 Testing with microsoft/phi-2 (2.7B params)...")
        results['phi-2'] = test_model_initialization(
            "microsoft/phi-2",
            use_quantization=True
        )

        # Uncomment to test Mistral/Llama (requires model access)
        # print("\n📦 Testing with Mistral-7B (requires HF token)...")
        # results['mistral-7b'] = test_model_initialization(
        #     "mistralai/Mistral-7B-v0.1",
        #     use_quantization=True
        # )

        # print("\n📦 Testing with Llama-2-7B (requires HF token & approval)...")
        # results['llama-2-7b'] = test_model_initialization(
        #     "meta-llama/Llama-2-7b-hf",
        #     use_quantization=True
        # )
    else:
        print("\nCUDA not available - skipping large model tests")
        print("   (Mistral/Llama models require GPU with quantization)")

    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    for model, success in results.items():
        status = "PASSED" if success else "FAILED"
        print(f"{status} - {model}")

    print("\n" + "="*80)
    print("HOW TO TRAIN WITH DIFFERENT MODELS:")
    print("="*80)
    print("""
    # BERT (encoder model - fast, no GPU required)
    python train_all_datasets.py \\
        --datasets delta_nli winowhy \\
        --base_model bert-base-uncased \\
        --batch_size 16

    # RoBERTa (encoder model - better performance)
    python train_all_datasets.py \\
        --datasets delta_nli winowhy \\
        --base_model roberta-base \\
        --batch_size 16

    # Mistral-7B (decoder model - requires GPU + quantization)
    python train_all_datasets.py \\
        --datasets delta_nli winowhy \\
        --base_model mistralai/Mistral-7B-v0.1 \\
        --use_cuda \\
        --use_quantization \\
        --batch_size 4

    # Llama-2-7B (decoder model - requires GPU + quantization + HF approval)
    python train_all_datasets.py \\
        --datasets delta_nli winowhy \\
        --base_model meta-llama/Llama-2-7b-hf \\
        --use_cuda \\
        --use_quantization \\
        --batch_size 4

    # Phi-2 (smaller decoder model - 2.7B params)
    python train_all_datasets.py \\
        --datasets delta_nli winowhy \\
        --base_model microsoft/phi-2 \\
        --use_cuda \\
        --use_quantization \\
        --batch_size 8
    """)

if __name__ == "__main__":
    main()
