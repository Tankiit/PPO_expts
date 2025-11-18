#!/usr/bin/env python3
"""
Check validation data to understand perfect NDCG scores
"""
import sys
from delta_nli_loader import DeltaNLILoader
import numpy as np

# Load dataset
loader = DeltaNLILoader(use_local=True)
dataset = loader.load_dataset()
val_ranking = loader.convert_to_ranking_format('validation')

print(f"Validation examples: {len(val_ranking)}")
print("="*80)

# Check first few examples
for i, example in enumerate(val_ranking[:5]):
    print(f"\nExample {i+1}:")
    print(f"  Query: {example['query'][:80]}...")
    print(f"  Num explanations: {len(example['explanations'])}")
    print(f"  Scores: {example['scores']}")
    print(f"  Score range: [{min(example['scores']):.3f}, {max(example['scores']):.3f}]")
    print(f"  Unique scores: {len(set(example['scores']))}")
    print(f"  Explanations:")
    for j, (exp, score) in enumerate(zip(example['explanations'], example['scores'])):
        print(f"    [{j}] Score={score:.3f}: {exp[:60]}...")

print("\n" + "="*80)
print("STATISTICS:")
print("="*80)

# Calculate statistics
num_explanations_per_example = [len(ex['explanations']) for ex in val_ranking]
unique_scores_per_example = [len(set(ex['scores'])) for ex in val_ranking]
score_ranges = [max(ex['scores']) - min(ex['scores']) for ex in val_ranking]

print(f"\nExplanations per example:")
print(f"  Mean: {np.mean(num_explanations_per_example):.2f}")
print(f"  Min: {min(num_explanations_per_example)}")
print(f"  Max: {max(num_explanations_per_example)}")

print(f"\nUnique scores per example:")
print(f"  Mean: {np.mean(unique_scores_per_example):.2f}")
print(f"  Min: {min(unique_scores_per_example)}")
print(f"  Max: {max(unique_scores_per_example)}")

print(f"\nScore range per example:")
print(f"  Mean: {np.mean(score_ranges):.4f}")
print(f"  Min: {min(score_ranges):.4f}")
print(f"  Max: {max(score_ranges):.4f}")

# Check how many examples have only 2 unique scores
binary_examples = sum(1 for ex in val_ranking if len(set(ex['scores'])) == 2)
print(f"\nExamples with only 2 unique scores: {binary_examples}/{len(val_ranking)} ({binary_examples/len(val_ranking)*100:.1f}%)")

# Check how many have all same scores
same_score_examples = sum(1 for ex in val_ranking if len(set(ex['scores'])) == 1)
print(f"Examples with all same scores: {same_score_examples}/{len(val_ranking)}")

# Check if the task is trivial (just pick the highest score)
print("\n" + "="*80)
print("NDCG ANALYSIS:")
print("="*80)

# If we just rank by gold scores, what's the NDCG?
from sklearn.metrics import ndcg_score

ndcg_scores = []
for example in val_ranking[:50]:  # Sample first 50
    gold = example['scores']
    if len(set(gold)) > 1:  # Only if there's variation
        # Perfect ranking would be to predict the gold scores
        ndcg = ndcg_score([gold], [gold], k=5)
        ndcg_scores.append(ndcg)
        if ndcg < 1.0:
            print(f"NDCG of gold vs gold is {ndcg:.4f} (not 1.0!)")
            print(f"   Gold scores: {gold}")

if ndcg_scores:
    print(f"\nNDCG@5 when predicting gold scores exactly: {np.mean(ndcg_scores):.4f}")
    print(f"  (Should be 1.0 for all examples)")

# Check a specific case
print("\n" + "="*80)
print("DETAILED EXAMPLE:")
print("="*80)
example = val_ranking[0]
print(f"Query: {example['query'][:100]}")
print(f"\nExplanations and their gold scores:")
for i, (exp, score) in enumerate(zip(example['explanations'], example['scores'])):
    print(f"  [{i}] {score:.3f}: {exp[:80]}...")

print(f"\nIf model predicted gold scores exactly:")
gold = example['scores']
try:
    ndcg = ndcg_score([gold], [gold], k=5)
    print(f"  NDCG@5 = {ndcg:.6f}")
except Exception as e:
    print(f"  Error calculating NDCG: {e}")
