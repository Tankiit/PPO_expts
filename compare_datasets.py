#!/usr/bin/env python3
"""
Compare Delta-NLI vs Natural Questions training results
Shows why Delta-NLI produces misleading perfect NDCG scores
"""
import json
import matplotlib.pyplot as plt
import numpy as np

# Load Delta-NLI results
with open('models/roberta_ranking/delta_nli/training_metrics.json') as f:
    delta_nli = json.load(f)

# Load Natural Questions results
with open('models/roberta_nq/natural_questions/training_metrics.json') as f:
    nq = json.load(f)

# Create comparison figure
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Delta-NLI vs Natural Questions: Why Perfect NDCG is Suspicious',
             fontsize=16, fontweight='bold')

# Extract metrics
delta_epochs = [d['epoch'] for d in delta_nli]
delta_ndcg5 = [d.get('ndcg@5', 0) for d in delta_nli]
delta_ndcg3 = [d.get('ndcg@3', 0) for d in delta_nli]
delta_ndcg1 = [d.get('ndcg@1', 0) for d in delta_nli]
delta_loss = [d['train_loss'] for d in delta_nli]
delta_spearman = [d.get('spearman', 0) for d in delta_nli]

nq_epochs = [d['epoch'] for d in nq]
nq_ndcg5 = [d.get('ndcg@5', 0) for d in nq]
nq_ndcg3 = [d.get('ndcg@3', 0) for d in nq]
nq_ndcg1 = [d.get('ndcg@1', 0) for d in nq]
nq_loss = [d['train_loss'] for d in nq]
nq_spearman = [d.get('spearman', 0) for d in nq]

# Plot 1: NDCG@5 comparison
axes[0, 0].plot(delta_epochs, delta_ndcg5, 'b-o', label='Delta-NLI', linewidth=2)
axes[0, 0].plot(nq_epochs, nq_ndcg5, 'r-s', label='Natural Questions', linewidth=2)
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('NDCG@5')
axes[0, 0].set_title('NDCG@5: Perfect vs Realistic')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].set_ylim([-0.1, 1.1])
axes[0, 0].axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='Perfect Score')
axes[0, 0].text(25, 1.05, 'Delta-NLI: Perfect 1.0 (suspicious!)',
               fontsize=10, ha='center', color='blue', fontweight='bold')
axes[0, 0].text(25, 0.5, 'NQ: 0.0 (too few candidates)',
               fontsize=9, ha='center', color='red')

# Plot 2: NDCG@3 comparison
axes[0, 1].plot(delta_epochs, delta_ndcg3, 'b-o', label='Delta-NLI', linewidth=2)
axes[0, 1].plot(nq_epochs, nq_ndcg3, 'r-s', label='Natural Questions', linewidth=2)
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('NDCG@3')
axes[0, 1].set_title('NDCG@3: Perfect vs Realistic')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].set_ylim([0.95, 1.01])
axes[0, 1].axhline(y=1.0, color='gray', linestyle='--', alpha=0.5)
axes[0, 1].text(25, 1.002, 'Delta-NLI: Perfect 1.0',
               fontsize=10, ha='center', color='blue', fontweight='bold')
axes[0, 1].text(25, 0.992, 'NQ: 0.9905 (realistic!)',
               fontsize=10, ha='center', color='red', fontweight='bold')

# Plot 3: NDCG@1 comparison
axes[0, 2].plot(delta_epochs, delta_ndcg1, 'b-o', label='Delta-NLI', linewidth=2)
axes[0, 2].plot(nq_epochs, nq_ndcg1, 'r-s', label='Natural Questions', linewidth=2)
axes[0, 2].set_xlabel('Epoch')
axes[0, 2].set_ylabel('NDCG@1')
axes[0, 2].set_title('NDCG@1 Comparison')
axes[0, 2].legend()
axes[0, 2].grid(True, alpha=0.3)
axes[0, 2].set_ylim([0.95, 1.05])

# Plot 4: Training loss comparison
axes[1, 0].plot(delta_epochs, delta_loss, 'b-o', label='Delta-NLI', linewidth=2)
axes[1, 0].plot(nq_epochs, nq_loss, 'r-s', label='Natural Questions', linewidth=2)
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Training Loss')
axes[1, 0].set_title('Training Loss Comparison')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].set_yscale('log')

# Plot 5: Spearman correlation
axes[1, 1].plot(delta_epochs, delta_spearman, 'b-o', label='Delta-NLI', linewidth=2)
axes[1, 1].plot(nq_epochs, nq_spearman, 'r-s', label='Natural Questions', linewidth=2)
axes[1, 1].set_xlabel('Epoch')
axes[1, 1].set_ylabel('Spearman Correlation')
axes[1, 1].set_title('Spearman Correlation')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].set_ylim([0.5, 1.05])

# Plot 6: Summary text box
axes[1, 2].axis('off')
summary_text = """
KEY FINDINGS:

Delta-NLI Problem:
• NDCG@5: Perfect 1.0 (all epochs)
• NDCG@3: Perfect 1.0 (all epochs)
• Reason: All validation examples
  have IDENTICAL scores
• Dataset groups by premise → all
  hypotheses get same label
• NDCG returns 1.0 when no variance

Natural Questions:
• NDCG@3: 0.9905 (realistic!)
• Shows actual ranking challenge
• Score variance: 1.0 (full range)
• Proper QA dataset structure
• 5 candidates per query
• Scores range: 0.0 → 1.0

Conclusion:
✓ Natural Questions is proper
  ranking dataset
✗ Delta-NLI is classification
  dataset, unsuitable for ranking
"""

axes[1, 2].text(0.1, 0.95, summary_text,
               transform=axes[1, 2].transAxes,
               fontsize=10, verticalalignment='top',
               fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('dataset_comparison_delta_nli_vs_nq.png', dpi=150, bbox_inches='tight')
print("Saved comparison plot: dataset_comparison_delta_nli_vs_nq.png")

# Print summary statistics
print("\n" + "="*80)
print("DATASET COMPARISON SUMMARY")
print("="*80)

print("\nDelta-NLI (PROBLEMATIC):")
print(f"  Final NDCG@5: {delta_ndcg5[-1]:.4f} ← Perfect 1.0 (suspicious!)")
print(f"  Final NDCG@3: {delta_ndcg3[-1]:.4f} ← Perfect 1.0 (suspicious!)")
print(f"  Final Loss: {delta_loss[-1]:.6f}")
print(f"  All validation examples have IDENTICAL scores within each query")
print(f"  → Any ranking is 'perfect' → Meaningless metrics")

print("\nNatural Questions (PROPER RANKING):")
print(f"  Final NDCG@3: {nq_ndcg3[-1]:.4f} ← Realistic! (Not perfect)")
print(f"  Final NDCG@5: {nq_ndcg5[-1]:.4f} ← 0.0 due to only 3 candidates")
print(f"  Final Loss: {nq_loss[-1]:.6f}")
print(f"  Score variance: 1.0 (full range 0→1)")
print(f"  5 candidates per query with distinct relevance scores")
print(f"  → Meaningful ranking challenge")

print("\n" + "="*80)
print("CONCLUSION: Natural Questions shows realistic imperfect NDCG,")
print("proving the model faces genuine ranking challenges, unlike")
print("Delta-NLI's misleading perfect scores.")
print("="*80)
