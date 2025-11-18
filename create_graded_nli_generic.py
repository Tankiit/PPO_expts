#!/usr/bin/env python3
"""
Generic Graded NLI Dataset Creator
Works with ANY NLI dataset (SNLI, MultiNLI, e-SNLI, ANLI, Delta-NLI, etc.)
"""
import os
import json
from typing import List, Dict, Optional
from tqdm import tqdm
import random
import hashlib
from datasets import load_dataset


class GradedNLICreator:
    """
    Generic creator for graded NLI datasets
    Supports any HuggingFace NLI dataset or custom format
    """

    def __init__(self, dataset_name: str, dataset_config: Optional[str] = None):
        """
        Args:
            dataset_name: HuggingFace dataset ID (e.g., 'snli', 'multi_nli', 'anli')
                         or 'delta-nli' for local Delta-NLI
            dataset_config: Optional config (e.g., 'matched' for MultiNLI)
        """
        self.dataset_name = dataset_name
        self.dataset_config = dataset_config
        self.dataset = None

        # Map label IDs to names for different datasets
        self.label_maps = {
            'snli': {0: 'entailment', 1: 'neutral', 2: 'contradiction'},
            'multi_nli': {0: 'entailment', 1: 'neutral', 2: 'contradiction'},
            'anli': {0: 'entailment', 1: 'neutral', 2: 'contradiction'},
            'esnli': {0: 'entailment', 1: 'neutral', 2: 'contradiction'},
            'delta-nli': {'entailment': 'entailment', 'neutral': 'neutral', 'contradiction': 'contradiction'}
        }

    def load_dataset(self):
        """Load dataset from HuggingFace or local"""
        print(f"Loading {self.dataset_name}...")

        if self.dataset_name == 'delta-nli':
            # Use local Delta-NLI loader
            from delta_nli_loader import DeltaNLILoader
            loader = DeltaNLILoader(use_local=True)
            self.dataset = loader.load_dataset()
        else:
            # Load from HuggingFace
            if self.dataset_config:
                self.dataset = load_dataset(self.dataset_name, self.dataset_config)
            else:
                self.dataset = load_dataset(self.dataset_name)

        print(f"✓ Loaded {self.dataset_name}")
        return self.dataset

    def generate_template_explanation(self, premise: str, hypothesis: str,
                                     label: str, quality: str) -> str:
        """
        Generate template-based explanations (fast, no LLM needed)
        Works for any NLI dataset
        """
        templates = {
            'gold': {
                'entailment': f"The premise '{premise}' directly supports the hypothesis '{hypothesis}'. The key evidence is that the premise provides sufficient information to conclude the hypothesis is true.",
                'neutral': f"The premise '{premise}' neither confirms nor denies the hypothesis '{hypothesis}'. Additional information would be needed to determine the truth of the hypothesis.",
                'contradiction': f"The premise '{premise}' contradicts the hypothesis '{hypothesis}'. They present incompatible statements that cannot both be true simultaneously."
            },
            'good': {
                'entailment': f"The premise entails the hypothesis because they convey compatible information.",
                'neutral': f"The premise and hypothesis are neutral - one doesn't confirm or deny the other.",
                'contradiction': f"These statements contradict each other and cannot both be true."
            },
            'fair': {
                'entailment': f"The premise supports the hypothesis.",
                'neutral': f"The statements are unrelated.",
                'contradiction': f"The statements conflict."
            },
            'poor': {
                'entailment': f"This is a contradiction because the premise and hypothesis are different.",  # Wrong!
                'neutral': f"This is an entailment because both mention similar topics.",  # Wrong!
                'contradiction': f"This is neutral because they're both statements.",  # Wrong!
            },
            'nonsense': {
                'entailment': "The quantum mechanics of penguin migration patterns suggest umbrella distribution.",
                'neutral': "Purple elephants dance backwards when triangles sing opera.",
                'contradiction': "Seventeen apples multiplied by Tuesday equals green socks."
            }
        }

        return templates[quality].get(label, templates[quality]['neutral'])

    def heuristic_score_explanation(self, premise: str, hypothesis: str, label: str,
                                    explanation: str, quality_level: str) -> float:
        """
        Smart heuristic scoring with overlapping ranges
        Creates realistic variance and ambiguity
        """
        # Overlapping score ranges (creates realistic ranking challenge)
        base_scores = {
            'gold': (0.70, 1.0),
            'good': (0.50, 0.85),
            'fair': (0.30, 0.70),
            'poor': (0.10, 0.50),
            'nonsense': (0.0, 0.30)
        }

        min_score, max_score = base_scores[quality_level]

        # Deterministic random seed (reproducible)
        seed = int(hashlib.md5(f"{premise}{hypothesis}{explanation}".encode()).hexdigest(), 16) % (2**32)
        rng = random.Random(seed)

        # Start with random base score in range
        score = rng.uniform(min_score, max_score)

        # Adjust based on content quality
        exp_lower = explanation.lower()

        # Bonus: mentions correct label
        if label.lower() in exp_lower:
            score += 0.05

        # Bonus: reasoning keywords
        if any(word in exp_lower for word in ['because', 'therefore', 'implies', 'suggests']):
            score += 0.03

        # Bonus: content overlap
        premise_words = set(premise.lower().split())
        hyp_words = set(hypothesis.lower().split())
        exp_words = set(exp_lower.split())
        overlap = len((premise_words | hyp_words) & exp_words) / max(len(premise_words | hyp_words), 1)
        if overlap > 0.3:
            score += 0.02

        # Penalty: too short for high quality
        if quality_level in ['gold', 'good'] and len(explanation.split()) < 15:
            score -= 0.1

        # Penalty: gibberish in non-nonsense
        gibberish = ['purple', 'elephant', 'penguin', 'umbrella', 'triangle']
        if quality_level != 'nonsense' and any(word in exp_lower for word in gibberish):
            score -= 0.3

        return min(max(score, 0.0), 1.0)

    def create_candidates(self, premise: str, hypothesis: str, label: str) -> List[Dict]:
        """
        Create 5 quality-graded explanation candidates
        """
        candidates = []
        quality_levels = ['gold', 'good', 'fair', 'poor', 'nonsense']

        for level in quality_levels:
            explanation = self.generate_template_explanation(premise, hypothesis, label, level)
            score = self.heuristic_score_explanation(premise, hypothesis, label, explanation, level)

            candidates.append({
                'explanation': explanation,
                'score': score,
                'quality_level': level
            })

        return candidates

    def create_graded_dataset(self, split: str = 'train', max_examples: int = 1000) -> List[Dict]:
        """
        Create graded ranking dataset from NLI dataset

        Args:
            split: 'train', 'validation', or 'test'
            max_examples: Maximum examples to process

        Returns:
            List of ranking examples with graded candidates
        """
        if self.dataset is None:
            self.load_dataset()

        print(f"\n{'='*80}")
        print(f"Creating Graded {self.dataset_name.upper()} ({split})")
        print(f"{'='*80}\n")

        # Get split data (handle MultiNLI's validation_matched)
        if split not in self.dataset:
            if f'{split}_matched' in self.dataset:
                split = f'{split}_matched'  # MultiNLI uses validation_matched
            else:
                split = 'validation' if 'validation' in self.dataset else 'train'

        raw_data = self.dataset[split]

        graded_examples = []

        # Limit examples
        if len(raw_data) > max_examples:
            raw_data = raw_data.select(range(max_examples))

        # Get label map for this dataset
        label_map = self.label_maps.get(self.dataset_name, self.label_maps['snli'])

        for idx, example in enumerate(tqdm(raw_data, desc=f"Processing {split}")):
            # Extract premise, hypothesis, label (handles different dataset formats)
            premise = example.get('premise', example.get('context', ''))
            hypothesis = example.get('hypothesis', example.get('statement', ''))
            label_raw = example.get('label', example.get('gold_label', -1))

            # Convert label to string
            if isinstance(label_raw, int):
                if label_raw == -1:  # Skip invalid labels
                    continue
                label = label_map.get(label_raw, 'neutral')
            else:
                label = label_raw if isinstance(label_raw, str) else 'neutral'

            # Skip if no premise or hypothesis
            if not premise or not hypothesis or premise == '' or hypothesis == '':
                continue

            # Generate graded candidates
            candidates = self.create_candidates(premise, hypothesis, label)

            # Create ranking example
            graded_example = {
                'query_id': f"{self.dataset_name}_{split}_{idx}",
                'query': f"Explain the relationship: Premise: '{premise}' | Hypothesis: '{hypothesis}'",
                'premise': premise,
                'hypothesis': hypothesis,
                'gold_label': label,
                'explanations': [c['explanation'] for c in candidates],
                'scores': [c['score'] for c in candidates],
                'quality_levels': [c['quality_level'] for c in candidates],
                'num_candidates': len(candidates),
                'dataset_source': self.dataset_name
            }

            graded_examples.append(graded_example)

        print(f"\n✓ Created {len(graded_examples)} graded examples")
        self._print_statistics(graded_examples)

        return graded_examples

    def _print_statistics(self, examples: List[Dict]):
        """Print dataset statistics"""
        import numpy as np

        all_scores = []
        score_ranges = []
        violations = 0  # Count examples with quality-order violations

        for ex in examples:
            all_scores.extend(ex['scores'])
            score_ranges.append(max(ex['scores']) - min(ex['scores']))

            # Check if quality order is violated
            scores = ex['scores']
            # Expected: gold >= good >= fair >= poor >= nonsense
            if not (scores[0] >= scores[1] >= scores[2] >= scores[3] >= scores[4]):
                violations += 1

        print(f"\n{'='*80}")
        print("GRADED DATASET STATISTICS")
        print(f"{'='*80}")
        print(f"Dataset: {self.dataset_name}")
        print(f"Examples: {len(examples)}")
        print(f"Candidates per example: 5")
        print(f"\nScore Distribution:")
        print(f"  Mean: {np.mean(all_scores):.3f}")
        print(f"  Std: {np.std(all_scores):.3f}")
        print(f"  Range: [{min(all_scores):.3f}, {max(all_scores):.3f}]")
        print(f"\nScore Variance:")
        print(f"  Mean range per example: {np.mean(score_ranges):.3f}")
        print(f"  Quality-order violations: {violations}/{len(examples)} ({100*violations/len(examples):.1f}%)")
        print(f"  → This creates a realistic ranking challenge!")

    def save_dataset(self, examples: List[Dict], output_path: str):
        """Save graded dataset to JSON"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(examples, f, indent=2)

        print(f"\n✓ Saved to: {output_path}")


def main():
    """Main execution"""
    import argparse

    parser = argparse.ArgumentParser(description="Create graded NLI ranking datasets")
    parser.add_argument('--datasets', type=str, nargs='+',
                       default=['snli', 'multi_nli', 'anli'],
                       help='Datasets to process (snli, multi_nli, anli, delta-nli, esnli)')
    parser.add_argument('--max_train', type=int, default=500,
                       help='Max training examples per dataset')
    parser.add_argument('--max_val', type=int, default=100,
                       help='Max validation examples per dataset')
    parser.add_argument('--max_test', type=int, default=100,
                       help='Max test examples per dataset')
    parser.add_argument('--output_base', type=str, default='data',
                       help='Base output directory')

    args = parser.parse_args()

    print("="*80)
    print("GENERIC GRADED NLI DATASET CREATOR")
    print("="*80)
    print(f"\nCreating graded datasets for: {', '.join(args.datasets)}")
    print(f"Strategy: Template-based explanations + overlapping heuristic scores")
    print(f"Quality levels: gold, good, fair, poor, nonsense")
    print(f"Score ranges: Overlapping to create ambiguity\n")

    for dataset_name in args.datasets:
        try:
            print(f"\n{'='*80}")
            print(f"PROCESSING: {dataset_name.upper()}")
            print(f"{'='*80}")

            # Handle dataset configs
            dataset_config = None
            if dataset_name == 'anli':
                # ANLI has rounds, use r1 for now
                continue  # Skip ANLI for now (complex structure)

            # Create graded dataset
            creator = GradedNLICreator(dataset_name, dataset_config)

            # Process splits
            output_dir = os.path.join(args.output_base, f'graded_{dataset_name}_overlap')

            for split, max_ex in [('train', args.max_train),
                                 ('validation', args.max_val),
                                 ('test', args.max_test)]:
                try:
                    graded = creator.create_graded_dataset(split=split, max_examples=max_ex)

                    # Save
                    output_path = os.path.join(output_dir, f'{split}_graded.json')
                    creator.save_dataset(graded, output_path)

                    # Show example
                    if graded:
                        print(f"\n{'='*60}")
                        print(f"EXAMPLE FROM {split.upper()}")
                        print(f"{'='*60}")
                        ex = graded[0]
                        print(f"Premise: {ex['premise'][:80]}...")
                        print(f"Hypothesis: {ex['hypothesis'][:80]}...")
                        print(f"Gold Label: {ex['gold_label']}")
                        print(f"\nGraded Candidates:")
                        for i, (level, score) in enumerate(zip(ex['quality_levels'], ex['scores'])):
                            print(f"  [{i+1}] {level.upper()}: {score:.3f}")

                except Exception as e:
                    print(f"Error processing {split}: {e}")
                    continue

            print(f"\nCompleted {dataset_name}")

        except Exception as e:
            print(f"\nFailed to process {dataset_name}: {e}")
            continue

    print("\n" + "="*80)
    print("GRADED NLI DATASETS CREATED!")
    print("="*80)
    print("\nDatasets available for training:")
    print("  • graded_snli_overlap")
    print("  • graded_multi_nli_overlap")
    print("  • graded_delta_nli_overlap (already created)")
    print("\nAll datasets use overlapping score ranges for realistic ranking!")


if __name__ == "__main__":
    main()
