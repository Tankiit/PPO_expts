#!/usr/bin/env python3
"""
Loader for Graded Delta-NLI ranking dataset
"""
import json
import os
from typing import List, Dict, Optional
import numpy as np


class GradedDeltaNLILoader:
    """
    Loader for graded Delta-NLI dataset with multi-quality explanations
    """

    def __init__(self, data_dir: str = 'data/graded_delta_nli_overlap'):
        """
        Args:
            data_dir: Directory containing graded dataset JSON files
        """
        if not os.path.isabs(data_dir):
            self.data_dir = os.path.join(os.getcwd(), data_dir)
        else:
            self.data_dir = data_dir
        self.dataset = None  # For compatibility with other loaders

    def load_dataset(self):
        """
        Load dataset (for compatibility with training pipeline)
        Returns a dict-like object with train/validation/test splits
        """
        class DatasetDict:
            def __init__(self, data_dir):
                self.data_dir = data_dir
                self._data = {}

            def __getitem__(self, split):
                if split not in self._data:
                    split_file = os.path.join(self.data_dir, f'{split}_graded.json')
                    with open(split_file, 'r') as f:
                        self._data[split] = json.load(f)
                return self._data[split]

        self.dataset = DatasetDict(self.data_dir)
        return self.dataset

    def load_split(self, split: str = 'train') -> List[Dict]:
        """
        Load a specific split

        Args:
            split: 'train', 'validation', or 'test'

        Returns:
            List of ranking examples
        """
        split_file = os.path.join(self.data_dir, f'{split}_graded.json')

        if not os.path.exists(split_file):
            raise FileNotFoundError(f"Graded dataset not found: {split_file}")

        with open(split_file, 'r') as f:
            data = json.load(f)

        print(f"Loaded {split}: {len(data)} examples")
        return data

    def convert_to_ranking_format(self, split: str = 'train') -> List[Dict]:
        """
        Convert to ranking format compatible with training
        (Already in correct format from creation)

        Returns:
            List of ranking examples with 'query', 'explanations', 'scores'
        """
        data = self.load_split(split)

        # Data is already in ranking format from creation
        # Just ensure required fields are present
        ranking_examples = []

        for example in data:
            ranking_examples.append({
                'query': example['query'],
                'explanations': example['explanations'],
                'scores': example['scores'],
                'num_candidates': example['num_candidates'],
                # Optional metadata
                'premise': example.get('premise'),
                'hypothesis': example.get('hypothesis'),
                'gold_label': example.get('gold_label'),
                'quality_levels': example.get('quality_levels', [])
            })

        return ranking_examples

    def create_regression_data(self, ranking_examples: List[Dict]) -> List[Dict]:
        """
        Create regression training data (flattened query-candidate pairs)
        """
        regression_examples = []

        for example in ranking_examples:
            query = example['query']

            for explanation, score in zip(example['explanations'], example['scores']):
                regression_examples.append({
                    'query': query,
                    'explanation': explanation,
                    'score': score,
                    'normalized_score': score  # Already normalized [0, 1]
                })

        return regression_examples

    def get_statistics(self, split: str = 'train') -> Dict:
        """Get dataset statistics"""
        ranking_data = self.convert_to_ranking_format(split)

        all_scores = []
        num_candidates = []
        score_ranges = []

        for example in ranking_data:
            all_scores.extend(example['scores'])
            num_candidates.append(example['num_candidates'])
            score_ranges.append(max(example['scores']) - min(example['scores']))

        return {
            'num_questions': len(ranking_data),
            'total_candidates': sum(num_candidates),
            'avg_candidates_per_question': np.mean(num_candidates),
            'avg_score': np.mean(all_scores),
            'std_score': np.std(all_scores),
            'min_score': min(all_scores),
            'max_score': max(all_scores),
            'avg_score_range': np.mean(score_ranges),
            'unique_scores_per_query': np.mean([len(set(ex['scores'])) for ex in ranking_data])
        }


if __name__ == "__main__":
    # Test the loader
    print("Testing Graded Delta-NLI Loader")
    print("="*80)

    loader = GradedDeltaNLILoader()

    # Load train split
    train_ranking = loader.convert_to_ranking_format('train')

    # Show example
    if train_ranking:
        print("\n" + "="*80)
        print("EXAMPLE RANKING INSTANCE:")
        print("="*80)
        example = train_ranking[0]
        print(f"\nQuery: {example['query'][:100]}...")
        print(f"Gold Label: {example.get('gold_label', 'N/A')}")
        print(f"\nCandidates ({len(example['explanations'])}):")
        for i, (exp, score, level) in enumerate(zip(
            example['explanations'],
            example['scores'],
            example.get('quality_levels', ['?']*len(example['scores']))
        )):
            print(f"\n  [{i+1}] {level.upper()} - Score: {score:.2f}")
            print(f"      {exp[:120]}...")

    # Get statistics
    print("\n" + "="*80)
    print("DATASET STATISTICS:")
    print("="*80)
    stats = loader.get_statistics('train')
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.3f}")
        else:
            print(f"  {key}: {value}")

    print("\nGraded Delta-NLI loader test completed!")
