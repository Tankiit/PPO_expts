"""
CodeXGLUE Dataset Loader
Code explanation and understanding tasks from Microsoft's CodeXGLUE benchmark
"""
import json
import random
from typing import List, Dict, Any, Tuple
from datasets import load_dataset, Dataset


def load_codexglue_data(split_ratios: Dict[str, float] = None, max_examples: int = 5000) -> Dict[str, List[Dict]]:
    """
    Load CodeXGLUE dataset and convert to ranking format for code explanation tasks

    Args:
        split_ratios: Optional custom split ratios
        max_examples: Maximum number of examples to load (for memory management)

    Returns:
        Dictionary containing train, val, test splits in ranking format
    """
    if split_ratios is None:
        split_ratios = {'train': 0.8, 'val': 0.1, 'test': 0.1}

    print("Loading CodeXGLUE dataset...")
    try:
        # Try to load CodeXGLUE code-to-text dataset
        dataset = load_dataset("code_x_glue_ct_code_to_text", "python")
        print(f"Loaded CodeXGLUE code-to-text dataset")
    except Exception as e:
        print(f"Failed to load from HuggingFace: {e}")
        print("Generating simulated CodeXGLUE-style examples...")
        dataset = generate_simulated_codexglue_data(max_examples)

    def generate_simulated_codexglue_data(num_examples: int) -> Dict[str, List[Dict]]:
        """Generate simulated CodeXGLUE-style examples for testing"""
        examples = []

        # Sample code snippets
        code_snippets = [
            {
                'code': '''def fibonacci(n):
    """Calculate the nth Fibonacci number."""
    if n <= 1:
        return n
    else:
        return fibonacci(n-1) + fibonacci(n-2)''',
                'language': 'python'
            },
            {
                'code': '''def quicksort(arr):
    """Sort array using quicksort algorithm."""
    if len(arr) <= 1:
        return arr
    pivot = arr[len(arr) // 2]
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    return quicksort(left) + middle + quicksort(right)''',
                'language': 'python'
            },
            {
                'code': '''class BinarySearchTree:
    """Binary search tree implementation."""
    def __init__(self):
        self.root = None

    def insert(self, value):
        if self.root is None:
            self.root = Node(value)
        else:
            self._insert_recursive(self.root, value)''',
                'language': 'python'
            },
            {
                'code': '''def find_largest_prime(n):
    """Find the largest prime number less than or equal to n."""
    def is_prime(num):
        if num < 2:
            return False
        for i in range(2, int(num ** 0.5) + 1):
            if num % i == 0:
                return False
        return True

    for num in range(n, 1, -1):
        if is_prime(num):
            return num
    return None''',
                'language': 'python'
            },
            {
                'code': '''def calculate_similarity(text1, text2):
    """Calculate similarity between two texts using cosine similarity."""
    import math
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())

    intersection = words1.intersection(words2)
    union = words1.union(words2)

    if not union:
        return 0.0

    return len(intersection) / len(union)''',
                'language': 'python'
            },
            {
                'code': '''def merge_sort(arr):
    """Sort array using merge sort algorithm."""
    if len(arr) <= 1:
        return arr

    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])

    return merge(left, right)

def merge(left, right):
    result = []
    i = j = 0

    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1

    result.extend(left[i:])
    result.extend(right[j:])
    return result''',
                'language': 'python'
            }
        ]

        for i in range(num_examples):
            code_info = random.choice(code_snippets)
            code = code_info['code']
            language = code_info['language']

            # Generate different quality explanations
            explanations = generate_code_explanations(code, language)
            scores = [0.95, 0.75, 0.5, 0.25]  # Quality scores

            # Shuffle while keeping score alignment
            paired = list(zip(explanations, scores))
            random.shuffle(paired)
            explanations, scores = zip(*paired)

            example = {
                'code': code,
                'language': language,
                'func_name': extract_function_name(code),
                'explanations': explanations,
                'scores': scores
            }
            examples.append(example)

        return {'train': examples}

    def extract_function_name(code: str) -> str:
        """Extract function name from code"""
        import re
        match = re.search(r'def\s+(\w+)', code)
        if match:
            return match.group(1)
        match = re.search(r'class\s+(\w+)', code)
        if match:
            return match.group(1)
        return "unnamed"

    def generate_code_explanations(code: str, language: str) -> List[str]:
        """Generate different quality code explanations"""

        # High-quality: Comprehensive explanation with examples
        high_quality = (
            f"This {language} code implements an important algorithm. "
            f"The main function takes input parameters and returns computed results. "
            f"Key features include proper error handling, efficient time complexity, "
            f"and clear documentation. The code follows best practices with descriptive "
            f"variable names and modular design. For example, if you pass [3,1,4,1,5] to this function, "
            f"it would return [1,1,3,4,5]."
        )

        # Medium-high quality: Good explanation without examples
        medium_high_quality = (
            f"This is a {language} implementation of a standard algorithm. "
            f"The function processes input data step by step and returns the result. "
            f"It uses common programming patterns and handles edge cases appropriately. "
            f"The code is well-structured and follows standard conventions."
        )

        # Medium quality: Basic explanation
        medium_quality = (
            f"This {language} code defines a function that processes data. "
            f"It takes some inputs and produces outputs using basic programming constructs. "
            f"The implementation follows typical patterns for this type of problem."
        )

        # Low quality: Minimal explanation
        low_quality = (
            f"This is code in {language}. It defines a function that does something with parameters."
        )

        return [high_quality, medium_high_quality, medium_quality, low_quality]

    def extract_code_explanation_data(example: Dict) -> Tuple[str, List[str], List[float]]:
        """Extract code and explanations with quality scores"""
        code = example.get('code', '')
        explanations = example.get('explanations', [])
        scores = example.get('scores', [0.5, 0.5, 0.5, 0.5])

        return code, explanations, scores

    def calculate_code_explanation_score(explanation: str, code: str) -> float:
        """
        Calculate quality score for code explanation
        """
        score = 0.3  # Base score

        # Check for technical accuracy indicators
        technical_terms = ['algorithm', 'function', 'parameter', 'return', 'implement', 'complexity']
        for term in technical_terms:
            if term.lower() in explanation.lower():
                score += 0.1

        # Check for examples
        example_indicators = ['for example', 'e.g.', 'if you pass', 'example']
        for indicator in example_indicators:
            if indicator.lower() in explanation.lower():
                score += 0.1

        # Check for explanation of purpose
        purpose_indicators = ['purpose', 'what it does', 'used to', 'implements']
        for indicator in purpose_indicators:
            if indicator.lower() in explanation.lower():
                score += 0.1

        # Length heuristic (good explanations are comprehensive)
        word_count = len(explanation.split())
        if word_count > 30:
            score += 0.1
        elif word_count > 60:
            score += 0.1

        return max(0.1, min(0.95, score))

    def convert_to_ranking_format(data_split: List[Dict]) -> List[Dict]:
        """Convert CodeXGLUE data to ranking format"""
        ranking_examples = []

        for i, example in enumerate(data_split):
            if i >= max_examples:
                break

            code, explanations, scores = extract_code_explanation_data(example)

            if not code or not explanations:
                continue

            # Calculate additional quality scores if not provided
            if not scores or len(scores) != len(explanations):
                scores = [calculate_code_explanation_score(exp, code) for exp in explanations]

            # Ensure we have at least 2 candidates
            if len(explanations) < 2:
                continue

            ranking_example = {
                'query': f"Explain what this code does:\n\n{code}",
                'explanations': explanations,
                'scores': scores,
                'num_candidates': len(explanations),
                'dataset': 'codexglue',
                'code_id': i,
                'language': example.get('language', 'unknown'),
                'function_name': example.get('func_name', 'unknown')
            }
            ranking_examples.append(ranking_example)

        return ranking_examples

    # Process the data
    if isinstance(dataset, dict) and 'train' in dataset:
        train_data_raw = dataset['train']

        # Limit examples for memory management
        if len(train_data_raw) > max_examples:
            print(f"Limiting to {max_examples} examples for memory management")
            train_data_raw = train_data_raw[:max_examples]

        # Create splits
        total_size = len(train_data_raw)
        train_size = int(split_ratios['train'] * total_size)
        val_size = int(split_ratios['val'] * total_size)

        # Shuffle and split
        shuffled_data = list(train_data_raw)
        random.shuffle(shuffled_data)

        train_split = shuffled_data[:train_size]
        val_split = shuffled_data[train_size:train_size + val_size]
        test_split = shuffled_data[train_size + val_size:]

        # Convert to ranking format
        train_data = convert_to_ranking_format(train_split)
        val_data = convert_to_ranking_format(val_split)
        test_data = convert_to_ranking_format(test_split)

    else:
        # Fallback for other dataset formats
        train_data = convert_to_ranking_format(dataset)
        val_data = []
        test_data = []

    print(f"CodeXGLUE data converted to ranking format:")
    print(f"  Train: {len(train_data)} examples")
    print(f"  Val: {len(val_data)} examples")
    print(f"  Test: {len(test_data)} examples")

    return {
        'train': train_data,
        'val': val_data,
        'test': test_data
    }


def create_regression_data(ranking_examples: List[Dict]) -> List[Dict]:
    """Convert ranking format to regression format for training"""
    regression_examples = []

    for example in ranking_examples:
        query = example['query']
        for exp, score in zip(example['explanations'], example['scores']):
            regression_examples.append({
                'query': query,
                'explanation': exp,
                'score': score,
                'normalized_score': score,  # Already in [0,1]
                'dataset': example.get('dataset', 'codexglue'),
                'code_id': example.get('code_id', -1),
                'language': example.get('language', 'unknown'),
                'function_name': example.get('function_name', 'unknown')
            })

    return regression_examples


def analyze_code_explanation_quality(data: Dict[str, List[Dict]]) -> Dict[str, Any]:
    """Analyze code explanation quality patterns"""
    stats = {}
    language_counts = {}

    for split_name, split_data in data.items():
        if not split_data:
            continue

        # Score distribution
        scores = [item['score'] for example in split_data for item in create_regression_data([example])]

        # Language distribution
        for example in split_data:
            lang = example.get('language', 'unknown')
            language_counts[lang] = language_counts.get(lang, 0) + 1

        # Explanation length analysis
        explanation_lengths = []
        for example in split_data:
            for explanation in example['explanations']:
                explanation_lengths.append(len(explanation.split()))

        # Technical term usage
        technical_term_count = 0
        total_explanations = len(explanation_lengths)
        technical_terms = ['algorithm', 'function', 'parameter', 'return', 'implement', 'complexity']

        for example in split_data:
            for explanation in example['explanations']:
                for term in technical_terms:
                    if term.lower() in explanation.lower():
                        technical_term_count += 1
                        break

        stats[split_name] = {
            'num_examples': len(split_data),
            'avg_score': sum(scores) / len(scores) if scores else 0,
            'min_score': min(scores) if scores else 0,
            'max_score': max(scores) if scores else 0,
            'total_candidates': sum(example['num_candidates'] for example in split_data),
            'avg_explanation_length': sum(explanation_lengths) / len(explanation_lengths) if explanation_lengths else 0,
            'technical_term_usage_rate': technical_term_count / total_explanations if total_explanations > 0 else 0
        }

    stats['language_distribution'] = language_counts
    return stats


if __name__ == "__main__":
    # Test the loader
    print("Testing CodeXGLUE loader...")
    data = load_codexglue_data(max_examples=200)  # Use smaller subset for testing

    print(f"\nExample from train set:")
    if data['train']:
        example = data['train'][0]
        print(f"Query: {example['query'][:150]}...")
        print(f"Language: {example.get('language', 'unknown')}")
        print(f"Function: {example.get('function_name', 'unknown')}")
        print(f"Number of candidates: {example['num_candidates']}")
        print(f"Scores: {example['scores']}")

    # Analyze statistics
    stats = analyze_code_explanation_quality(data)
    print(f"\nDataset Statistics:")
    for split_name, split_stats in stats.items():
        if split_name == 'language_distribution':
            print(f"  Language distribution:")
            for lang, count in split_stats.items():
                print(f"    {lang}: {count}")
        else:
            print(f"  {split_name}:")
            print(f"    Examples: {split_stats['num_examples']}")
            print(f"    Avg score: {split_stats['avg_score']:.3f}")
            print(f"    Avg explanation length: {split_stats['avg_explanation_length']:.1f} words")
            print(f"    Technical term usage rate: {split_stats['technical_term_usage_rate']:.2%}")

    print(f"\nConverted to regression format: {len(create_regression_data(data['train']))} examples")