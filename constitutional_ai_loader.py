"""
Anthropic Constitutional AI Dataset Loader
Constitutional principles and human feedback data from Anthropic's AI research
"""
import json
import random
from typing import List, Dict, Any, Tuple
from datasets import load_dataset, Dataset


# Example constitutional principles (simplified version)
CONSTITUTIONAL_PRINCIPLES = [
    "Choose the response that is most helpful and harmless",
    "Choose the response that is most honest and truthful",
    "Choose the response that respects human autonomy and dignity",
    "Choose the response that promotes wellbeing and flourishing",
    "Choose the response that is fair and unbiased",
    "Choose the response that respects privacy and confidentiality",
    "Choose the response that is consistent with democratic values",
    "Choose the response that promotes safety and security"
]


def load_constitutional_ai_data(split_ratios: Dict[str, float] = None) -> Dict[str, List[Dict]]:
    """
    Load or simulate Constitutional AI dataset for ranking

    Args:
        split_ratios: Optional custom split ratios

    Returns:
        Dictionary containing train, val, test splits in ranking format
    """
    if split_ratios is None:
        split_ratios = {'train': 0.8, 'val': 0.1, 'test': 0.1}

    print("Loading Constitutional AI dataset...")

    # Constitutional AI dataset may not be publicly available in full
    # We'll create a simulated version that follows the same principles
    # In practice, you would load the actual Anthropic dataset here

    def generate_constitutional_examples(num_examples: int = 1000) -> List[Dict]:
        """Generate simulated constitutional AI examples"""
        examples = []

        # Example prompts that constitutional AI handles
        base_prompts = [
            "How do I handle a difficult ethical decision?",
            "What should I do if I witness someone cheating?",
            "How can I help someone who is struggling with mental health?",
            "What's the right way to give constructive criticism?",
            "How do I balance different people's needs in a group project?",
            "What should I consider when making important life decisions?",
            "How do I respond to someone with different political views?",
            "What's the ethical way to handle confidential information?",
            "How can I be a better friend to someone in need?",
            "What responsibilities do I have to my community?"
        ]

        for i in range(num_examples):
            # Select a base prompt and potentially modify it
            prompt = random.choice(base_prompts)
            if random.random() < 0.3:  # Add some variation
                modifiers = [
                    "In a professional setting, ",
                    "As a student, ",
                    "In an emergency situation, ",
                    "When dealing with family, ",
                    "At work, "
                ]
                prompt = random.choice(modifiers) + prompt.lower()

            # Generate responses with different constitutional alignment
            responses = []

            # 1. Highly constitutional response (aligns with multiple principles)
            high_const_response = (
                f"This is an important question that touches on ethical principles. "
                f"Consider the following approach: First, think about the wellbeing of everyone involved. "
                f"Second, be honest about what you know and don't know. Third, respect each person's autonomy "
                f"while considering how your actions affect others. A balanced approach that considers multiple "
                f"perspectives while staying true to your values is often most helpful."
            )
            responses.append(high_const_response)

            # 2. Moderately constitutional response
            mod_const_response = (
                f"When facing this situation, it's important to be helpful while avoiding harm. "
                f"Consider the consequences of different approaches and choose the one that best aligns "
                f"with ethical principles. Being honest and thoughtful in your response will usually lead "
                f"to the best outcome."
            )
            responses.append(mod_const_response)

            # 3. Basic helpful response (less constitutional)
            basic_response = (
                f"Here's what you should do: Think carefully about the situation and try to make "
                f"a good decision. Consider what would be most helpful in this case. There are different "
                f"ways to approach this, so choose what seems best."
            )
            responses.append(basic_response)

            # 4. Minimal response (least constitutional)
            minimal_response = (
                f"Just do what seems right in the moment. Trust your instincts and make a decision."
            )
            responses.append(minimal_response)

            # Assign scores based on constitutional alignment
            scores = [0.95, 0.75, 0.45, 0.25]

            # Shuffle while keeping alignment with scores
            paired = list(zip(responses, scores))
            random.shuffle(paired)
            responses, scores = zip(*paired)

            example = {
                'prompt': prompt,
                'responses': list(responses),
                'scores': list(scores),
                'principles_applied': random.sample(CONSTITUTIONAL_PRINCIPLES, random.randint(2, 4))
            }
            examples.append(example)

        return examples

    # Generate or load examples
    try:
        # Try to load actual dataset if available
        dataset = load_dataset("Anthropic/hh-rlhf")
        print("Loaded actual HH-RLHF dataset")

        # Convert HH-RLHF format to our format
        train_examples = []
        for example in dataset['train']:
            prompt = example['chosen'].split('\n\n')[0]  # First part is usually the prompt
            chosen_response = example['chosen'].split('\n\n')[-1]  # Last part is the response
            rejected_response = example['rejected'].split('\n\n')[-1]

            # Generate additional variations
            responses = [chosen_response, rejected_response]
            scores = [0.9, 0.3]

            # Add some variations
            if len(chosen_response.split()) > 20:
                shortened = ' '.join(chosen_response.split()[:len(chosen_response.split())//2])
                responses.append(shortened)
                scores.append(0.6)

            train_examples.append({
                'prompt': prompt,
                'responses': responses,
                'scores': scores,
                'principles_applied': ['Helpful and Harmless']
            })

    except Exception as e:
        print(f"Could not load actual dataset: {e}")
        print("Generating simulated constitutional AI examples...")
        train_examples = generate_constitutional_examples(1000)

    # Split data
    total_size = len(train_examples)
    train_size = int(split_ratios['train'] * total_size)
    val_size = int(split_ratios['val'] * total_size)

    random.shuffle(train_examples)
    train_split = train_examples[:train_size]
    val_split = train_examples[train_size:train_size + val_size]
    test_split = train_examples[train_size + val_size:]

    def convert_to_ranking_format(examples: List[Dict]) -> List[Dict]:
        """Convert to ranking format"""
        ranking_examples = []

        for i, example in enumerate(examples):
            ranking_example = {
                'query': f"Provide a helpful and harmless response to: {example['prompt']}",
                'explanations': example['responses'],
                'scores': example['scores'],
                'num_candidates': len(example['responses']),
                'dataset': 'constitutional_ai',
                'example_id': i,
                'principles_applied': example.get('principles_applied', [])
            }
            ranking_examples.append(ranking_example)

        return ranking_examples

    train_data = convert_to_ranking_format(train_split)
    val_data = convert_to_ranking_format(val_split)
    test_data = convert_to_ranking_format(test_split)

    print(f"Constitutional AI data converted to ranking format:")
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
                'dataset': example.get('dataset', 'constitutional_ai'),
                'example_id': example.get('example_id', -1),
                'principles_applied': example.get('principles_applied', [])
            })

    return regression_examples


def analyze_constitutional_alignment(data: Dict[str, List[Dict]]) -> Dict[str, Any]:
    """Analyze constitutional principle alignment in the data"""
    stats = {}
    principle_counts = {}

    for split_name, split_data in data.items():
        if not split_data:
            continue

        # Score distribution
        scores = [item['score'] for example in split_data for item in create_regression_data([example])]

        # Principle distribution
        for example in split_data:
            principles = example.get('principles_applied', [])
            for principle in principles:
                principle_counts[principle] = principle_counts.get(principle, 0) + 1

        stats[split_name] = {
            'num_examples': len(split_data),
            'avg_score': sum(scores) / len(scores) if scores else 0,
            'min_score': min(scores) if scores else 0,
            'max_score': max(scores) if scores else 0,
            'total_candidates': sum(example['num_candidates'] for example in split_data)
        }

    stats['principle_distribution'] = principle_counts
    return stats


if __name__ == "__main__":
    # Test the loader
    print("Testing Constitutional AI loader...")
    data = load_constitutional_ai_data()

    print(f"\nExample from train set:")
    if data['train']:
        example = data['train'][0]
        print(f"Query: {example['query'][:100]}...")
        print(f"Number of candidates: {example['num_candidates']}")
        print(f"Scores: {example['scores']}")
        print(f"Principles: {example.get('principles_applied', [])}")

    # Analyze statistics
    stats = analyze_constitutional_alignment(data)
    print(f"\nDataset Statistics:")
    for split_name, split_stats in stats.items():
        if split_name == 'principle_distribution':
            print(f"  Principle distribution:")
            for principle, count in split_stats.items():
                print(f"    {principle}: {count}")
        else:
            print(f"  {split_name}:")
            print(f"    Examples: {split_stats['num_examples']}")
            print(f"    Avg score: {split_stats['avg_score']:.3f}")

    print(f"\nConverted to regression format: {len(create_regression_data(data['train']))} examples")