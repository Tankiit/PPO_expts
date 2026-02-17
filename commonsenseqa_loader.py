"""
CommonsenseQA Dataset Loader
Multiple-choice commonsense reasoning questions
"""
import json
import random
from typing import List, Dict, Any, Tuple
from datasets import load_dataset, Dataset


def load_commonsenseqa_data(split_ratios: Dict[str, float] = None, max_examples: int = 8000) -> Dict[str, List[Dict]]:
    """
    Load CommonsenseQA dataset and convert to ranking format for commonsense reasoning

    Args:
        split_ratios: Optional custom split ratios
        max_examples: Maximum number of examples to load (for memory management)

    Returns:
        Dictionary containing train, val, test splits in ranking format
    """
    if split_ratios is None:
        split_ratios = {'train': 0.8, 'val': 0.1, 'test': 0.1}

    print("Loading CommonsenseQA dataset...")
    try:
        # Try to load CommonsenseQA dataset
        dataset = load_dataset("commonsense_qa")
        print(f"Loaded CommonsenseQA dataset: {len(dataset['train'])} train, {len(dataset['validation'])} val")
    except Exception as e:
        print(f"Failed to load from HuggingFace: {e}")
        print("Generating simulated CommonsenseQA-style examples...")
        dataset = generate_simulated_commonsenseqa_data(max_examples)

    def generate_simulated_commonsenseqa_data(num_examples: int) -> Dict[str, List[Dict]]:
        """Generate simulated CommonsenseQA-style examples for testing"""
        examples = []

        # Sample commonsense questions and choices
        commonsense_questions = [
            {
                'question': 'What would you most likely find in a kitchen?',
                'choices': ['A bed', 'A refrigerator', 'A television', 'A car'],
                'answer': 'B',
                'concept': 'household items'
            },
            {
                'question': 'Which of these animals is a mammal?',
                'choices': ['A snake', 'A fish', 'A dog', 'A bird'],
                'answer': 'C',
                'concept': 'animal classification'
            },
            {
                'question': 'What do people typically use to write on paper?',
                'choices': ['A hammer', 'A pen', 'A fork', 'A key'],
                'answer': 'B',
                'concept': 'writing tools'
            },
            {
                'question': 'Where would you go to see movies on a big screen?',
                'choices': ['A restaurant', 'A library', 'A movie theater', 'A gym'],
                'answer': 'C',
                'concept': 'entertainment venues'
            },
            {
                'question': 'Which of these is a fruit?',
                'choices': ['A carrot', 'A potato', 'An apple', 'A lettuce'],
                'answer': 'C',
                'concept': 'food categories'
            },
            {
                'question': 'What do you wear on your feet when you go outside?',
                'choices': ['A hat', 'Shoes', 'Gloves', 'A scarf'],
                'answer': 'B',
                'concept': 'clothing'
            },
            {
                'question': 'Which of these can fly?',
                'choices': ['A fish', 'A bird', 'A snake', 'A mouse'],
                'answer': 'B',
                'concept': 'animal abilities'
            },
            {
                'question': 'What do you use to tell time?',
                'choices': ['A ruler', 'A clock', 'A scale', 'A thermometer'],
                'answer': 'B',
                'concept': 'measurement tools'
            }
        ]

        for i in range(num_examples):
            q_data = random.choice(commonsense_questions)

            # Generate explanations for each choice
            explanations = []
            scores = []

            for i, choice in enumerate(q_data['choices']):
                is_correct = chr(65 + i) == q_data['answer']

                if is_correct:
                    # Generate high-quality explanation for correct answer
                    explanation = generate_correct_explanation(q_data['question'], choice, q_data['concept'])
                    score = 0.9
                else:
                    # Generate lower-quality explanation for incorrect answers
                    explanation = generate_incorrect_explanation(q_data['question'], choice, q_data['concept'])
                    score = 0.3

                explanations.append(explanation)
                scores.append(score)

            example = {
                'question': q_data['question'],
                'choices': q_data['choices'],
                'answer': q_data['answer'],
                'concept': q_data['concept'],
                'explanations': explanations,
                'scores': scores
            }
            examples.append(example)

        return {'train': examples}

    def generate_correct_explanation(question: str, choice: str, concept: str) -> str:
        """Generate explanation for correct commonsense answer"""
        return (
            f"The correct answer is {choice}. This is based on commonsense knowledge about {concept}. "
            f"{choice} is the most appropriate choice because it serves the expected function described in the question. "
            f"This answer aligns with our everyday experience and understanding of how things work in the real world. "
            f"Other options don't fit the context or don't serve the purpose mentioned in the question."
        )

    def generate_incorrect_explanation(question: str, choice: str, concept: str) -> str:
        """Generate explanation for incorrect commonsense answer"""
        return (
            f"While {choice} might seem related to {concept}, it's not the best answer to this question. "
            f"This choice doesn't fulfill the primary function or requirement mentioned. "
            f"Based on typical usage and common knowledge, there are better alternatives that would be more appropriate."
        )

    def extract_commonsense_data(example: Dict) -> Tuple[str, List[str], List[float], str]:
        """Extract commonsense question data"""
        question = example.get('question', '')
        choices = example.get('choices', [])
        explanations = example.get('explanations', [])
        scores = example.get('scores', [0.5] * len(choices))
        correct_answer = example.get('answer', 'A')

        # Format as multiple choice question
        choices_text = '\n'.join([f"({chr(65+i)}) {choice}" for i, choice in enumerate(choices)])
        query = f"Question: {question}\n\n{choices_text}\n\nExplain your reasoning for the best answer:"

        return query, explanations, scores, correct_answer

    def calculate_commonsense_explanation_score(explanation: str, question: str, choice: str) -> float:
        """
        Calculate quality score for commonsense explanation
        """
        score = 0.3  # Base score

        # Check for reasoning indicators
        reasoning_indicators = ['because', 'since', 'therefore', 'this is why', 'reason']
        for indicator in reasoning_indicators:
            if indicator.lower() in explanation.lower():
                score += 0.1

        # Check for commonsense knowledge references
        commonsense_indicators = ['common sense', 'everyday', 'typical', 'usually', 'normally']
        for indicator in commonsense_indicators:
            if indicator.lower() in explanation.lower():
                score += 0.1

        # Check for comparison with other options
        comparison_indicators = ['other options', 'alternatives', 'better', 'more appropriate']
        for indicator in comparison_indicators:
            if indicator.lower() in explanation.lower():
                score += 0.1

        # Check for specific examples or scenarios
        example_indicators = ['for example', 'instance', 'such as', 'like']
        for indicator in example_indicators:
            if indicator.lower() in explanation.lower():
                score += 0.05

        # Length and comprehensiveness heuristic
        word_count = len(explanation.split())
        if word_count > 20:
            score += 0.1
        elif word_count > 40:
            score += 0.1

        return max(0.1, min(0.95, score))

    def convert_to_ranking_format(data_split: List[Dict]) -> List[Dict]:
        """Convert CommonsenseQA data to ranking format"""
        ranking_examples = []

        for i, example in enumerate(data_split):
            if i >= max_examples:
                break

            query, explanations, scores, correct_answer = extract_commonsense_data(example)

            if not query or not explanations:
                continue

            # Calculate additional quality scores if not provided
            if not scores or len(scores) != len(explanations):
                question = example.get('question', '')
                choices = example.get('choices', [])
                scores = []
                for j, exp in enumerate(explanations):
                    if j < len(choices):
                        score = calculate_commonsense_explanation_score(exp, question, choices[j])
                        scores.append(score)
                    else:
                        scores.append(0.5)

            # Ensure we have at least 2 candidates
            if len(explanations) < 2:
                continue

            ranking_example = {
                'query': query,
                'explanations': explanations,
                'scores': scores,
                'num_candidates': len(explanations),
                'dataset': 'commonsenseqa',
                'question_id': i,
                'question': example.get('question', ''),
                'choices': example.get('choices', []),
                'correct_answer': correct_answer,
                'concept': example.get('concept', 'unknown')
            }
            ranking_examples.append(ranking_example)

        return ranking_examples

    # Process the data
    if isinstance(dataset, dict):
        # Handle both train and validation splits
        all_examples = []

        if 'train' in dataset:
            all_examples.extend(dataset['train'])
        if 'validation' in dataset:
            all_examples.extend(dataset['validation'])

        # Limit examples for memory management
        if len(all_examples) > max_examples:
            print(f"Limiting to {max_examples} examples for memory management")
            all_examples = all_examples[:max_examples]

        # Create splits
        total_size = len(all_examples)
        train_size = int(split_ratios['train'] * total_size)
        val_size = int(split_ratios['val'] * total_size)

        # Shuffle and split
        random.shuffle(all_examples)

        train_split = all_examples[:train_size]
        val_split = all_examples[train_size:train_size + val_size]
        test_split = all_examples[train_size + val_size:]

        # Convert to ranking format
        train_data = convert_to_ranking_format(train_split)
        val_data = convert_to_ranking_format(val_split)
        test_data = convert_to_ranking_format(test_split)

    else:
        # Fallback for other dataset formats
        train_data = convert_to_ranking_format(dataset)
        val_data = []
        test_data = []

    print(f"CommonsenseQA data converted to ranking format:")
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
                'dataset': example.get('dataset', 'commonsenseqa'),
                'question_id': example.get('question_id', -1),
                'question': example.get('question', ''),
                'choices': example.get('choices', []),
                'concept': example.get('concept', 'unknown')
            })

    return regression_examples


def analyze_commonsense_reasoning(data: Dict[str, List[Dict]]) -> Dict[str, Any]:
    """Analyze commonsense reasoning patterns"""
    stats = {}
    concept_counts = {}

    for split_name, split_data in data.items():
        if not split_data:
            continue

        # Score distribution
        scores = [item['score'] for example in split_data for item in create_regression_data([example])]

        # Concept distribution
        for example in split_data:
            concept = example.get('concept', 'unknown')
            concept_counts[concept] = concept_counts.get(concept, 0) + 1

        # Explanation length analysis
        explanation_lengths = []
        for example in split_data:
            for explanation in example['explanations']:
                explanation_lengths.append(len(explanation.split()))

        # Reasoning quality indicators
        reasoning_count = 0
        total_explanations = len(explanation_lengths)
        reasoning_words = ['because', 'since', 'therefore', 'reason', 'explain']

        for example in split_data:
            for explanation in example['explanations']:
                for word in reasoning_words:
                    if word.lower() in explanation.lower():
                        reasoning_count += 1
                        break

        stats[split_name] = {
            'num_examples': len(split_data),
            'avg_score': sum(scores) / len(scores) if scores else 0,
            'min_score': min(scores) if scores else 0,
            'max_score': max(scores) if scores else 0,
            'total_candidates': sum(example['num_candidates'] for example in split_data),
            'avg_explanation_length': sum(explanation_lengths) / len(explanation_lengths) if explanation_lengths else 0,
            'reasoning_indicator_rate': reasoning_count / total_explanations if total_explanations > 0 else 0
        }

    stats['concept_distribution'] = concept_counts
    return stats


if __name__ == "__main__":
    # Test the loader
    print("Testing CommonsenseQA loader...")
    data = load_commonsenseqa_data(max_examples=200)  # Use smaller subset for testing

    print(f"\nExample from train set:")
    if data['train']:
        example = data['train'][0]
        print(f"Query: {example['query'][:200]}...")
        print(f"Question: {example.get('question', '')}")
        print(f"Concept: {example.get('concept', 'unknown')}")
        print(f"Correct answer: {example.get('correct_answer', 'unknown')}")
        print(f"Number of candidates: {example['num_candidates']}")
        print(f"Scores: {example['scores']}")

    # Analyze statistics
    stats = analyze_commonsense_reasoning(data)
    print(f"\nDataset Statistics:")
    for split_name, split_stats in stats.items():
        if split_name == 'concept_distribution':
            print(f"  Concept distribution:")
            for concept, count in split_stats.items():
                print(f"    {concept}: {count}")
        else:
            print(f"  {split_name}:")
            print(f"    Examples: {split_stats['num_examples']}")
            print(f"    Avg score: {split_stats['avg_score']:.3f}")
            print(f"    Avg explanation length: {split_stats['avg_explanation_length']:.1f} words")
            print(f"    Reasoning indicator rate: {split_stats['reasoning_indicator_rate']:.2%}")

    print(f"\nConverted to regression format: {len(create_regression_data(data['train']))} examples")