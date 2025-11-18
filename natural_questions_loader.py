#!/usr/bin/env python3
"""
Natural Questions Dataset Loader for Ranking
Converts Natural Questions to ranking format with scored candidates
"""
import os
import json
import numpy as np
from typing import List, Dict, Optional
from datasets import load_dataset
from tqdm import tqdm


class NaturalQuestionsLoader:
    """
    Loader for Natural Questions dataset formatted for ranking tasks

    Natural Questions contains questions with:
    - Long answers (passages)
    - Short answers (specific spans)
    - Yes/No answers

    We'll create ranking examples where:
    - Query: The question
    - Candidates: Top passages from the document
    - Scores: Based on answer presence and relevance
    """

    def __init__(self, cache_dir: Optional[str] = None, max_examples: int = 5000):
        self.cache_dir = cache_dir or os.path.expanduser("~/.cache/huggingface/datasets")
        self.max_examples = max_examples
        self.dataset = None

    def load_dataset(self):
        """Load Natural Questions dataset"""
        print("Loading Natural Questions dataset...")
        print("Note: This is a large dataset. Loading subset for efficiency.")

        try:
            # Load the simplified Natural Questions dataset
            self.dataset = load_dataset(
                "google/natural_questions",
                cache_dir=self.cache_dir,
                split={
                    'train': f'train[:{min(self.max_examples, 100000)}]',
                    'validation': 'validation[:2000]'
                }
            )
            print(f"Loaded Natural Questions")
            print(f"   Train: {len(self.dataset['train'])} examples")
            print(f"   Validation: {len(self.dataset['validation'])} examples")

        except Exception as e:
            print(f"Error loading dataset: {e}")
            print("Trying alternative: Using SQuAD-style NQ...")
            # Fallback to a smaller version
            self.dataset = load_dataset(
                "nq_open",
                cache_dir=self.cache_dir
            )
            print(f"Loaded NQ Open")

        return self.dataset

    def convert_to_ranking_format(self, split: str = 'train') -> List[Dict]:
        """
        Convert Natural Questions to ranking format

        For each question, we create multiple candidates with relevance scores:
        - Score 5: Contains exact short answer
        - Score 4: Contains long answer
        - Score 3: Related but not exact
        - Score 2: Somewhat related
        - Score 1: Not relevant
        """
        if self.dataset is None:
            self.load_dataset()

        data = self.dataset[split]
        ranking_examples = []

        print(f"\nConverting {split} split to ranking format...")

        for idx, example in enumerate(tqdm(data)):
            try:
                # Extract question
                if 'question' in example:
                    question = example['question']['text'] if isinstance(example['question'], dict) else example['question']
                else:
                    continue

                # Get document text
                if 'document' in example and 'tokens' in example['document']:
                    doc_tokens = example['document']['tokens']
                    doc_text = ' '.join([t for t in doc_tokens if isinstance(t, str)])[:2000]  # Limit length
                elif 'answer' in example:
                    # For nq_open format
                    doc_text = example.get('answer', [''])[0] if isinstance(example.get('answer'), list) else example.get('answer', '')
                else:
                    continue

                # Get answers
                if 'annotations' in example and len(example['annotations']) > 0:
                    annotation = example['annotations'][0]
                    short_answer = None
                    long_answer = None

                    # Extract short answer
                    if 'short_answers' in annotation and len(annotation['short_answers']) > 0:
                        short_ans = annotation['short_answers'][0]
                        if 'text' in short_ans:
                            short_answer = short_ans['text']
                        elif isinstance(short_ans, dict) and 'start_token' in short_ans:
                            start = short_ans['start_token']
                            end = short_ans['end_token']
                            if start >= 0 and end <= len(doc_tokens):
                                short_answer = ' '.join(doc_tokens[start:end])

                    # Extract long answer
                    if 'long_answer' in annotation:
                        long_ans = annotation['long_answer']
                        if isinstance(long_ans, dict) and 'start_token' in long_ans:
                            start = long_ans['start_token']
                            end = long_ans['end_token']
                            if start >= 0 and end <= len(doc_tokens) and end > start:
                                long_answer = ' '.join(doc_tokens[start:end])[:500]  # Limit length

                elif 'answer' in example:
                    # For nq_open format - create synthetic candidates
                    answers = example['answer'] if isinstance(example['answer'], list) else [example['answer']]
                    short_answer = answers[0] if answers and len(answers) > 0 else None

                    # For nq_open, we'll create synthetic document text
                    if short_answer:
                        # Create synthetic context variations
                        long_answer = f"According to the information provided, {short_answer}. This is a comprehensive answer to the question."
                        doc_text = f"The question asks about something specific. Multiple sources indicate that {short_answer}. Additional research confirms this information. Various experts agree on these findings."
                else:
                    continue

                # Create candidate passages with scores
                candidates = []
                scores = []

                # For nq_open format, create synthetic candidates with clear score differences
                if 'answer' in example:
                    # Candidate 1: Exact answer - Highest relevance
                    if short_answer and len(short_answer.strip()) > 0:
                        candidates.append(f"The answer is: {short_answer}")
                        scores.append(5.0)

                    # Candidate 2: Answer with good context - High relevance
                    if short_answer and len(short_answer.strip()) > 0:
                        candidates.append(f"Based on available information, {short_answer}. This directly addresses the question.")
                        scores.append(4.0)

                    # Candidate 3: Answer with weaker context - Medium relevance
                    if short_answer and len(short_answer.strip()) > 0:
                        candidates.append(f"Some sources suggest {short_answer}, though additional verification may be needed.")
                        scores.append(3.0)

                    # Candidate 4: Vague/partial answer - Lower relevance
                    if short_answer and len(short_answer.strip()) > 0:
                        candidates.append(f"The topic is related to various aspects including {question[:50]}... Further research is needed.")
                        scores.append(2.0)

                    # Candidate 5: Irrelevant - Lowest relevance
                    candidates.append(f"This passage discusses general information but does not directly answer the specific question asked.")
                    scores.append(1.0)

                else:
                    # Original logic for full Natural Questions format
                    # Candidate 1: Long answer (if exists) - High relevance
                    if long_answer and len(long_answer.strip()) > 10:
                        candidates.append(long_answer[:300])
                        scores.append(4.0 if short_answer else 3.0)

                    # Candidate 2: Short answer context - Highest relevance
                    if short_answer and len(short_answer.strip()) > 0:
                        # Create context around short answer
                        context = f"The answer is: {short_answer}. Context: {doc_text[:200]}"
                        candidates.append(context[:300])
                        scores.append(5.0)

                    # Candidate 3: Beginning of document - Medium relevance
                    if len(doc_text) > 50:
                        candidates.append(doc_text[:300])
                        scores.append(3.0)

                    # Candidate 4: Middle of document - Lower relevance
                    if len(doc_text) > 500:
                        mid_point = len(doc_text) // 2
                        candidates.append(doc_text[mid_point:mid_point+300])
                        scores.append(2.0)

                    # Candidate 5: Generic low-relevance passage
                    if len(doc_text) > 100:
                        # Take a random snippet that likely doesn't contain answer
                        end_snippet = doc_text[-300:] if len(doc_text) > 300 else doc_text
                        candidates.append(end_snippet)
                        scores.append(1.0)

                # Only keep if we have multiple candidates with score variance
                if len(candidates) >= 3 and len(set(scores)) >= 2:
                    # Normalize scores to [0, 1]
                    normalized_scores = [(s - 1) / 4.0 for s in scores]  # 1-5 scale to 0-1

                    ranking_examples.append({
                        'query': f"Question: {question}",
                        'explanations': candidates,  # Using 'explanations' for compatibility
                        'scores': normalized_scores,
                        'num_candidates': len(candidates),
                        'raw_scores': scores,  # Keep original for debugging
                        'question': question,
                        'short_answer': short_answer,
                        'long_answer': long_answer
                    })

                # Limit number of examples
                if len(ranking_examples) >= self.max_examples:
                    break

            except Exception as e:
                # Skip problematic examples
                continue

        print(f"Created {len(ranking_examples)} ranking examples")

        # Show statistics
        if ranking_examples:
            all_num_candidates = [ex['num_candidates'] for ex in ranking_examples]
            all_unique_scores = [len(set(ex['scores'])) for ex in ranking_examples]
            all_score_ranges = [max(ex['scores']) - min(ex['scores']) for ex in ranking_examples]

            print(f"\nDataset Statistics:")
            print(f"  Candidates per query: {np.mean(all_num_candidates):.1f} ± {np.std(all_num_candidates):.1f}")
            print(f"  Unique scores per query: {np.mean(all_unique_scores):.1f} ± {np.std(all_unique_scores):.1f}")
            print(f"  Score range per query: {np.mean(all_score_ranges):.3f} ± {np.std(all_score_ranges):.3f}")
            print(f"  Min score variance: {min(all_score_ranges):.3f}")
            print(f"  Max score variance: {max(all_score_ranges):.3f}")

        return ranking_examples

    def create_regression_data(self, ranking_examples: List[Dict]) -> List[Dict]:
        """
        Create regression training data (flattened query-candidate pairs)
        """
        regression_examples = []

        for example in ranking_examples:
            query = example['query']

            for candidate, score in zip(example['explanations'], example['scores']):
                regression_examples.append({
                    'query': query,
                    'explanation': candidate,
                    'score': score,
                    'normalized_score': score  # Already normalized
                })

        return regression_examples

    def get_statistics(self, split: str = 'train') -> Dict:
        """Get dataset statistics"""
        ranking_data = self.convert_to_ranking_format(split)

        all_scores = []
        num_candidates = []

        for example in ranking_data:
            all_scores.extend(example['scores'])
            num_candidates.append(example['num_candidates'])

        return {
            'num_questions': len(ranking_data),
            'total_candidates': sum(num_candidates),
            'avg_candidates_per_question': np.mean(num_candidates),
            'avg_score': np.mean(all_scores),
            'std_score': np.std(all_scores),
            'min_score': min(all_scores),
            'max_score': max(all_scores)
        }


if __name__ == "__main__":
    # Test the loader
    print("Testing Natural Questions Loader")
    print("="*80)

    loader = NaturalQuestionsLoader(max_examples=100)
    dataset = loader.load_dataset()

    # Convert to ranking format
    train_ranking = loader.convert_to_ranking_format('train')

    # Show example
    if train_ranking:
        print("\n" + "="*80)
        print("EXAMPLE RANKING INSTANCE:")
        print("="*80)
        example = train_ranking[0]
        print(f"\nQuery: {example['query']}")
        print(f"\nCandidates ({len(example['explanations'])}):")
        for i, (cand, score, raw_score) in enumerate(zip(
            example['explanations'],
            example['scores'],
            example.get('raw_scores', [0]*len(example['scores']))
        )):
            print(f"\n  [{i+1}] Score: {score:.3f} (raw: {raw_score:.1f})")
            print(f"      {cand[:100]}...")

        print(f"\nShort Answer: {example.get('short_answer', 'N/A')}")
        print(f"Score Variance: {max(example['scores']) - min(example['scores']):.3f}")

    # Get statistics
    print("\n" + "="*80)
    print("DATASET STATISTICS:")
    print("="*80)
    stats = loader.get_statistics('train')
    for key, value in stats.items():
        print(f"  {key}: {value}")
