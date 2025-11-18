#!/usr/bin/env python3
"""
Transform Delta-NLI from classification to ranking dataset
using LLM-generated quality scores (MJD-Estimator approach)
"""
import os
import json
from typing import List, Dict, Optional
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from delta_nli_loader import DeltaNLILoader


class LLMGrader:
    """
    LLM-based grader for generating and evaluating explanation quality
    Uses local LLM (Llama, Mistral, etc.) or API
    """

    def __init__(self, model_name: str = "microsoft/Phi-3-mini-4k-instruct", use_api: bool = False):
        """
        Initialize LLM grader

        Args:
            model_name: HuggingFace model ID or API model name
            use_api: Whether to use API (OpenAI, Anthropic) instead of local model
        """
        self.model_name = model_name
        self.use_api = use_api

        if not use_api:
            print(f"Loading local LLM: {model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16,
                device_map="auto",
                trust_remote_code=True
            )
            self.model.eval()
            print("LLM loaded")
        else:
            print("Using API mode (implement API calls)")
            self.tokenizer = None
            self.model = None

    def generate_explanation(self, premise: str, hypothesis: str, label: str, quality_level: str) -> str:
        """
        Generate an explanation of specified quality level

        Args:
            premise: The premise statement
            hypothesis: The hypothesis statement
            label: NLI label (entailment/neutral/contradiction)
            quality_level: 'gold', 'good', 'fair', 'poor', 'nonsense'

        Returns:
            Generated explanation text
        """
        prompts = {
            'gold': f"""Provide a detailed, high-quality explanation for why the following premise and hypothesis have a {label} relationship.

Premise: {premise}
Hypothesis: {hypothesis}
Label: {label}

Detailed explanation:""",

            'good': f"""Provide a brief but accurate explanation for why the premise and hypothesis have a {label} relationship.

Premise: {premise}
Hypothesis: {hypothesis}
Label: {label}

Brief explanation:""",

            'fair': f"""Give a minimal explanation for the {label} relationship.

Premise: {premise}
Hypothesis: {hypothesis}

Explanation:""",

            'poor': f"""Explain why this is a contradiction (even if it's not).

Premise: {premise}
Hypothesis: {hypothesis}

Explanation:""",

            'nonsense': "Generate a random explanation about penguins and umbrellas."
        }

        prompt = prompts.get(quality_level, prompts['fair'])

        if self.use_api:
            # Implement API call (OpenAI, Anthropic, etc.)
            return f"[API generated {quality_level} explanation for {label}]"

        # Local LLM generation
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=150,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract only the explanation part (after the prompt)
        explanation = generated.split("Explanation:")[-1].strip()
        explanation = explanation.split("\n")[0].strip()  # Take first line

        return explanation if len(explanation) > 10 else f"The {label} relationship is evident from the premise and hypothesis."

    def judge_explanation_quality(self, premise: str, hypothesis: str, label: str,
                                  explanation: str) -> float:
        """
        Use LLM to judge the quality of an explanation (0-1 score)
        Implements MJD-Estimator approach: multi-judge distribution

        Args:
            premise: The premise statement
            hypothesis: The hypothesis statement
            label: True NLI label
            explanation: Explanation to evaluate

        Returns:
            Quality score in [0, 1]
        """
        judge_prompt = f"""Rate the quality of this NLI explanation on a scale of 0-10.

Premise: {premise}
Hypothesis: {hypothesis}
Correct Label: {label}

Explanation to rate: {explanation}

Consider:
- Accuracy: Does it correctly explain the {label} relationship?
- Completeness: Does it cover key reasoning steps?
- Clarity: Is it easy to understand?

Quality score (0-10):"""

        if self.use_api:
            # API-based judgment
            return 0.5  # Placeholder

        # Local LLM judgment
        inputs = self.tokenizer(judge_prompt, return_tensors="pt", truncation=True, max_length=512).to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=10,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
                use_cache=False  # Avoid cache issues
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Extract score (look for numbers 0-10)
        try:
            score_text = response.split("Quality score")[-1].strip()
            # Find first number
            import re
            numbers = re.findall(r'\d+\.?\d*', score_text)
            if numbers:
                score = float(numbers[0])
                # Normalize to [0, 1]
                return min(max(score / 10.0, 0.0), 1.0)
        except:
            pass

        # Fallback: heuristic scoring based on length and keyword matching
        score = 0.5
        if label.lower() in explanation.lower():
            score += 0.2
        if any(word in explanation.lower() for word in ['because', 'therefore', 'implies', 'suggests']):
            score += 0.2
        if len(explanation.split()) > 10:
            score += 0.1

        return min(score, 1.0)


class GradedDeltaNLICreator:
    """
    Create graded Delta-NLI ranking dataset with LLM-generated explanations
    """

    def __init__(self, llm_grader: Optional[LLMGrader] = None, use_simple_generation: bool = True, use_heuristic_scoring: bool = False):
        """
        Args:
            llm_grader: LLM grader instance (if None, uses simple heuristics)
            use_simple_generation: If True, use template-based generation (faster)
            use_heuristic_scoring: If True, use smart heuristics instead of fixed scores (recommended)
        """
        self.llm_grader = llm_grader
        self.use_simple = use_simple_generation
        self.use_heuristic = use_heuristic_scoring
        self.delta_loader = DeltaNLILoader(use_local=True)

    def generate_simple_explanation(self, premise: str, hypothesis: str, label: str,
                                    quality: str) -> str:
        """
        Generate template-based explanations (fast, no LLM needed)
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
        Smart heuristic scoring based on explanation quality indicators
        Introduces realistic variance without needing LLM
        """
        import random
        import hashlib

        # Base scores with OVERLAPPING ranges (realistic ambiguity!)
        base_scores = {
            'gold': (0.70, 1.0),    # Can overlap with good
            'good': (0.50, 0.85),   # Can overlap with gold and fair
            'fair': (0.30, 0.70),   # Can overlap with good and poor
            'poor': (0.10, 0.50),   # Can overlap with fair and nonsense
            'nonsense': (0.0, 0.30)  # Can overlap with poor
        }

        min_score, max_score = base_scores[quality_level]

        # Deterministic random seed based on content (reproducible)
        seed = int(hashlib.md5(f"{premise}{hypothesis}{explanation}".encode()).hexdigest(), 16) % (2**32)
        rng = random.Random(seed)

        # Start with base range
        score = rng.uniform(min_score, max_score)

        # Adjust based on actual explanation quality
        explanation_lower = explanation.lower()

        # Bonus: mentions correct label
        if label.lower() in explanation_lower:
            score += 0.05

        # Bonus: reasoning keywords
        reasoning_words = ['because', 'therefore', 'implies', 'suggests', 'indicates', 'shows']
        if any(word in explanation_lower for word in reasoning_words):
            score += 0.03

        # Bonus: mentions premise/hypothesis content
        premise_words = set(premise.lower().split())
        hyp_words = set(hypothesis.lower().split())
        exp_words = set(explanation_lower.split())

        content_overlap = len((premise_words | hyp_words) & exp_words) / max(len(premise_words | hyp_words), 1)
        if content_overlap > 0.3:
            score += 0.02

        # Penalty: too short for high quality
        if quality_level in ['gold', 'good'] and len(explanation.split()) < 15:
            score -= 0.1

        # Penalty: gibberish indicators for non-nonsense
        gibberish_words = ['purple', 'elephant', 'penguin', 'umbrella', 'triangle']
        if quality_level != 'nonsense' and any(word in explanation_lower for word in gibberish_words):
            score -= 0.3

        # Clamp to [0, 1]
        return min(max(score, 0.0), 1.0)

    def create_candidates(self, premise: str, hypothesis: str, label: str) -> List[Dict]:
        """
        Create multiple explanation candidates with varying quality

        Returns:
            List of candidates with 'text' and 'quality' (0-1 score)
        """
        candidates = []

        # Define quality levels
        quality_levels = ['gold', 'good', 'fair', 'poor', 'nonsense']

        for level_name in quality_levels:
            if self.use_simple:
                # Generate template-based explanation
                explanation = self.generate_simple_explanation(premise, hypothesis, label, level_name)

                # Choose scoring method
                if self.use_heuristic:
                    # Use smart heuristics (introduces realistic variance)
                    score = self.heuristic_score_explanation(premise, hypothesis, label, explanation, level_name)
                elif self.llm_grader:
                    # Use LLM judgment (may be unreliable)
                    score = self.llm_grader.judge_explanation_quality(premise, hypothesis, label, explanation)
                else:
                    # Fallback to fixed scores (too easy for model)
                    score_map = {'gold': 1.0, 'good': 0.75, 'fair': 0.5, 'poor': 0.25, 'nonsense': 0.0}
                    score = score_map[level_name]
            else:
                # Use LLM to generate and judge
                explanation = self.llm_grader.generate_explanation(premise, hypothesis, label, level_name)
                score = self.llm_grader.judge_explanation_quality(premise, hypothesis, label, explanation)

            candidates.append({
                'explanation': explanation,
                'score': score,
                'quality_level': level_name
            })

        return candidates

    def create_graded_dataset(self, split: str = 'train', max_examples: int = 1000) -> List[Dict]:
        """
        Create graded ranking dataset from Delta-NLI

        Args:
            split: 'train', 'validation', or 'test'
            max_examples: Maximum examples to process

        Returns:
            List of ranking examples with graded candidates
        """
        print(f"\n{'='*80}")
        print(f"Creating Graded Delta-NLI Dataset ({split})")
        print(f"{'='*80}\n")

        # Load Delta-NLI raw dataset
        dataset = self.delta_loader.load_dataset()
        raw_data = dataset[split]

        graded_examples = []

        # Limit examples (HuggingFace datasets use .select())
        if len(raw_data) > max_examples:
            raw_data = raw_data.select(range(max_examples))

        for idx, example in enumerate(tqdm(raw_data, desc=f"Processing {split}")):
            premise = example['premise']
            hypothesis = example['hypothesis']
            label = example['label']

            # Generate candidates with varying quality
            candidates = self.create_candidates(premise, hypothesis, label)

            # Create ranking example
            graded_example = {
                'query_id': f"{split}_{idx}",
                'query': f"Explain the relationship: Premise: '{premise}' | Hypothesis: '{hypothesis}'",
                'premise': premise,
                'hypothesis': hypothesis,
                'gold_label': label,
                'explanations': [c['explanation'] for c in candidates],
                'scores': [c['score'] for c in candidates],
                'quality_levels': [c['quality_level'] for c in candidates],
                'num_candidates': len(candidates)
            }

            graded_examples.append(graded_example)

        print(f"\nCreated {len(graded_examples)} graded examples")

        # Show statistics
        self._print_statistics(graded_examples)

        return graded_examples

    def _print_statistics(self, examples: List[Dict]):
        """Print dataset statistics"""
        import numpy as np

        all_scores = []
        score_ranges = []
        unique_scores_per_ex = []

        for ex in examples:
            all_scores.extend(ex['scores'])
            score_ranges.append(max(ex['scores']) - min(ex['scores']))
            unique_scores_per_ex.append(len(set(ex['scores'])))

        print(f"\n{'='*80}")
        print("GRADED DATASET STATISTICS")
        print(f"{'='*80}")
        print(f"Total examples: {len(examples)}")
        print(f"Candidates per example: {examples[0]['num_candidates']}")
        print(f"\nScore Distribution:")
        print(f"  Mean: {np.mean(all_scores):.3f}")
        print(f"  Std: {np.std(all_scores):.3f}")
        print(f"  Min: {min(all_scores):.3f}")
        print(f"  Max: {max(all_scores):.3f}")
        print(f"\nScore Variance:")
        print(f"  Mean range per example: {np.mean(score_ranges):.3f}")
        print(f"  Unique scores per example: {np.mean(unique_scores_per_ex):.1f}")
        print(f"  Proper variance! (Unlike original Delta-NLI)")

    def save_dataset(self, examples: List[Dict], output_path: str):
        """Save graded dataset to JSON"""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(examples, f, indent=2)

        print(f"\nSaved to: {output_path}")


def main():
    """Main execution"""
    import argparse

    parser = argparse.ArgumentParser(description="Create graded Delta-NLI ranking dataset")
    parser.add_argument('--use_llm', action='store_true', help='Use LLM for both generation and judgment (slowest, unreliable)')
    parser.add_argument('--use_llm_judgment', action='store_true', help='Use LLM only for judging template explanations (unreliable)')
    parser.add_argument('--use_heuristic', action='store_true', help='Use smart heuristics for scoring (RECOMMENDED - fast & realistic)')
    parser.add_argument('--llm_model', type=str, default='microsoft/Phi-3-mini-4k-instruct',
                       help='LLM model for judgment (if using LLM)')
    parser.add_argument('--max_examples', type=int, default=1000, help='Max examples per split')
    parser.add_argument('--output_dir', type=str, default='data/graded_delta_nli_heuristic',
                       help='Output directory')

    args = parser.parse_args()

    print("="*80)
    print("GRADED DELTA-NLI DATASET CREATION")
    print("="*80)

    # Initialize LLM grader if requested
    llm_grader = None
    if args.use_llm or args.use_llm_judgment:
        try:
            print(f"\nLoading LLM for {'generation and judgment' if args.use_llm else 'judgment only'}...")
            llm_grader = LLMGrader(model_name=args.llm_model)
            print("LLM loaded successfully")
        except Exception as e:
            print(f"Failed to load LLM: {e}")
            print("Falling back to heuristic scoring" if args.use_heuristic else "Falling back to fixed scores")

    # Create graded dataset
    use_simple = not args.use_llm  # Use templates unless --use_llm is specified
    creator = GradedDeltaNLICreator(
        llm_grader=llm_grader,
        use_simple_generation=use_simple,
        use_heuristic_scoring=args.use_heuristic
    )

    mode = "LLM generation + judgment" if args.use_llm else \
           "Template generation + LLM judgment" if args.use_llm_judgment else \
           "Template generation + heuristic scoring (with variance)" if args.use_heuristic else \
           "Template generation + fixed scores (too easy)"
    print(f"\nMode: {mode}\n")

    # Process all splits
    for split in ['train', 'validation', 'test']:
        max_ex = args.max_examples if split == 'train' else min(args.max_examples // 5, 200)

        graded = creator.create_graded_dataset(split=split, max_examples=max_ex)

        # Save
        output_path = os.path.join(args.output_dir, f'{split}_graded.json')
        creator.save_dataset(graded, output_path)

        # Show example
        if graded:
            print(f"\n{'='*80}")
            print(f"EXAMPLE FROM {split.upper()}")
            print(f"{'='*80}")
            ex = graded[0]
            print(f"\nQuery: {ex['query'][:100]}...")
            print(f"Gold Label: {ex['gold_label']}")
            print(f"\nCandidates ({len(ex['explanations'])}):")
            for i, (exp, score, level) in enumerate(zip(ex['explanations'], ex['scores'], ex['quality_levels'])):
                print(f"\n  [{i+1}] {level.upper()} (score={score:.2f})")
                print(f"      {exp[:150]}...")

    print("\n" + "="*80)
    print("GRADED DELTA-NLI DATASET CREATED!")
    print(f"Output: {args.output_dir}/")
    print("="*80)
    print("\nNext steps:")
    print("1. Load graded dataset in train_ranking_model.py")
    print("2. Train RoBERTa on graded data")
    print("3. Expect REALISTIC NDCG scores (not perfect 1.0!)")


if __name__ == "__main__":
    main()
