import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from typing import List, Tuple, Optional
import numpy as np

class RankingRewardModel(nn.Module):
    """
    Reward model that outputs continuous scores for ranking explanations
    Supports both regression (predicting scores) and ranking (relative ordering)
    """

    def __init__(self,
                 base_model: str = "bert-base-uncased",
                 output_mode: str = "regression",  # "regression" or "ranking"
                 num_labels: int = 1,
                 dropout: float = 0.1,
                 use_quantization: bool = False,
                 trust_remote_code: bool = False):
        super().__init__()

        self.output_mode = output_mode
        self.use_quantization = use_quantization
        self.base_model = base_model

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            base_model,
            trust_remote_code=trust_remote_code
        )

        # Add pad token if missing (common for decoder-only models like Llama)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Detect model type
        self.model_type = self._detect_model_type(base_model)
        print(f"Model type detected: {self.model_type}")

        # Load model with optional quantization
        if use_quantization:
            # Use 8-bit or 4-bit quantization for large models
            try:
                from transformers import BitsAndBytesConfig
                # Use 4-bit for very large models (>7B params)
                use_4bit = any(x in base_model.lower() for x in ['llama', 'mistral', 'mixtral', '7b', '13b', '70b'])

                if use_4bit:
                    quantization_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_compute_dtype=torch.float16,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4"
                    )
                    print("Using 4-bit quantization (NF4)")
                else:
                    quantization_config = BitsAndBytesConfig(
                        load_in_8bit=True,
                        llm_int8_threshold=6.0
                    )
                    print("Using 8-bit quantization")

                self.encoder = AutoModel.from_pretrained(
                    base_model,
                    quantization_config=quantization_config,
                    device_map="auto",
                    trust_remote_code=trust_remote_code
                )
            except ImportError:
                print("bitsandbytes not available, falling back to standard precision")
                self.encoder = AutoModel.from_pretrained(
                    base_model,
                    trust_remote_code=trust_remote_code
                )
        else:
            self.encoder = AutoModel.from_pretrained(
                base_model,
                trust_remote_code=trust_remote_code
            )

        hidden_size = self.encoder.config.hidden_size

        # Projection head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, num_labels)
        )

        if output_mode == "regression":
            # For regression, we want scores in [0, 1]
            self.output_activation = nn.Sigmoid()
        else:
            # For ranking, raw logits are fine
            self.output_activation = nn.Identity()

    def _detect_model_type(self, base_model: str) -> str:
        """Detect if model is encoder-only (BERT) or decoder-only (Llama/GPT)"""
        base_model_lower = base_model.lower()

        # Decoder-only models (causal LM)
        decoder_only = ['gpt', 'llama', 'mistral', 'mixtral', 'phi', 'falcon', 'mpt', 'opt']
        if any(model in base_model_lower for model in decoder_only):
            return 'decoder'

        # Encoder-only models
        encoder_only = ['bert', 'roberta', 'albert', 'electra', 'deberta']
        if any(model in base_model_lower for model in encoder_only):
            return 'encoder'

        # Encoder-decoder models
        encoder_decoder = ['t5', 'bart', 'pegasus']
        if any(model in base_model_lower for model in encoder_decoder):
            return 'encoder-decoder'

        # Default to encoder (safest assumption)
        return 'encoder'

    def forward(self,
                input_ids: torch.Tensor,
                attention_mask: torch.Tensor,
                token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:

        # For decoder-only models, don't pass token_type_ids
        if self.model_type == 'decoder':
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
        else:
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids if token_type_ids is not None else None
            )

        # Get pooled representation
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            # BERT-style models have pooler_output ([CLS] token)
            pooled_output = outputs.pooler_output
        else:
            # Decoder-only models: use last token's hidden state (or mean pooling)
            # Mean pooling across sequence length
            hidden_states = outputs.last_hidden_state  # [batch, seq_len, hidden]
            # Mask padding tokens
            mask_expanded = attention_mask.unsqueeze(-1).expand(hidden_states.size()).float()
            sum_hidden = torch.sum(hidden_states * mask_expanded, dim=1)
            sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
            pooled_output = sum_hidden / sum_mask

        pooled_output = self.dropout(pooled_output)

        logits = self.classifier(pooled_output)
        scores = self.output_activation(logits)

        return scores.squeeze(-1) if self.output_mode == "regression" else scores

    def rank_explanations(self,
                         query: str,
                         explanations: List[str],
                         return_scores: bool = True) -> List[float]:
        """
        Rank a list of explanations for a given query

        Args:
            query: The instruction-style query
            explanations: List of candidate explanations
            return_scores: If True, return scores; if False, return ranks

        Returns:
            List of scores or ranks
        """
        self.eval()

        # Tokenize query + explanation pairs
        inputs = []
        for exp in explanations:
            text = f"{query} {self.tokenizer.sep_token} {exp}"
            inputs.append(text)

        # Batch encode
        encoded = self.tokenizer(
            inputs,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors='pt'
        )

        # Move to same device as model
        device = next(self.parameters()).device
        encoded = {k: v.to(device) for k, v in encoded.items()}

        # Get scores
        with torch.no_grad():
            scores = self.forward(
                input_ids=encoded['input_ids'],
                attention_mask=encoded['attention_mask']
            )

        scores = scores.cpu().numpy()

        if return_scores:
            return scores.tolist()
        else:
            # Return ranks (1 = best)
            ranks = np.argsort(-scores) + 1
            return ranks.tolist()

    def compute_ranking_loss(self,
                            scores: torch.Tensor,
                            labels: torch.Tensor,
                            margin: float = 1.0) -> torch.Tensor:
        """
        Compute pairwise ranking loss

        Args:
            scores: Model scores for batch of explanations
            labels: Ground truth scores/rankings
            margin: Margin for ranking loss
        """
        # Create all pairs where label_i > label_j
        batch_size = scores.size(0)

        # Expand for pairwise comparisons
        scores_i = scores.unsqueeze(1).expand(batch_size, batch_size)
        scores_j = scores.unsqueeze(0).expand(batch_size, batch_size)

        labels_i = labels.unsqueeze(1).expand(batch_size, batch_size)
        labels_j = labels.unsqueeze(0).expand(batch_size, batch_size)

        # Mask for valid pairs (where label_i > label_j)
        mask = (labels_i > labels_j).float()

        # Ranking loss: max(0, margin - (score_i - score_j))
        losses = torch.relu(margin - (scores_i - scores_j)) * mask

        # Average over valid pairs
        num_pairs = mask.sum()
        if num_pairs > 0:
            loss = losses.sum() / num_pairs
        else:
            loss = torch.tensor(0.0, device=scores.device)

        return loss


class RankingLosses:
    @staticmethod
    def pairwise_hinge_loss(scores_pos, scores_neg, margin=1.0):
        """Standard pairwise hinge loss for ranking"""
        return torch.relu(margin - (scores_pos - scores_neg)).mean()

    @staticmethod
    def weighted_hinge_loss(scores_pos, scores_neg, weights, margin=1.0):
        """Weighted hinge loss based on quality score differences"""
        losses = torch.relu(margin - (scores_pos - scores_neg))
        return (losses * weights).mean()

    @staticmethod
    def multi_margin_hinge_loss(scores, labels, margins=None):
        """Different margins based on label differences"""
        if margins is None:
            # Default: larger margin for bigger quality differences
            margins = {1: 0.5, 2: 1.0, 3: 1.5, 4: 2.0}

        batch_size = scores.size(0)
        losses = []

        for i in range(batch_size):
            for j in range(i+1, batch_size):
                if labels[i] > labels[j]:
                    diff = int(labels[i] - labels[j])
                    margin = margins.get(diff, 1.0)
                    loss = torch.relu(margin - (scores[i] - scores[j]))
                    losses.append(loss)

        return torch.stack(losses).mean() if losses else torch.tensor(0.0)

    @staticmethod
    def ranknet_loss(scores_i, scores_j, labels_i, labels_j):
        """RankNet loss (cross-entropy on pairwise preferences)"""
        # Compute target probabilities
        P_ij = torch.sigmoid(labels_i - labels_j)

        # Compute predicted probabilities
        s_ij = scores_i - scores_j

        # Cross entropy loss
        loss = -P_ij * torch.log(torch.sigmoid(s_ij)) - (1 - P_ij) * torch.log(1 - torch.sigmoid(s_ij))
        return loss.mean()

    @staticmethod
    def bradley_terry_loss(scores, labels, eps=1e-10):
        """Bradley-Terry model for pairwise comparisons"""
        batch_size = scores.size(0)
        device = scores.device

        # Create all pairwise combinations
        scores_i = scores.unsqueeze(1).expand(batch_size, batch_size)
        scores_j = scores.unsqueeze(0).expand(batch_size, batch_size)
        labels_i = labels.unsqueeze(1).expand(batch_size, batch_size)
        labels_j = labels.unsqueeze(0).expand(batch_size, batch_size)

        # Bradley-Terry probability
        P_ij = torch.exp(scores_i) / (torch.exp(scores_i) + torch.exp(scores_j) + eps)

        # Only consider pairs where labels differ
        mask = (labels_i > labels_j).float()

        # Bradley-Terry likelihood
        log_likelihood = mask * torch.log(P_ij + eps) + (1 - mask) * torch.log(1 - P_ij + eps)

        # Negative log-likelihood
        loss = -log_likelihood.sum() / (mask.sum() + eps)
        return loss

    @staticmethod
    def plackett_luce_loss(scores, labels, eps=1e-10):
        """Plackett-Luce model for listwise ranking"""
        batch_size = scores.size(0)
        device = scores.device

        # Sort by true scores to get ground truth permutation
        sorted_labels, perm_indices = labels.sort(descending=True)
        sorted_scores = scores.gather(0, perm_indices)

        # Plackett-Luce likelihood
        log_likelihood = 0.0
        for i in range(batch_size):
            # Probability of i-th item being chosen from remaining items
            remaining_scores = sorted_scores[i:]
            exp_scores = torch.exp(remaining_scores)
            prob_i = exp_scores[0] / (exp_scores.sum() + eps)
            log_likelihood += torch.log(prob_i + eps)

        # Negative log-likelihood
        return -log_likelihood

    @staticmethod
    def lambdarank_loss(scores, labels, ndcg_gains=None):
        """LambdaRank loss - RankNet weighted by NDCG changes"""
        if ndcg_gains is None:
            ndcg_gains = 2**labels - 1  # Default DCG gains

        batch_size = scores.size(0)
        device = scores.device

        # Compute pairwise probabilities
        scores_diff = scores.unsqueeze(1) - scores.unsqueeze(0)  # [B, B]
        labels_diff = labels.unsqueeze(1) - labels.unsqueeze(0)  # [B, B]

        # Only consider pairs where labels differ
        mask = labels_diff > 0

        # RankNet probabilities
        P_ij = torch.sigmoid(labels_diff)
        s_ij = torch.sigmoid(scores_diff)

        # Compute position discounts
        ranks = scores.argsort(descending=True).argsort() + 1
        discounts = 1.0 / torch.log2(ranks.float() + 1)

        # NDCG change if positions were swapped
        delta_ndcg = torch.abs(
            (ndcg_gains.unsqueeze(1) - ndcg_gains.unsqueeze(0)) *
            (discounts.unsqueeze(1) - discounts.unsqueeze(0))
        )

        # Weighted loss
        loss = -delta_ndcg * (P_ij * torch.log(s_ij + 1e-10) + (1 - P_ij) * torch.log(1 - s_ij + 1e-10))

        return loss[mask].mean() if mask.any() else torch.tensor(0.0, device=device)

    @staticmethod
    def listnet_loss(scores, labels, temp=1.0):
        """ListNet loss - KL divergence between score distributions"""
        # Convert to probabilities
        y_pred = torch.softmax(scores / temp, dim=-1)
        y_true = torch.softmax(labels / temp, dim=-1)

        # KL divergence
        return torch.sum(y_true * torch.log(y_true / (y_pred + 1e-10)), dim=-1).mean()

    @staticmethod
    def listmle_loss(scores, labels, eps=1e-10):
        """ListMLE loss - likelihood of ground truth permutation"""
        # Sort by true labels
        sorted_labels, indices = labels.sort(dim=-1, descending=True)
        sorted_scores = scores.gather(dim=-1, index=indices)

        # Compute log likelihood
        max_scores = sorted_scores.max(dim=-1, keepdim=True)[0]
        exp_scores = torch.exp(sorted_scores - max_scores)

        cumsum_exp = exp_scores.flip(dims=[-1]).cumsum(dim=-1).flip(dims=[-1])
        log_prob = sorted_scores - max_scores - torch.log(cumsum_exp + eps)

        # Mask out equal labels
        mask = sorted_labels[..., :-1] > sorted_labels[..., 1:]
        log_prob = log_prob[..., :-1] * mask

        return -log_prob.sum(dim=-1).mean()

    @staticmethod
    def approxndcg_loss(scores, labels, alpha=5.0):
        """ApproxNDCG - smooth approximation of NDCG"""
        n = scores.size(1)
        device = scores.device

        # Smooth ranking function
        pairwise_diff = scores.unsqueeze(2) - scores.unsqueeze(1)
        pairwise_prob = torch.sigmoid(alpha * pairwise_diff)

        # Approximate rank
        approx_rank = 1 + pairwise_prob.sum(dim=1)

        # Compute gains and discounts
        gains = 2**labels - 1
        discounts = 1 / torch.log2(approx_rank + 1)

        # Approximate DCG
        approx_dcg = (gains * discounts).sum(dim=1)

        # Ideal DCG
        ideal_gains, _ = gains.sort(dim=1, descending=True)
        ideal_discounts = 1 / torch.log2(torch.arange(2, n + 2, device=device).float())
        ideal_dcg = (ideal_gains * ideal_discounts).sum(dim=1)

        # NDCG loss
        return 1 - (approx_dcg / (ideal_dcg + 1e-10)).mean()

    @staticmethod
    def softrank_loss(scores, labels, temp=0.1):
        """SoftRank - differentiable ranking"""
        # Compute soft permutation matrix
        n = scores.size(1)
        scores_repeated_1 = scores.unsqueeze(2).repeat(1, 1, n)
        scores_repeated_2 = scores.unsqueeze(1).repeat(1, n, 1)

        P = torch.sigmoid((scores_repeated_1 - scores_repeated_2) / temp)
        P = P * (1 - torch.eye(n, device=scores.device))

        # Soft ranks
        soft_ranks = 1 + P.sum(dim=2)

        # Ranking loss
        target_ranks = (-labels).argsort(dim=1).argsort(dim=1).float() + 1
        return torch.nn.functional.mse_loss(soft_ranks, target_ranks)


class ListwiseRankingModel(RankingRewardModel):
    """
    Extension that supports listwise ranking losses
    Better for learning to rank multiple candidates jointly
    """

    def compute_listwise_loss(self,
                             scores: torch.Tensor,
                             labels: torch.Tensor,
                             temperature: float = 1.0) -> torch.Tensor:
        """
        Compute ListNet-style listwise ranking loss
        """
        # Convert labels to probabilities
        label_probs = torch.softmax(labels / temperature, dim=-1)

        # Convert scores to probabilities
        score_probs = torch.softmax(scores / temperature, dim=-1)

        # KL divergence loss
        loss = torch.sum(label_probs * torch.log(label_probs / (score_probs + 1e-10)), dim=-1)

        return loss.mean()


# Simple mock model for testing without GPU
class MonoBERTModel(RankingRewardModel):
    """
    MonoBERT-style neural ranking model
    Learns to score query-document pairs using cross-attention
    """

    def __init__(self, base_model: str = "bert-base-uncased", max_length: int = 512, **kwargs):
        super().__init__(base_model=base_model, output_mode="regression", **kwargs)
        self.max_length = max_length

        # Add a cross-attention layer for query-document interaction
        hidden_size = self.encoder.config.hidden_size
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )

        # Enhanced scoring head
        self.cross_attention_proj = nn.Linear(hidden_size, hidden_size)
        self.final_scorer = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),  # Concat CLS + pooled cross-attn
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 1),
            nn.Sigmoid()
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                token_type_ids: Optional[torch.Tensor] = None) -> torch.Tensor:

        # Get BERT representations
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids
        )

        # CLS token representation
        cls_embedding = outputs.last_hidden_state[:, 0, :]  # [batch, hidden]

        # Apply cross-attention (self-attention on the sequence)
        sequence_output = outputs.last_hidden_state
        cross_attn_output, _ = self.cross_attention(
            sequence_output, sequence_output, sequence_output,
            key_padding_mask=~attention_mask.bool()
        )

        # Pool cross-attention output (mean pooling)
        mask_expanded = attention_mask.unsqueeze(-1).expand_as(cross_attn_output)
        cross_attn_pooled = (cross_attn_output * mask_expanded).sum(1) / mask_expanded.sum(1)

        # Project cross-attention output
        cross_attn_pooled = self.cross_attention_proj(cross_attn_pooled)

        # Concatenate CLS and cross-attention representations
        combined_repr = torch.cat([cls_embedding, cross_attn_pooled], dim=-1)

        # Final scoring
        scores = self.final_scorer(combined_repr)
        return scores.squeeze(-1)


class RankT5Model(RankingRewardModel):
    """
    RankT5-style neural ranking model using encoder-decoder architecture
    Uses sequence-to-generation for ranking
    """

    def __init__(self, base_model: str = "t5-base", max_length: int = 512, **kwargs):
        # Initialize with T5 model
        super().__init__(base_model=base_model, output_mode="generation", **kwargs)
        self.max_length = max_length

        # T5 uses encoder-decoder, so we override some initialization
        if 't5' not in base_model.lower():
            print(f"Warning: RankT5 works best with T5 models, got {base_model}")

    def generate_ranking_text(self, query: str, documents: List[str], max_length: int = 100) -> str:
        """
        Generate ranking output in text format
        Returns formatted ranking text that can be parsed
        """
        # Format input as T5 prompt
        documents_text = " [SEP] ".join(documents[:10])  # Limit to 10 docs
        input_text = f"Rank documents by relevance: {query} [SEP] {documents_text}"

        # Tokenize
        inputs = self.tokenizer(
            input_text,
            max_length=self.max_length,
            truncation=True,
            padding=True,
            return_tensors="pt"
        )

        device = next(self.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Generate output
        with torch.no_grad():
            outputs = self.encoder.generate(
                **inputs,
                max_length=max_length,
                num_beams=1,
                temperature=1.0,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id
            )

        ranking_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return ranking_text

    def parse_ranking_output(self, ranking_text: str, num_documents: int) -> List[float]:
        """
        Parse generated ranking text into scores
        Returns normalized scores [0,1]
        """
        # Simple parsing: look for numbers or ranking indicators
        import re

        # Try to extract numerical scores
        scores = []
        score_pattern = r'(\d+\.?\d*)'
        matches = re.findall(score_pattern, ranking_text)

        if matches and len(matches) >= num_documents:
            for i in range(num_documents):
                try:
                    score = float(matches[i])
                    # Normalize to [0,1] (assuming scores are in 0-100 range)
                    normalized_score = min(max(score / 100.0, 0.0), 1.0)
                    scores.append(normalized_score)
                except (IndexError, ValueError):
                    scores.append(0.5)  # Default score
        else:
            # Fallback: assign descending scores based on document order
            scores = [1.0 - (i * 0.1) for i in range(num_documents)]
            scores = [max(score, 0.1) for score in scores]

        # Ensure we have exactly num_documents scores
        while len(scores) < num_documents:
            scores.append(0.1)
        scores = scores[:num_documents]

        return scores

    def rank_explanations(self, query: str, explanations: List[str], return_scores: bool = True) -> List[float]:
        """Rank explanations using T5 generation approach"""
        if return_scores:
            # Generate ranking text and parse into scores
            ranking_text = self.generate_ranking_text(query, explanations)
            scores = self.parse_ranking_output(ranking_text, len(explanations))
            return scores
        else:
            # Return ranks
            scores = self.rank_explanations(query, explanations, return_scores=True)
            ranks = np.argsort(-scores) + 1
            return ranks.tolist()


class NeuralRankingEnsemble:
    """
    Ensemble of neural ranking models for robust performance
    """

    def __init__(self, models: List[RankingRewardModel], weights: Optional[List[float]] = None):
        """
        Initialize ensemble with list of models and optional weights
        """
        self.models = models
        if weights is None:
            # Equal weights by default
            self.weights = [1.0 / len(models)] * len(models)
        else:
            # Normalize weights
            total_weight = sum(weights)
            self.weights = [w / total_weight for w in weights]

        assert len(self.models) == len(self.weights), "Models and weights must have same length"

    def rank_explanations(self, query: str, explanations: List[str], return_scores: bool = True) -> List[float]:
        """
        Get ensemble ranking predictions
        """
        all_scores = []

        for model in self.models:
            try:
                scores = model.rank_explanations(query, explanations, return_scores=True)
                all_scores.append(scores)
            except Exception as e:
                print(f"Warning: Model {type(model).__name__} failed: {e}")
                # Fallback: random scores
                all_scores.append([0.5] * len(explanations))

        # Weighted average of scores
        ensemble_scores = []
        for i in range(len(explanations)):
            weighted_score = sum(
                score[i] * weight for score, weight in zip(all_scores, self.weights)
            )
            ensemble_scores.append(weighted_score)

        if return_scores:
            return ensemble_scores
        else:
            ranks = np.argsort(-ensemble_scores) + 1
            return ranks.tolist()


class SimpleMockRankingModel:
    """Mock ranking model for testing evaluation pipeline"""

    def __init__(self):
        pass

    def rank_explanations(self, query: str, explanations: List[str]) -> List[float]:
        """Rank by length (longer = better)"""
        scores = [len(exp.split()) / 50.0 for exp in explanations]
        return scores


class RandomRankingBaseline:
    """Random ranking baseline for comparison"""

    def __init__(self, seed: int = 42):
        self.seed = seed
        np.random.seed(seed)

    def rank_explanations(self, query: str, explanations: List[str]) -> List[float]:
        """Return random scores"""
        scores = np.random.random(len(explanations)).tolist()
        return scores


class LengthBasedRanker:
    """Simple baseline that ranks by text length"""

    def __init__(self, mode: str = "longer"):  # "longer" or "shorter"
        self.mode = mode

    def rank_explanations(self, query: str, explanations: List[str]) -> List[float]:
        """Rank by length"""
        lengths = [len(exp.split()) for exp in explanations]
        max_len = max(lengths) if lengths else 1

        if self.mode == "longer":
            scores = [length / max_len for length in lengths]
        else:  # shorter is better
            scores = [1.0 - (length / max_len) for length in lengths]

        return scores


if __name__ == "__main__":
    print("Testing Ranking Reward Model...")

    # Test with simple mock model (no GPU needed)
    print("\n1. Testing SimpleMockRankingModel...")
    model = SimpleMockRankingModel()

    query = "Why does ice float on water?"
    explanations = [
        "Ice is lighter.",
        "Ice is less dense than water because of its molecular structure.",
        "When water freezes, the molecules form a crystalline structure with more space, making it less dense."
    ]

    scores = model.rank_explanations(query, explanations)
    print(f"Query: {query}")
    print("Scores:")
    for exp, score in zip(explanations, scores):
        print(f"  {score:.3f}: {exp}")

    # Test with actual model (requires GPU/CPU)
    print("\n2. Testing RankingRewardModel (this may take a moment)...")
    try:
        actual_model = RankingRewardModel(
            base_model="bert-base-uncased",
            output_mode="regression"
        )
        print("Model initialized successfully")

        # Test forward pass
        dummy_input = actual_model.tokenizer(
            ["test query [SEP] test explanation"],
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        output = actual_model(**dummy_input)
        print(f"Forward pass successful, output shape: {output.shape}")

        # Test ranking
        scores = actual_model.rank_explanations(query, explanations)
        print(f"Ranking successful, scores: {[f'{s:.3f}' for s in scores]}")

    except Exception as e:
        print(f"Could not test actual model: {e}")
        print("   This is normal if you don't have the model downloaded yet")

    print("\nRanking model test complete!")
