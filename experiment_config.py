"""
Comprehensive Experiment Configuration System
Supports multi-dataset, multi-model, and multi-loss function experiments
"""
import os
import json
import yaml
from dataclasses import dataclass, asdict, field
from typing import Dict, List, Optional, Any, Union
from pathlib import Path
import random


@dataclass
class DatasetConfig:
    """Configuration for a dataset"""
    name: str
    loader_module: str
    max_examples: int = 10000
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    loader_kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ModelConfig:
    """Configuration for a model"""
    name: str
    model_id: str
    model_type: str = "decoder"
    use_quantization: bool = False
    dropout: float = 0.1
    batch_size: int = 8
    learning_rate: float = 2e-5
    num_epochs: int = 10
    warmup_steps: int = 100
    weight_decay: float = 0.01
    max_length: int = 512
    trust_remote_code: bool = False
    model_kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainingConfig:
    """General training configuration"""
    seed: int = 42
    output_dir: str = "experiments"
    use_cuda: bool = True
    use_wandb: bool = False
    use_tensorboard: bool = True
    gradient_accumulation_steps: int = 1
    val_frequency: int = 1
    val_subset_size: int = 1000
    save_best_model: bool = True
    save_checkpoints: bool = False
    checkpoint_frequency: int = 5
    num_workers: int = 4
    pin_memory: bool = True


@dataclass
class ExperimentConfig:
    """Complete experiment configuration"""
    name: str
    description: str = ""
    datasets: List[DatasetConfig] = field(default_factory=list)
    models: List[ModelConfig] = field(default_factory=list)
    loss_functions: List[str] = field(default_factory=lambda: ['mse', 'listnet', 'ranknet'])
    training: TrainingConfig = field(default_factory=TrainingConfig)
    run_parallel: bool = False
    max_parallel_jobs: int = 2
    tags: List[str] = field(default_factory=list)


# Predefined dataset configurations
DATASET_CONFIGS = {
    "gsm8k": DatasetConfig(
        name="gsm8k",
        loader_module="gsm8k_loader",
        max_examples=5000,
        loader_kwargs={}
    ),
    "math_dataset": DatasetConfig(
        name="math_dataset",
        loader_module="math_dataset_loader",
        max_examples=3000,
        loader_kwargs={}
    ),
    "mathqa": DatasetConfig(
        name="mathqa",
        loader_module="mathqa_loader",
        max_examples=8000,
        loader_kwargs={}
    ),
    "constitutional_ai": DatasetConfig(
        name="constitutional_ai",
        loader_module="constitutional_ai_loader",
        max_examples=2000,
        loader_kwargs={}
    ),
    "openassistant": DatasetConfig(
        name="openassistant",
        loader_module="openassistant_loader",
        max_examples=5000,
        loader_kwargs={}
    ),
    "webgpt": DatasetConfig(
        name="webgpt",
        loader_module="webgpt_loader",
        max_examples=3000,
        loader_kwargs={}
    ),
    "instructgpt": DatasetConfig(
        name="instructgpt",
        loader_module="instructgpt_loader",
        max_examples=8000,
        loader_kwargs={}
    ),
    "codexglue": DatasetConfig(
        name="codexglue",
        loader_module="codexglue_loader",
        max_examples=3000,
        loader_kwargs={}
    ),
    "scigen": DatasetConfig(
        name="scigen",
        loader_module="scigen_loader",
        max_examples=2000,
        loader_kwargs={}
    ),
    "commonsenseqa": DatasetConfig(
        name="commonsenseqa",
        loader_module="commonsenseqa_loader",
        max_examples=5000,
        loader_kwargs={}
    ),
    "ds_critique": DatasetConfig(
        name="ds_critique",
        loader_module="ds_critique_loader",
        max_examples=2000,
        loader_kwargs={}
    ),
    "esnli": DatasetConfig(
        name="esnli",
        loader_module="esnli_loader",
        max_examples=5000,
        loader_kwargs={}
    ),
    "chaosnli": DatasetConfig(
        name="chaosnli",
        loader_module="chaosnli_loader",
        max_examples=2000,
        loader_kwargs={}
    )
}


# Predefined model configurations
MODEL_CONFIGS = {
    "bert_base": ModelConfig(
        name="bert_base",
        model_id="bert-base-uncased",
        model_type="encoder",
        batch_size=16,
        learning_rate=2e-5,
        num_epochs=10
    ),
    "roberta_large": ModelConfig(
        name="roberta_large",
        model_id="roberta-large",
        model_type="encoder",
        batch_size=8,
        learning_rate=1e-5,
        num_epochs=8
    ),
    "qwen2.5_7b": ModelConfig(
        name="qwen2.5_7b",
        model_id="Qwen/Qwen2.5-7B-Instruct",
        model_type="decoder",
        use_quantization=True,
        batch_size=4,
        learning_rate=1e-5,
        num_epochs=5,
        trust_remote_code=True
    ),
    "mistral_nemo_12b": ModelConfig(
        name="mistral_nemo_12b",
        model_id="mistralai/Mistral-Nemo-Instruct-2407",
        model_type="decoder",
        use_quantization=True,
        batch_size=2,
        learning_rate=5e-6,
        num_epochs=3
    ),
    "llama3.2_8b": ModelConfig(
        name="llama3.2_8b",
        model_id="meta-llama/Llama-3.2-8B-Instruct",
        model_type="decoder",
        use_quantization=True,
        batch_size=4,
        learning_rate=1e-5,
        num_epochs=5
    ),
    "llama3.2_3b": ModelConfig(
        name="llama3.2_3b",
        model_id="meta-llama/Llama-3.2-3B-Instruct",
        model_type="decoder",
        use_quantization=False,
        batch_size=8,
        learning_rate=2e-5,
        num_epochs=8
    ),
    "gemma2_9b": ModelConfig(
        name="gemma2_9b",
        model_id="google/gemma-2-9b-it",
        model_type="decoder",
        use_quantization=True,
        batch_size=4,
        learning_rate=1e-5,
        num_epochs=5
    ),
    "phi3.5_mini": ModelConfig(
        name="phi3.5_mini",
        model_id="microsoft/Phi-3.5-mini-instruct",
        model_type="decoder",
        use_quantization=False,
        batch_size=8,
        learning_rate=2e-5,
        num_epochs=10
    ),
    "t5_base": ModelConfig(
        name="t5_base",
        model_id="t5-base",
        model_type="encoder-decoder",
        batch_size=16,
        learning_rate=3e-4,
        num_epochs=8
    ),
    "flan_t5_large": ModelConfig(
        name="flan_t5_large",
        model_id="google/flan-t5-large",
        model_type="encoder-decoder",
        batch_size=8,
        learning_rate=1e-4,
        num_epochs=6
    )
}


# Predefined experiment templates
EXPERIMENT_TEMPLATES = {
    "math_reasoning": ExperimentConfig(
        name="math_reasoning_study",
        description="Study of ranking models on mathematical reasoning datasets",
        datasets=[
            DATASET_CONFIGS["gsm8k"],
            DATASET_CONFIGS["math_dataset"],
            DATASET_CONFIGS["mathqa"]
        ],
        models=[
            MODEL_CONFIGS["bert_base"],
            MODEL_CONFIGS["roberta_large"],
            MODEL_CONFIGS["qwen2.5_7b"],
            MODEL_CONFIGS["llama3.2_3b"]
        ],
        loss_functions=["mse", "listnet", "ranknet", "approxndcg"],
        tags=["math", "reasoning", "comparison"]
    ),

    "rlhf_comparison": ExperimentConfig(
        name="rlhf_comparison",
        description="Comparison of ranking models on real RLHF datasets",
        datasets=[
            DATASET_CONFIGS["constitutional_ai"],
            DATASET_CONFIGS["openassistant"],
            DATASET_CONFIGS["webgpt"],
            DATASET_CONFIGS["instructgpt"]
        ],
        models=[
            MODEL_CONFIGS["roberta_large"],
            MODEL_CONFIGS["qwen2.5_7b"],
            MODEL_CONFIGS["mistral_nemo_12b"]
        ],
        loss_functions=["mse", "listnet", "ranknet", "bradley_terry"],
        tags=["rlhf", "comparison", "human_feedback"]
    ),

    "code_science": ExperimentConfig(
        name="code_science_analysis",
        description="Analysis on code and scientific explanation tasks",
        datasets=[
            DATASET_CONFIGS["codexglue"],
            DATASET_CONFIGS["scigen"],
            DATASET_CONFIGS["commonsenseqa"]
        ],
        models=[
            MODEL_CONFIGS["bert_base"],
            MODEL_CONFIGS["t5_base"],
            MODEL_CONFIGS["llama3.2_3b"]
        ],
        loss_functions=["mse", "listnet", "listmle"],
        tags=["code", "science", "explanation"]
    ),

    "comprehensive": ExperimentConfig(
        name="comprehensive_ranking",
        description="Comprehensive comparison across all datasets and models",
        datasets=list(DATASET_CONFIGS.values()),
        models=[
            MODEL_CONFIGS["bert_base"],
            MODEL_CONFIGS["roberta_large"],
            MODEL_CONFIGS["qwen2.5_7b"],
            MODEL_CONFIGS["llama3.2_3b"],
            MODEL_CONFIGS["phi3.5_mini"]
        ],
        loss_functions=["mse", "listnet", "ranknet"],
        tags=["comprehensive", "all_datasets", "all_models"]
    ),

    "quick_demo": ExperimentConfig(
        name="quick_demo",
        description="Quick demonstration with smaller datasets and models",
        datasets=[
            DATASET_CONFIGS["gsm8k"],
            DATASET_CONFIGS["constitutional_ai"]
        ],
        models=[
            ModelConfig(
                name="bert_base",
                model_id="bert-base-uncased",
                model_type="encoder",
                batch_size=16,
                learning_rate=2e-5,
                num_epochs=3
            ),
            ModelConfig(
                name="phi3.5_mini",
                model_id="microsoft/Phi-3.5-mini-instruct",
                model_type="decoder",
                use_quantization=False,
                batch_size=8,
                learning_rate=2e-5,
                num_epochs=3
            )
        ],
        loss_functions=["mse", "listnet"],
        training=TrainingConfig(val_subset_size=100),
        tags=["demo", "quick"]
    )
}


def load_config(config_path: Union[str, Path]) -> ExperimentConfig:
    """Load experiment configuration from file"""
    config_path = Path(config_path)

    if config_path.suffix == '.json':
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
    elif config_path.suffix in ['.yml', '.yaml']:
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
    else:
        raise ValueError(f"Unsupported config format: {config_path.suffix}")

    return ExperimentConfig(**config_dict)


def save_config(config: ExperimentConfig, output_path: Union[str, Path]):
    """Save experiment configuration to file"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    config_dict = asdict(config)

    if output_path.suffix == '.json':
        with open(output_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
    elif output_path.suffix in ['.yml', '.yaml']:
        with open(output_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False, indent=2)
    else:
        raise ValueError(f"Unsupported config format: {output_path.suffix}")


def create_experiment_config(
    name: str,
    datasets: List[str],
    models: List[str],
    loss_functions: List[str] = None,
    **kwargs
) -> ExperimentConfig:
    """Create experiment configuration from dataset and model names"""
    if loss_functions is None:
        loss_functions = ["mse", "listnet"]

    dataset_configs = [DATASET_CONFIGS[ds] for ds in datasets]
    model_configs = [MODEL_CONFIGS[m] for m in models]

    return ExperimentConfig(
        name=name,
        datasets=dataset_configs,
        models=model_configs,
        loss_functions=loss_functions,
        **kwargs
    )


def generate_experiment_combinations(
    datasets: List[str],
    models: List[str],
    loss_functions: List[str] = None,
    name_prefix: str = "exp"
) -> List[ExperimentConfig]:
    """Generate all combinations of experiments"""
    if loss_functions is None:
        loss_functions = ["mse"]

    configs = []
    for i, dataset in enumerate(datasets):
        for j, model in enumerate(models):
            for k, loss_fn in enumerate(loss_functions):
                config = create_experiment_config(
                    name=f"{name_prefix}_{dataset}_{model}_{loss_fn}",
                    datasets=[dataset],
                    models=[model],
                    loss_functions=[loss_fn],
                    description=f"{dataset} with {model} using {loss_fn} loss"
                )
                configs.append(config)

    return configs


def print_experiment_summary(config: ExperimentConfig):
    """Print a summary of the experiment configuration"""
    print(f"\n{'='*60}")
    print(f"EXPERIMENT: {config.name}")
    print(f"Description: {config.description}")
    print(f"{'='*60}")

    print(f"\nDatasets ({len(config.datasets)}):")
    for ds in config.datasets:
        print(f"  - {ds.name} (max_examples: {ds.max_examples})")

    print(f"\nModels ({len(config.models)}):")
    for model in config.models:
        quant_str = " (quantized)" if model.use_quantization else ""
        print(f"  - {model.name}{quant_str}")

    print(f"\nLoss Functions: {', '.join(config.loss_functions)}")

    print(f"\nTraining Configuration:")
    if config.models:
        print(f"  - Epochs: {config.models[0].num_epochs}")
        print(f"  - Batch size: {config.models[0].batch_size}")
        print(f"  - Learning rate: {config.models[0].learning_rate}")
    else:
        print(f"  - Epochs: N/A")
        print(f"  - Batch size: N/A")
        print(f"  - Learning rate: N/A")
    print(f"  - CUDA: {config.training.use_cuda}")
    print(f"  - Weights & Biases: {config.training.use_wandb}")

    print(f"\nTotal combinations: {len(config.datasets) * len(config.models) * len(config.loss_functions)}")
    print(f"Estimated total experiments: {len(config.datasets) * len(config.models) * len(config.loss_functions)}")
    print(f"{'='*60}\n")


def validate_config(config: ExperimentConfig) -> List[str]:
    """Validate experiment configuration and return list of warnings"""
    warnings = []

    # Check if datasets exist
    for ds in config.datasets:
        if ds.name not in DATASET_CONFIGS:
            warnings.append(f"Unknown dataset: {ds.name}")

    # Check if models exist
    for model in config.models:
        if model.name not in MODEL_CONFIGS:
            warnings.append(f"Unknown model: {model.name}")

    # Check loss functions
    valid_losses = ["mse", "listnet", "ranknet", "listmle", "approxndcg", "bradley_terry", "plackett_luce"]
    for loss_fn in config.loss_functions:
        if loss_fn not in valid_losses:
            warnings.append(f"Unknown loss function: {loss_fn}")

    # Check memory requirements
    for model in config.models:
        if "12b" in model.name.lower() and not model.use_quantization:
            warnings.append(f"Large model {model.name} without quantization may exceed memory")

        if model.batch_size > 8 and model.use_quantization:
            warnings.append(f"Large batch size {model.batch_size} with quantization for {model.name}")

    return warnings


if __name__ == "__main__":
    # Test the configuration system
    print("Testing Experiment Configuration System")

    # Load a template
    config = EXPERIMENT_TEMPLATES["math_reasoning"]
    print_experiment_summary(config)

    # Validate config
    warnings = validate_config(config)
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"  - {warning}")

    # Create a custom config
    custom_config = create_experiment_config(
        name="custom_test",
        datasets=["gsm8k", "commonsenseqa"],
        models=["bert_base", "qwen2.5_7b"],
        loss_functions=["mse", "listnet", "bradley_terry"],
        description="Custom test experiment"
    )
    print_experiment_summary(custom_config)

    # Save and load config
    save_config(custom_config, "test_config.json")
    loaded_config = load_config("test_config.json")
    print(f"\nLoaded config name: {loaded_config.name}")

    # Clean up
    if os.path.exists("test_config.json"):
        os.remove("test_config.json")