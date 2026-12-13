from dataclasses import dataclass, field
from typing import Optional
from hydra.core.config_store import ConfigStore



@dataclass
class WandbConfig:
    """Wandb-specific configuration"""

    entity: str = "???"  # fill your wandb entity
    project: str = "local_adversarial_attack"


@dataclass
class BlackboxConfig:
    """Configuration for blackbox model evaluation"""

    model_name: str = "gpt4v"  # Can be gpt4v, claude, gemini, gpt_score
    batch_size: int = 1
    timeout: int = 30


@dataclass
class DataConfig:
    """Data loading configuration"""

    batch_size: int = 1
    num_samples: int = 1000
    cle_data_path: str = "resources/images/bigscale"
    tgt_data_path: str = "resources/images/target_images"
    output: str = "./Ours"


@dataclass
class OptimConfig:
    """Optimization parameters"""

    alpha: float = 1.0
    epsilon: int = 8
    steps: int = 300
    use_mca: bool = True
    num_crops: int = 5
    # SOTAttack.py: lambda in q_i = lambda_i*s_i + (1-lambda_i)*m_i.
    #   adaptive = min(r_i, 1) (original), fixed = fixed_lambda, base_only = 1, multi_only = 0,
    #   uniform = 1/(M+1)
    mix: str = "adaptive"
    fixed_lambda: float = 0.5
    # SOTAttack.py: encoder weights w_i. adaptive = N*softmax(r) (original), uniform = 1
    enc_weight: str = "adaptive"
    # SOTAttack.py: run the M + 1 source views of a step through each encoder as one batch (same loss,
    # fewer sequential passes). False = one pass per view, as in every run reported so far.
    batch_views: bool = False
    # SOTAttack.py: the base view is the whole source image instead of a random crop; the M extra views stay crops.
    full_base: bool = False
    # SOTAttack.py, with batch_views: K-Means of the target view and the M + 1 source views run together,
    # one batch per encoder (batched_kmeans.py). Same algorithm and random draws as one call per view.
    batch_kmeans: bool = False


@dataclass
class ModelConfig:
    """Model-specific parameters"""

    input_res: int = 336
    use_source_crop: bool = True
    use_target_crop: bool = True
    crop_scale: tuple = (0.5, 0.9)
    ensemble: bool = True
    device: str = "cuda:0"  # Can be "cpu", "cuda:0", "cuda:1", etc.
    backbone: list = field(
        default_factory=lambda: ["L336", "B16", "B32", "Laion"]
    )  # List of models to use: L336, B16, B32, Laion


@dataclass
class LogConfig:
    """Read-only measurement of the attack (SOTAttack.py); never changes the result."""

    lambda_log: bool = False  # per image x step x encoder: s, m, r, lambda, w
    diag_grad: bool = False  # also flip/share of sign(grad) without the multi-view term
    diag_every: int = 10  # run the gradient diagnostic every N steps


@dataclass
class MainConfig:
    """Main configuration combining all sub-configs"""

    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)
    blackbox: BlackboxConfig = field(default_factory=BlackboxConfig)
    log: LogConfig = field(default_factory=LogConfig)
    attack: str = "fgsm"  # can be [fgsm, mifgsm, pgd]
    seed: Optional[int] = 0  # null leaves PyTorch unseeded (behaviour of the first runs)


# register config for different setting
@dataclass
class Ensemble3ModelsConfig(MainConfig):
    """Configuration for ensemble_3models.py"""

    data: DataConfig = field(default_factory=lambda: DataConfig(batch_size=1))
    model: ModelConfig = field(
        default_factory=lambda: ModelConfig(
            use_source_crop=True, use_target_crop=True, backbone=["B16", "B32", "Laion"]
        )
    )


# Register configs with Hydra
cs = ConfigStore.instance()
cs.store(name="config", node=MainConfig)
cs.store(name="ensemble_3models", node=Ensemble3ModelsConfig)
