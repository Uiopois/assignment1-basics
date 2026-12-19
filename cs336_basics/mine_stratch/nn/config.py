from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel
from pydantic import AliasChoices, BaseModel, Field
from typing import Literal



class ModelConfig(BaseModel):
    vocab_size: int
    context_length: int
    num_layers: int
    hidden_dim: int
    inner_dim: int
    num_heads: int
    theta: float
    device: str = "cpu"
    dtype: str = "float32"


class OptimizerConfig(BaseModel):
    learning_rate: float
    weight_decay: float
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8


class TrainingConfig(BaseModel):
    batch_size: int = Field(gt=0)
    total_iterations: int = Field(gt=0)
    warmup_iterations: int
    cosine_cycle_iterations: int
    max_l2_norm: float
    checkpoint_interval: int = Field(default=500, gt=0)
    output_dir: str
    train_data: str
    val_data: str
    # Legacy save_step overrides checkpoint_interval when explicitly supplied.
    save_step: int | None = Field(default=None, gt=0)
    swanlab_project: str = Field(
        default="transformer-lm",
        validation_alias=AliasChoices("swanlab_project", "wandb_project"),
    )
    swanlab_experiment_name: str | None = Field(
        default=None,
        validation_alias=AliasChoices("swanlab_experiment_name", "wandb_run_name"),
    )
    swanlab_mode: Literal["online", "offline", "local", "disabled"] = "online"
    log_step: int = Field(default=50, gt=0)
    eval_step: int = Field(default=500, gt=0)
    eval_batches: int = Field(default=20, gt=0)


class Config(BaseModel):
    model: ModelConfig
    optimizer: OptimizerConfig
    training: TrainingConfig

    @classmethod
    def from_yaml(cls, path: str | Path) -> Self:
        with open(path, encoding="utf-8") as f:
            return cls.model_validate(yaml.safe_load(f))

    def to_yaml(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(self.model_dump(), f, allow_unicode=True, sort_keys=False)

