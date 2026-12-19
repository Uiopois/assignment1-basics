import argparse
import importlib
import logging
import re
import time
from pathlib import Path
from typing import Literal, Self
from .config import Config

import numpy as np
import swanlab
import torch
import yaml
from pydantic import AliasChoices, BaseModel, Field

logger = logging.getLogger(__name__)

def _load_training_components():
    """Keep CLI/config usable before all assignment components are present."""
    prefix = f"{__package__}." if __package__ else ""
    modules = {}
    for name in ("functional", "networks", "optimizer", "utils"):
        try:
            modules[name] = importlib.import_module(prefix + name)
        except ModuleNotFoundError as exc:
            if exc.name != prefix + name:
                raise
            raise ModuleNotFoundError(
                f"Missing training component {prefix + name!r}. Place the assignment's "
                "functional.py, networks.py, optimizer.py and utils.py beside train.py, "
                "or run train as a module in the package containing those files."
            ) from exc
    return modules


@torch.no_grad()
def evaluate(model, dataset, config, load_batch, loss_fn) -> float:
    """Average validation loss without changing training mode or RNG."""
    device = torch.device(config.model.device)
    was_training = model.training
    losses = []
    cuda_devices = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else torch.cuda.current_device()]
    numpy_rng_state = np.random.get_state()
    model.eval()
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            for _ in range(config.training.eval_batches):
                x, y = load_batch(
                    dataset, config.training.batch_size,
                    config.model.context_length, device,
                )
                losses.append(loss_fn(model(x), y).item())
    finally:
        model.train(was_training)
        np.random.set_state(numpy_rng_state)
    return float(np.mean(losses))


def train(config: Config | str | Path):
    """Train with SwanLab; checkpoint iterations count completed updates.

    Each invocation creates a new experiment, including when resuming a model.
    Token datasets are flat uint16 arrays, read with np.memmap.
    """
    if isinstance(config, (str, Path)):
        config = Config.from_yaml(config)
    if not isinstance(config, Config):
        raise TypeError("config must be a Config object or a YAML path")

    components = _load_training_components()
    loss_fn = components["functional"].cross_entropy_loss
    TransformerLM = components["networks"].TransformerLM
    AdamW = components["optimizer"].AdamW
    utils = components["utils"]
    device = torch.device(config.model.device)
    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = TransformerLM(
        vocab_size=config.model.vocab_size,
        context_length=config.model.context_length,
        num_layers=config.model.num_layers,
        hidden_dim=config.model.hidden_dim,
        inner_dim=config.model.inner_dim,
        num_heads=config.model.num_heads,
        theta=config.model.theta,
        device=device,
        dtype=getattr(torch, config.model.dtype),
    )
    optimizer = AdamW(
        model.parameters(), lr=config.optimizer.learning_rate,
        weight_decay=config.optimizer.weight_decay,
        betas=(config.optimizer.beta1, config.optimizer.beta2),
        eps=config.optimizer.eps,
    )

    checkpoint_regex = re.compile(r"checkpoint_(\d+)\.pt")
    checkpoints = [
        (int(match.group(1)), file)
        for file in output_dir.iterdir()
        if file.is_file() and (match := checkpoint_regex.fullmatch(file.name))
    ]
    current_iteration = 0
    if checkpoints:
        _, checkpoint_path = max(checkpoints, key=lambda item: item[0])
        current_iteration = utils.load_checkpoint(checkpoint_path, model, optimizer)
        logger.info("Resuming after %s completed updates", current_iteration)
    else:
        model._reset_params()
    if not 0 <= current_iteration < config.training.total_iterations:
        raise ValueError("Checkpoint iteration must be below total_iterations")
    config.to_yaml(output_dir / "config.yaml")

    datasets = []
    for path in (config.training.train_data, config.training.val_data):
        dataset = np.memmap(path, dtype=np.uint16, mode="r")
        if len(dataset) <= config.model.context_length:
            raise ValueError(f"Dataset {path!r} needs more than context_length tokens")
        datasets.append(dataset)
    train_dataset, val_dataset = datasets

    swanlab.init(
        project=config.training.swanlab_project,
        experiment_name=config.training.swanlab_experiment_name,
        config=config.model_dump(),
        logdir=str(output_dir / "swanlog"),
        mode=config.training.swanlab_mode,
    )
    try:
        model.train()
        tokens_per_batch = config.training.batch_size * config.model.context_length
        total_tokens = current_iteration * tokens_per_batch
        interval_updates = 0
        interval_loss = 0.0
        start_time = time.perf_counter()
        interval_start = start_time
        save_interval = config.training.save_step or config.training.checkpoint_interval

        for iteration in range(current_iteration + 1, config.training.total_iterations + 1):
            optimizer.zero_grad()
            lr = utils.get_lr_cosine_schedule(
                iteration, config.optimizer.learning_rate, 0.0,
                config.training.warmup_iterations,
                config.training.cosine_cycle_iterations,
            )
            for param_group in optimizer.param_groups:
                # The original custom optimizer may use alpha instead of lr.
                param_group["alpha" if "alpha" in param_group else "lr"] = lr
            x, y = utils.load_batch(
                train_dataset, config.training.batch_size,
                config.model.context_length, device,
            )
            loss = loss_fn(model(x), y)
            loss.backward()
            utils.gradient_clipping(model.parameters(), config.training.max_l2_norm)
            optimizer.step()
            interval_loss += loss.item()
            interval_updates += 1
            total_tokens += tokens_per_batch
            is_last = iteration == config.training.total_iterations
            metrics = {}

            if iteration % config.training.log_step == 0 or is_last:
                now = time.perf_counter()
                elapsed = max(now - interval_start, 1e-12)
                metrics.update({
                    "train/loss": interval_loss / interval_updates,
                    "train/iteration": iteration,
                    "train/lr": lr,
                    "train/batch_per_sec": interval_updates / elapsed,
                    "train/tokens_per_sec": interval_updates * tokens_per_batch / elapsed,
                    "train/total_tokens": total_tokens,
                })
                logger.info("Iteration %s: train loss = %.4f", iteration, metrics["train/loss"])
                interval_updates = 0
                interval_loss = 0.0
                interval_start = now

            if iteration % config.training.eval_step == 0 or is_last:
                metrics["val/loss"] = evaluate(model, val_dataset, config, utils.load_batch, loss_fn)
                logger.info("Iteration %s: validation loss = %.4f", iteration, metrics["val/loss"])

            if metrics:
                metrics["time/elapsed_seconds"] = time.perf_counter() - start_time
                swanlab.log(metrics, step=iteration)

            if iteration % save_interval == 0 or is_last:
                utils.save_checkpoint(model, optimizer, iteration, output_dir / f"checkpoint_{iteration}.pt")
    except BaseException as exc:
        swanlab.finish(state="crashed", error=str(exc))
        raise
    else:
        swanlab.finish()


def main():
    parser = argparse.ArgumentParser(description="Train a Transformer LM with SwanLab tracking")
    parser.add_argument("--config", required=True, help="Path to the YAML configuration")
    parser.add_argument("--swanlab-mode", choices=("online", "offline", "local", "disabled"))
    args = parser.parse_args()
    config = Config.from_yaml(args.config)
    if args.swanlab_mode is not None:
        config.training.swanlab_mode = args.swanlab_mode
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train(config)


if __name__ == "__main__":
    main()
