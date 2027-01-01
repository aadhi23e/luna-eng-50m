"""Single-GPU FP16 pretraining for Luna English 50M."""

import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import yaml

from luna_eng_50m.model import LunaEnglish50M, ModelConfig
from luna_eng_50m.training.checkpoint import (
    load_checkpoint,
    prune_checkpoints,
    save_checkpoint,
)
from luna_eng_50m.training.dataset import TokenShardDataset
from luna_eng_50m.training.metrics import (
    MetricsLogger,
    get_resource_metrics,
)
from luna_eng_50m.training.sampler import ResumableBatchSampler

def load_model_config(path: str) -> ModelConfig:
    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Model configuration not found: {config_path}"
        )

    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)

    if not isinstance(raw_config, dict) or "model" not in raw_config:
        raise ValueError("Model YAML must contain a 'model' section.")

    model_data = raw_config["model"]

    required_fields = (
        "vocab_size",
        "hidden_size",
        "num_layers",
        "num_heads",
        "intermediate_size",
        "max_seq_len",
        "rope_theta",
        "norm_eps",
        "dropout",
    )

    missing = [
        key for key in required_fields
        if key not in model_data
    ]

    if missing:
        raise ValueError(
            f"Missing model configuration fields: {missing}"
        )

    return ModelConfig(
        **{
            key: model_data[key]
            for key in required_fields
        }
    )


def make_scheduler(
    optimizer,
    total_steps: int,
    warmup_ratio: float,
    min_lr_ratio: float,
):
    warmup_steps = max(1, int(total_steps * warmup_ratio))

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps

        progress = (step - warmup_steps) / max(
            1,
            total_steps - warmup_steps,
        )
        progress = min(1.0, max(0.0, progress))

        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        schedule,
    )


@torch.no_grad()
def evaluate(
    model,
    loader,
    device: torch.device,
    batches: int,
) -> float:
    model.eval()

    total_loss = 0.0
    count = 0

    for index, (input_ids, targets) in enumerate(loader):
        if index >= batches:
            break

        input_ids = input_ids.to(
            device,
            non_blocking=True,
        )
        targets = targets.to(
            device,
            non_blocking=True,
        )

        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=device.type == "cuda",
        ):
            _, loss = model(input_ids, targets)

        if loss is not None and torch.isfinite(loss):
            total_loss += loss.item()
            count += 1

    model.train()

    if count == 0:
        raise RuntimeError("Validation produced no valid batches.")

    return total_loss / count


def train(
    config: dict,
    resume: bool = False,
    max_steps: int | None = None,
) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. This training configuration "
            "requires your NVIDIA GPU."
        )

    if torch.cuda.device_count() < 1:
        raise RuntimeError("No CUDA GPU detected.")

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)

    torch.manual_seed(config["training"]["seed"])
    torch.cuda.manual_seed_all(config["training"]["seed"])

    torch.set_num_threads(
        min(8, torch.get_num_threads())
    )

    training = config["training"]
    data_config = config["data"]
    checkpoint_config = config["checkpoint"]
    evaluation_config = config["evaluation"]
    optimizer_config = config["optimizer"]
    scheduler_config = config["scheduler"]

    sequence_length = data_config["sequence_length"]
    micro_batch_size = training["micro_batch_size"]
    target_global_tokens = training["target_global_tokens"]

    accumulation_steps = max(
        1,
        target_global_tokens
        // (micro_batch_size * sequence_length),
    )

    print("=" * 65)
    print("LUNA ENGLISH 50M — PRETRAINING")
    print("=" * 65)
    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "GPU memory:",
        round(
            torch.cuda.get_device_properties(0).total_memory
            / (1024 ** 3),
            2,
        ),
        "GB",
    )
    print("Precision: FP16")
    print("Microbatch:", micro_batch_size)
    print("Gradient accumulation:", accumulation_steps)
    print(
        "Tokens per optimizer update:",
        micro_batch_size * sequence_length * accumulation_steps,
    )
    print("=" * 65)

    train_dataset = TokenShardDataset(
        data_config["train_directory"],
        sequence_length,
    )

    validation_dataset = TokenShardDataset(
        data_config["validation_directory"],
        sequence_length,
    )

    sampler = ResumableBatchSampler(
        dataset_size=len(train_dataset),
        batch_size=micro_batch_size,
        seed=training["seed"],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=sampler,
        num_workers=0,
        pin_memory=True,
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=micro_batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    model_config = load_model_config(
        config["model_config"]
    )

    if sequence_length > model_config.max_seq_len:
        raise ValueError(
            f"Training sequence length {sequence_length} exceeds "
            f"model maximum sequence length {model_config.max_seq_len}."
        )

    model = LunaEnglish50M(model_config).to(device)

    actual_parameters = model.num_parameters

    if actual_parameters != 46_150_144:
        raise RuntimeError(
            f"Unexpected model parameter count: {actual_parameters:,}"
        )

    print(f"Model parameters: {actual_parameters:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=optimizer_config["learning_rate"],
        betas=tuple(optimizer_config["betas"]),
        eps=optimizer_config["eps"],
        weight_decay=optimizer_config["weight_decay"],
    )

    epochs = training["epochs"]

    steps_per_epoch = math.ceil(
        len(train_loader) / accumulation_steps
    )

    total_steps = steps_per_epoch * epochs

    min_lr_ratio = (
        optimizer_config["min_learning_rate"]
        / optimizer_config["learning_rate"]
    )

    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError("min_learning_rate must be between 0 and learning_rate.")

    scheduler = make_scheduler(
        optimizer,
        total_steps,
        scheduler_config["warmup_ratio"],
        min_lr_ratio,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=True,
    )

    checkpoint_directory = Path(
        checkpoint_config["directory"]
    )

    metrics_path = Path("runs/pretraining/metrics.csv")
    metrics = MetricsLogger(metrics_path)

    step = 0
    epoch = 0
    tokens_seen = 0

    latest_checkpoint = checkpoint_directory / "latest.pt"

    if resume:
        if not latest_checkpoint.exists():
            raise FileNotFoundError(
                f"No checkpoint found: {latest_checkpoint}"
            )

        restored = load_checkpoint(
            latest_checkpoint,
            model,
            optimizer,
            scheduler,
            scaler,
            sampler,
            device,
        )

        step = restored["step"]
        epoch = restored["epoch"]
        tokens_seen = restored["tokens_seen"]

        print(
            f"Resumed checkpoint: step={step}, epoch={epoch}, "
            f"tokens_seen={tokens_seen:,}"
        )

    model.train()

    try:
        while epoch < epochs and (
            max_steps is None or step < max_steps
        ):
            if sampler.position >= sampler.dataset_size:
                epoch += 1

                if epoch >= epochs:
                    break

                sampler.reset()

                print(f"\nStarting epoch {epoch + 1}/{epochs}")

            optimizer.zero_grad(set_to_none=True)

            start_time = time.perf_counter()
            group = []

            iterator = iter(train_loader)

            for _ in range(accumulation_steps):
                try:
                    group.append(next(iterator))
                except StopIteration:
                    break

            if not group:
                continue

            accumulated_loss = 0.0

            for input_ids, targets in group:
                input_ids = input_ids.to(
                    device,
                    non_blocking=True,
                )
                targets = targets.to(
                    device,
                    non_blocking=True,
                )

                with torch.amp.autocast(
                    device_type="cuda",
                    dtype=torch.float16,
                ):
                    _, loss = model(input_ids, targets)

                    if loss is None:
                        raise RuntimeError("Model returned no loss.")

                    scaled_loss = loss / len(group)

                scaler.scale(scaled_loss).backward()
                accumulated_loss += loss.detach().item()

            scaler.unscale_(optimizer)

            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                training["max_grad_norm"],
            )

            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            step += 1

            tokens_this_step = (
                len(group)
                * micro_batch_size
                * sequence_length
            )

            tokens_seen += tokens_this_step

            if device.type == "cuda":
                torch.cuda.synchronize(device)

            elapsed = max(
                time.perf_counter() - start_time,
                1e-9,
            )

            train_loss = accumulated_loss / len(group)

            validation_loss = ""

            if (
                step % evaluation_config["every_steps"] == 0
                or step == 1
            ):
                validation_loss = evaluate(
                    model,
                    validation_loader,
                    device,
                    evaluation_config["validation_batches"],
                )

            learning_rate = optimizer.param_groups[0]["lr"]

            resource_metrics = get_resource_metrics(device)

            values = {
                "step": step,
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": validation_loss,
                "learning_rate": learning_rate,
                "tokens_seen": tokens_seen,
                "tokens_per_second": tokens_this_step / elapsed,
                "steps_per_second": 1.0 / elapsed,
                "grad_norm": float(grad_norm),
                "step_time_seconds": elapsed,
                **resource_metrics,
            }

            metrics.log(values)

            val_display = (
                f"{validation_loss:.4f}"
                if isinstance(validation_loss, float)
                else "not scheduled"
            )

            print(
                f"step {step:7d}/{total_steps} | "
                f"epoch {epoch + 1}/{epochs} | "
                f"loss {train_loss:.4f} | "
                f"val {val_display} | "
                f"lr {learning_rate:.2e} | "
                f"tok/s {tokens_this_step / elapsed:.0f} | "
                f"GPU {resource_metrics['gpu_memory_reserved_mb']:.0f} MB | "
                f"RAM {resource_metrics['ram_used_mb']:.0f} MB"
            )

            if step % checkpoint_config["save_every_steps"] == 0:
                save_checkpoint(
                    checkpoint_directory,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    sampler,
                    step,
                    epoch,
                    tokens_seen,
                    config,
                )

                prune_checkpoints(
                    checkpoint_directory,
                    checkpoint_config["keep_last"],
                )

                print("Checkpoint saved.")

        save_checkpoint(
            checkpoint_directory,
            model,
            optimizer,
            scheduler,
            scaler,
            sampler,
            step,
            epoch,
            tokens_seen,
            config,
        )

        print("\nTraining completed.")
        print("Final step:", step)
        print("Total tokens seen:", f"{tokens_seen:,}")
        print("Metrics:", metrics_path)
        print("Checkpoint:", latest_checkpoint)

    finally:
        metrics.close()
        train_dataset.close()
        validation_dataset.close()