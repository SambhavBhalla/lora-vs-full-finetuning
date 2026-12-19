"""Train and compare full fine-tuning with LoRA on the prepared IMDb splits."""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding, get_linear_schedule_with_warmup

from lora_vs_full_finetuning.models.classifier import build_classifier, count_parameters

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULT_FIELDS = [
    "run_id",
    "method",
    "model_name",
    "seed",
    "train_examples",
    "validation_examples",
    "test_examples",
    "epochs",
    "trainable_parameters",
    "total_parameters",
    "trainable_percent",
    "validation_accuracy",
    "test_accuracy",
    "training_time_seconds",
]


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _loader(dataset, collator, batch_size: int, *, shuffle: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
        num_workers=0,
        generator=generator,
    )


def _accuracy(model, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    examples = 0
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            labels = batch.pop("labels")
            logits = model(**batch).logits
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            examples += labels.size(0)
    if not examples:
        raise ValueError("Cannot calculate accuracy for an empty dataset.")
    return correct / examples


def _train_one(
    *,
    method: str,
    use_lora: bool,
    config: dict,
    splits,
    tokenizer,
    run_dir: Path,
    run_id: str,
) -> dict:
    seed = int(config["seed"])
    _seed_everything(seed)
    model = build_classifier(
        config["model_name"],
        use_lora=use_lora,
        lora_rank=int(config["lora_rank"]),
        lora_alpha=int(config["lora_alpha"]),
        lora_dropout=float(config["lora_dropout"]),
        lora_target_modules=config["lora_target_modules"],
    )
    trainable, total = count_parameters(model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    train_loader = _loader(
        splits["train"],
        collator,
        int(config["batch_size"]),
        shuffle=True,
        seed=seed,
    )
    validation_loader = _loader(
        splits["validation"], collator, int(config["batch_size"]), shuffle=False, seed=seed
    )
    test_loader = _loader(
        splits["test"], collator, int(config["batch_size"]), shuffle=False, seed=seed
    )

    epochs = int(config["epochs"])
    total_steps = len(train_loader) * epochs
    warmup_steps = int(total_steps * float(config["warmup_fraction"]))
    learning_rate = float(config["lora_learning_rate"] if use_lora else config["learning_rate"])
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=learning_rate,
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    best_accuracy = -1.0
    best_state = None
    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            scheduler.step()

        validation_accuracy = _accuracy(model, validation_loader, device)
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
        print(
            f"{method}: epoch {epoch + 1}/{epochs}, "
            f"validation accuracy={validation_accuracy:.4f}"
        )

    training_time = time.perf_counter() - started
    if best_state is None:
        raise RuntimeError(f"{method} completed no training epochs.")
    model.load_state_dict(best_state)
    method_dir = run_dir / method.replace(" ", "_")
    method_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(method_dir)
    tokenizer.save_pretrained(method_dir)

    result = {
        "run_id": run_id,
        "method": method,
        "model_name": config["model_name"],
        "seed": seed,
        "train_examples": len(splits["train"]),
        "validation_examples": len(splits["validation"]),
        "test_examples": len(splits["test"]),
        "epochs": epochs,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_percent": round(100 * trainable / total, 6),
        "validation_accuracy": round(best_accuracy, 6),
        "test_accuracy": round(_accuracy(model, test_loader, device), 6),
        "training_time_seconds": round(training_time, 2),
    }
    with (method_dir / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(result, metrics_file, indent=2)
    return result


def _append_result(csv_path: Path, result: dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as result_file:
        writer = csv.DictWriter(result_file, fieldnames=RESULT_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(result)


def _write_comparison_plot(csv_path: Path, image_path: Path, run_id: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with csv_path.open(newline="", encoding="utf-8") as result_file:
        results = [row for row in csv.DictReader(result_file) if row["run_id"] == run_id]
    if not results:
        return

    labels = [row["method"] for row in results]
    accuracies = [100 * float(row["test_accuracy"]) for row in results]
    times = [float(row["training_time_seconds"]) for row in results]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(labels, accuracies, color=["#4C72B0", "#DD8452"][: len(labels)])
    axes[0].set_ylabel("Test accuracy (%)")
    axes[0].set_title("Held-out IMDb subset")
    axes[0].tick_params(axis="x", rotation=15)
    axes[1].bar(labels, times, color=["#4C72B0", "#DD8452"][: len(labels)])
    axes[1].set_ylabel("Training time (seconds)")
    axes[1].set_title("Elapsed training time")
    axes[1].tick_params(axis="x", rotation=15)
    fig.suptitle(f"Actual reproduced results — run {run_id}")
    fig.tight_layout()
    image_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(image_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_comparison(config_path: str | Path) -> None:
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    with config_path.open(encoding="utf-8") as config_file:
        config = json.load(config_file)
    data_dir = Path(config["data_dir"])
    if not data_dir.is_absolute():
        data_dir = PROJECT_ROOT / data_dir
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Prepared data not found at {data_dir}. Run the data pipeline first."
        )
    for name in ("epochs", "batch_size", "lora_rank", "lora_alpha"):
        if int(config[name]) < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not 0 <= float(config["warmup_fraction"]) < 1:
        raise ValueError("warmup_fraction must be at least 0 and less than 1.")

    splits = load_from_disk(str(data_dir))
    required_splits = {"train", "validation", "test"}
    if not required_splits.issubset(splits):
        raise ValueError(f"Prepared data must contain splits: {sorted(required_splits)}")
    tokenizer = AutoTokenizer.from_pretrained(config["model_name"])

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output_dir = Path(config["output_dir"])
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    run_dir = output_dir / run_id
    csv_path = PROJECT_ROOT / "results" / "comparison.csv"
    image_path = PROJECT_ROOT / "results" / "comparison.png"

    methods = [("full fine-tuning", False), ("LoRA", True)]
    for method, use_lora in methods:
        print(f"Starting {method} on {len(splits['train'])} IMDb training examples.")
        result = _train_one(
            method=method,
            use_lora=use_lora,
            config=config,
            splits=splits,
            tokenizer=tokenizer,
            run_dir=run_dir,
            run_id=run_id,
        )
        _append_result(csv_path, result)
        _write_comparison_plot(csv_path, image_path, run_id)
        print(
            f"{method}: test accuracy={result['test_accuracy']:.4f}, "
            f"trainable={result['trainable_parameters']:,}/{result['total_parameters']:,}, "
            f"time={result['training_time_seconds']:.2f}s"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.json")
    args = parser.parse_args()
    run_comparison(args.config)


if __name__ == "__main__":
    main()
