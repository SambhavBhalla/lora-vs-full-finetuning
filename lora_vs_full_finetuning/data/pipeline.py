"""Load, split, tokenize, and persist the IMDb dataset."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DataConfig:
    dataset_name: str = "stanfordnlp/imdb"
    model_name: str = "distilbert-base-uncased"
    validation_fraction: float = 0.1
    train_samples: int | None = 2000
    validation_samples: int | None = 500
    test_samples: int | None = 500
    max_length: int = 256
    seed: int = 42
    output_dir: str = "data/processed/imdb"

    def __post_init__(self) -> None:
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1.")
        if self.max_length < 1:
            raise ValueError("max_length must be positive.")
        for name in ("train_samples", "validation_samples", "test_samples"):
            size = getattr(self, name)
            if size is not None and size < 1:
                raise ValueError(f"{name} must be positive or null.")


def read_config(path: str | Path) -> DataConfig:
    """Read dataset settings from a JSON file."""
    with Path(path).open(encoding="utf-8") as config_file:
        return DataConfig(**json.load(config_file))


def _limit_split(dataset: Any, size: int | None, seed: int) -> Any:
    if size is None or size >= len(dataset):
        return dataset
    return dataset.shuffle(seed=seed).select(range(size))


def create_splits(dataset: Any, config: DataConfig) -> dict[str, Any]:
    """Create reproducible train, validation, and test splits and subsets."""
    if "train" not in dataset or "test" not in dataset:
        raise ValueError("IMDb dataset must contain 'train' and 'test' splits.")

    training = dataset["train"]
    if "text" not in training.column_names or "label" not in training.column_names:
        raise ValueError("IMDb examples must contain 'text' and 'label' columns.")

    train_validation = training.train_test_split(
        test_size=config.validation_fraction,
        seed=config.seed,
        stratify_by_column="label",
    )
    return {
        "train": _limit_split(train_validation["train"], config.train_samples, config.seed),
        "validation": _limit_split(
            train_validation["test"], config.validation_samples, config.seed + 1
        ),
        "test": _limit_split(dataset["test"], config.test_samples, config.seed + 2),
    }


def prepare_imdb_data(config: DataConfig) -> Any:
    """Download IMDb, prepare consistent tokenized splits, and save them to disk."""
    from datasets import DatasetDict, load_dataset
    from transformers import AutoTokenizer

    dataset = load_dataset(config.dataset_name)
    splits = create_splits(dataset, config)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=config.max_length,
        )

    tokenized = DatasetDict(
        {
            split_name: split.map(
                tokenize_batch,
                batched=True,
                remove_columns=["text"],
            )
            for split_name, split in splits.items()
        }
    )
    tokenized.save_to_disk(config.output_dir)
    return tokenized


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/imdb.json")
    args = parser.parse_args()
    config = read_config(args.config)
    prepare_imdb_data(config)
    print(f"Prepared tokenized IMDb splits at {config.output_dir}")


if __name__ == "__main__":
    main()
