import random
import unittest
from pathlib import Path

from lora_vs_full_finetuning.data.pipeline import DataConfig, create_splits, read_config


class FakeSplit:
    def __init__(self, examples):
        self.examples = examples
        self.column_names = ["text", "label"]

    def __len__(self):
        return len(self.examples)

    def train_test_split(self, test_size, seed, stratify_by_column):
        self.split_arguments = (test_size, seed, stratify_by_column)
        midpoint = len(self.examples) - round(len(self.examples) * test_size)
        return {
            "train": FakeSplit(self.examples[:midpoint]),
            "test": FakeSplit(self.examples[midpoint:]),
        }

    def shuffle(self, seed):
        self.shuffle_seed = seed
        examples = random.Random(seed).sample(self.examples, len(self.examples))
        return FakeSplit(examples)

    def select(self, indices):
        return FakeSplit([self.examples[index] for index in indices])


class DataPipelineTests(unittest.TestCase):
    def test_create_splits_uses_seed_and_configured_limits(self):
        dataset = {
            "train": FakeSplit([{"text": str(index), "label": index % 2} for index in range(20)]),
            "test": FakeSplit([{"text": str(index), "label": index % 2} for index in range(8)]),
        }
        config = DataConfig(
            validation_fraction=0.25,
            train_samples=5,
            validation_samples=3,
            test_samples=2,
            seed=13,
        )

        splits = create_splits(dataset, config)

        self.assertEqual({name: len(split) for name, split in splits.items()}, {
            "train": 5,
            "validation": 3,
            "test": 2,
        })
        self.assertEqual(dataset["train"].split_arguments, (0.25, 13, "label"))
        self.assertEqual(dataset["test"].shuffle_seed, 15)

    def test_configured_subset_is_deterministic(self):
        config = DataConfig(train_samples=4, validation_samples=2, test_samples=3)
        dataset = {
            "train": FakeSplit([{"text": str(i), "label": i % 2} for i in range(20)]),
            "test": FakeSplit([{"text": str(i), "label": i % 2} for i in range(10)]),
        }

        first = create_splits(dataset, config)
        second = create_splits(dataset, config)

        self.assertEqual(
            [row["text"] for row in first["test"].examples],
            [row["text"] for row in second["test"].examples],
        )

    def test_config_rejects_invalid_validation_fraction(self):
        with self.assertRaises(ValueError):
            DataConfig(validation_fraction=1)

    def test_read_config_loads_json(self):
        config_path = Path(__file__).parents[1] / "configs" / "imdb.json"

        config = read_config(config_path)

        self.assertEqual(config.dataset_name, "stanfordnlp/imdb")
        self.assertEqual(config.seed, 42)


if __name__ == "__main__":
    unittest.main()
