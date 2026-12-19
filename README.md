# LoRA vs. Full Fine-Tuning

This project will compare full fine-tuning, LoRA, and a frozen DistilBERT
backbone on IMDb sentiment classification. Work is being built in stages; this
initial stage provides the project structure and a reproducible dataset
pipeline. Model implementations, training, evaluation, and experiment
comparisons are not included yet.

## Dataset pipeline

The pipeline downloads the IMDb dataset from Hugging Face Datasets, creates a
stratified validation split from the official training split, and retains the
official test split. By default, it selects 2,000 training, 500 validation,
and 500 test examples using fixed seeds, then tokenizes them with the
`distilbert-base-uncased` tokenizer. All approaches will be able to use these
same saved splits.

### Setup and run

Use Python 3.10 or later:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m lora_vs_full_finetuning.data.pipeline --config configs/imdb.json
```

The first run downloads the dataset and tokenizer and requires internet access.
Tokenized splits are saved under `data/processed/imdb/` in Hugging Face
Datasets format. That generated data is excluded from version control.

The JSON config controls the dataset and tokenizer names, validation fraction,
sample counts, maximum token length, random seed, and output directory. Set a
sample count to `null` to use the full corresponding split.

### Project layout

```text
configs/                         Dataset configuration
lora_vs_full_finetuning/
  data/                           Dataset pipeline
  models/                         Reserved for model implementations
  training/                       Reserved for training code
  evaluation/                     Reserved for evaluation code
  experiments/                    Reserved for experiment orchestration
tests/                            Dataset pipeline tests
```

Run the current tests without downloading data:

```bash
python -m unittest discover -s tests -v
```
