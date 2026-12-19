# LoRA vs. Full Fine-Tuning

This project compares full fine-tuning with LoRA for binary sentiment
classification on IMDb using the existing DistilBERT pipeline. Both methods
consume the same saved train, validation, and test splits. The repository is
adapted to this project; it does not copy the full reference implementation.

## Status and provenance

`results/comparison.csv` contains only experiments actually run from this
project. It currently has a header and no measurements. No IMDb experiment has
been reproduced yet, and `results/comparison.png` is generated only after an
experiment succeeds.

Reference results and methodology from the original author are documented
separately in [`results/reference_results.md`](results/reference_results.md).
Those results are not measurements from this project. The reference
implementation is [th-tsai/bert-sentiment](https://github.com/th-tsai/bert-sentiment);
credit and its reported SST-2 results are attributed to its author, not claimed
as original work here.

## Environment

Python 3.14 is supported by current PyTorch Windows releases. Package support
and wheel availability can depend on the exact release and hardware, so use a
current 64-bit Python 3.14 installation and install the compatible wheels from
PyPI. The dependency list intentionally uses minimum versions rather than
pinning older releases that may not provide Python 3.14 wheels.

PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The same commands work in a Windows command prompt except the activation
command, which is `.venv\Scripts\activate.bat`.

## Prepare data

```powershell
python -m lora_vs_full_finetuning.data.pipeline --config configs/imdb.json
```

The pipeline downloads the IMDb dataset and tokenizer, creates a stratified
validation split from the official training split, and preserves the official
test split. By default it selects 2,000 training, 500 validation, and 500 test
examples with fixed seeds, then tokenizes to a maximum length of 256. Set any
sample count in `configs/imdb.json` to `null` to use the full split. The first
run requires internet access. Generated data is stored in
`data/processed/imdb/` and is not committed.

## Run the comparison

```powershell
python -m lora_vs_full_finetuning.experiments.compare --config configs/experiment.json
```

The command trains both methods serially on the same saved splits. The default
model is `distilbert-base-uncased`; full fine-tuning updates every parameter,
while LoRA updates low-rank adapters on the attention query/value projections
and the task classification head. The script selects the checkpoint with the
best validation accuracy and evaluates that checkpoint once on the held-out
test subset. Results include trainable parameter counts, validation/test
accuracy, and elapsed training time. Timing includes training epochs and
validation checks, but excludes model/data downloads, initialization, saving,
and final test evaluation. A run is recorded only after that method finishes
successfully.

Actual measurements are appended to `results/comparison.csv`. Model
checkpoints and per-run metadata go under the ignored `results/runs/` folder.
`results/comparison.png` is generated from the latest run represented in the
CSV, and is not a plot of the published reference numbers.

## Methodology and limitations

- **Full fine-tuning:** start from the pretrained sequence-classification
  model and optimize all of its parameters.
- **LoRA:** freeze the pretrained backbone, train rank-8 low-rank adapters
  (`alpha=16`, dropout `0.1`) on query/value projections, and train the
  classification head. The exact trainable count is computed from the loaded
  model rather than assumed.
- Both methods use the same fixed data split, seed, epoch count, batch size,
  evaluation cadence, and best-validation-checkpoint selection. Their learning
  rates are separately configured because LoRA commonly uses a higher rate.
- Comparisons on this project's 2,000/500/500 IMDb subset are not directly
  comparable to the reference author's full SST-2 experiment. Subsampling,
  seed, model family (DistilBERT vs. BERT), hardware, package versions, and
  runtime conditions all affect accuracy and elapsed time. The small test
  subset also makes accuracy noisy.
- GPU availability and precision affect speed and may affect numerical
  results. CPU training may be slow. This pipeline does not claim statistical
  significance; repeat runs with multiple seeds before drawing robust
  conclusions.

See [the reference-results note](results/reference_results.md) for the source
author's setup, reported numbers, and limitations.

## Tests

Run the local tests without downloading datasets or models:

```powershell
python -m unittest discover -s tests -v
```

## Project layout

```text
configs/
  imdb.json                        Dataset/split settings
  experiment.json                  Training and LoRA settings
lora_vs_full_finetuning/
  data/pipeline.py                 Shared IMDb split/tokenization pipeline
  models/classifier.py             Full and LoRA model construction
  experiments/compare.py           Training, evaluation, CSV, and plot
results/
  reference_results.md             Attributed SST-2 reference results
  comparison.csv                   Actual reproduced runs only
```
