# Attributed reference results: BERT on SST-2

This note summarizes the published results in [th-tsai/bert-sentiment](https://github.com/th-tsai/bert-sentiment), by its original author. It is an external reference, not a result produced or independently verified by this project. No source experiments were run as part of this adaptation.

## Author-reported comparison

The reference README's main comparison reports the following:

| Method | Validation accuracy | Trainable parameters | Training time |
| --- | ---: | ---: | ---: |
| Full fine-tuning | 93.3% | 109.8M (100%) | 5m 13s |
| LoRA, r=8, alpha=16, query/value targets | 91.3% | 296k (0.27%) | 3m 47s |

These are the author's reported SST-2 results only. They are **not** measurements from this IMDb/DistilBERT project. In that reported pair, the accuracy difference is 2.0 percentage points; the LoRA run reports roughly 370 times fewer trainable parameters and about 27% shorter training time.

The same README separately gives a rank ablation table in which its r=8 LoRA run reports 91.9% validation accuracy and 5m 31s, rather than the main comparison's 91.3% and 3m 47s. This discrepancy is retained transparently; the 91.3% figure above is the requested value from the main comparison table, not a reconciled or reproduced measurement.

## Reference methodology

- **Task and data:** binary sentence sentiment classification with `bert-base-uncased` on GLUE SST-2 (67,349 training examples and 872 validation examples, as documented in the reference README).
- **Full fine-tuning:** `AutoModelForSequenceClassification` with two labels; all model parameters are trainable. The reference configuration uses sequence length 128, batch size 32, three epochs, AdamW-style `Trainer` optimization, learning rate `2e-5`, weight decay `0.01`, and 10% warmup. The README reports evaluation/checkpointing every 1,000 steps, best-checkpoint selection by accuracy, and bfloat16 training.
- **LoRA:** the same BERT sequence classifier with PEFT LoRA on attention `query` and `value` projections; rank 8, alpha 16, dropout 0.1, and no bias adaptation. The classifier task head is also trained. The configured LoRA learning rate is `3e-4`; the README's rank sweep varies r over 4, 8, and 16 with alpha set to 2r.
- **Measurement:** the source records trainable/total parameter counts, validation accuracy, and elapsed training time from the training run. Its README reports no hardware details or repeat-run variation sufficient to assess timing variance or statistical uncertainty.

The details above are derived from the source repository's README, training configuration, model construction, and training code. This project uses its comparison design as a reference but applies it to a different dataset/model setup: IMDb with DistilBERT. The resulting measurements must be evaluated independently.

## Source and attribution

Original repository: <https://github.com/th-tsai/bert-sentiment>

Original author: th-tsai (GitHub). The reported results and methodology above remain attributed to that author. This project adapts the experimental idea, not the full repository.
