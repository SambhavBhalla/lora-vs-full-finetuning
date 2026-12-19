"""Construct full-fine-tuning and LoRA sequence classifiers."""

from peft import LoraConfig, TaskType, get_peft_model
from torch import nn
from transformers import AutoModelForSequenceClassification


def build_classifier(
    model_name: str,
    *,
    use_lora: bool,
    lora_rank: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.1,
    lora_target_modules: list[str] | None = None,
) -> nn.Module:
    """Load a binary classifier, optionally attaching DistilBERT LoRA layers."""
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
    )
    if not use_lora:
        return model

    config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=lora_target_modules or ["q_lin", "v_lin"],
        modules_to_save=["pre_classifier", "classifier"],
        bias="none",
    )
    return get_peft_model(model, config)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return trainable and total parameter counts."""
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    return trainable, total
