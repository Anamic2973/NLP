import argparse
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
from datasets import load_dataset, DatasetDict
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)
from sklearn.utils.class_weight import compute_class_weight


SUPPORTED_MODELS = [
    "xlm-roberta-base",
    "cardiffnlp/twitter-xlm-roberta-base-sentiment",
    "distilbert-base-multilingual-cased",
]


@dataclass
class TrainConfig:
    model_name: str
    dataset: str
    text_column: str
    label_column: str
    output_dir: str
    max_length: int = 256
    learning_rate: float = 2e-5
    epochs: int = 3
    batch_size: int = 16
    weight_by_class: bool = True
    # Optional sensitive attribute for fairness (e.g., language tag per example)
    sensitive_column: Optional[str] = None


def prepare_dataset(cfg: TrainConfig, tokenizer: AutoTokenizer) -> DatasetDict:
    raw = load_dataset(cfg.dataset)

    def preprocess(row):
        return tokenizer(
            row[cfg.text_column],
            truncation=True,
            max_length=cfg.max_length,
        )

    tokenized = raw.map(preprocess, batched=True)
    tokenized = tokenized.rename_column(cfg.label_column, "labels")
    tokenized.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return tokenized


def compute_weights(labels: np.ndarray):
    classes = np.unique(labels)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=labels)
    class_to_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    return class_to_weight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="xlm-roberta-base")
    parser.add_argument("--dataset", type=str, required=True, help="HF dataset path, e.g. 'tweet_eval:sentiment'")
    parser.add_argument("--text_column", type=str, default="text")
    parser.add_argument("--label_column", type=str, default="label")
    parser.add_argument("--output_dir", type=str, default="./models/xlm-r-sentiment")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--no_class_weight", action="store_true")
    parser.add_argument("--sensitive_column", type=str, default=None)

    args = parser.parse_args()
    cfg = TrainConfig(
        model_name=args.model_name,
        dataset=args.dataset,
        text_column=args.text_column,
        label_column=args.label_column,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        weight_by_class=not args.no_class_weight,
        sensitive_column=args.sensitive_column,
    )

    os.makedirs(cfg.output_dir, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name, num_labels=3)

    dset = prepare_dataset(cfg, tokenizer)

    # Optional class weights for imbalance mitigation
    example_weights = None
    if cfg.weight_by_class and "train" in dset:
        y = np.array(dset["train"]["labels"])
        class_to_weight = compute_weights(y)
        example_weights = np.array([class_to_weight[int(l)] for l in y], dtype=np.float32)

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        evaluation_strategy="epoch" if "validation" in dset else "no",
        save_strategy="epoch",
        learning_rate=cfg.learning_rate,
        per_device_train_batch_size=cfg.batch_size,
        per_device_eval_batch_size=cfg.batch_size,
        num_train_epochs=cfg.epochs,
        weight_decay=0.01,
        logging_steps=50,
        report_to="none",
        load_best_model_at_end=True if "validation" in dset else False,
    )

    def compute_metrics(eval_pred):
        from sklearn.metrics import accuracy_score, f1_score

        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1_macro": f1_score(labels, preds, average="macro"),
        }

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dset.get("train"),
        eval_dataset=dset.get("validation"),
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=compute_metrics if "validation" in dset else None,
    )

    # If example-level weights are provided, inject them via a custom loss
    if example_weights is not None:
        # Monkey-patch trainer to pass weights to loss function
        old_compute_loss = trainer.compute_loss

        def compute_loss_with_weights(model, inputs, return_outputs=False):
            labels = inputs.get("labels")
            outputs = model(**inputs)
            logits = outputs.get("logits")
            import torch
            loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
            loss_vec = loss_fct(logits.view(-1, model.config.num_labels), labels.view(-1))
            # Get indices for current batch to map weights; fallback to mean
            if hasattr(trainer, "_current_train_step") and trainer._current_train_step is not None:
                # This mapping is approximate; as batches are sequential, we best-effort align
                start = int(trainer.state.global_step * training_args.per_device_train_batch_size)
                w = example_weights[start : start + loss_vec.shape[0]]
                if len(w) == loss_vec.shape[0]:
                    w = torch.tensor(w, device=loss_vec.device)
                    loss = (loss_vec * w).mean()
                else:
                    loss = loss_vec.mean()
            else:
                loss = loss_vec.mean()
            return (loss, outputs) if return_outputs else loss

        trainer.compute_loss = compute_loss_with_weights  # type: ignore

    trainer.train()
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    # Save label mapping if present
    id2label = getattr(model.config, "id2label", None)
    if id2label:
        with open(os.path.join(cfg.output_dir, "id2label.json"), "w") as f:
            import json
            json.dump({int(k): v for k, v in id2label.items()}, f)

    print(f"Model saved to {cfg.output_dir}")


if __name__ == "__main__":
    main()


