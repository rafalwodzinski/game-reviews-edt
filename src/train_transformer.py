"""Fine-tuning mniejszego Transformera (DistilBERT) przy użyciu HuggingFace Trainer."""

import argparse
import inspect
from pathlib import Path
import sys
from typing import Any, Dict, Optional
from datasets import Dataset
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predictor import SentimentPredictor


def compute_metrics(eval_pred) -> Dict[str, float]:
    """Oblicza metryki klasyfikacji (Accuracy, Precision, Recall, Macro F1) w trakcie treningu."""
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_macro": float(precision_score(labels, predictions, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(labels, predictions, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)),
    }


def prepare_tokenized_dataset(
    parquet_path: Path,
    tokenizer: AutoTokenizer,
    max_length: int = 512,
    max_samples: Optional[int] = None,
    random_state: int = 42,
) -> Dataset:
    """Wczytuje zbiór Parquet i tokenizuje surowe teksty masowo (batched=True).

    Zgodnie z zasadami architektonicznymi Transformera:
    - NIE usuwamy stop-words,
    - NIE stosujemy lematyzacji ani stemmingu (zachowujemy pełną gramatykę dla mechanizmu atencji),
    - Padding dynamiczny realizowany jest później przez DataCollatorWithPadding.
    """
    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Brak zbioru danych: {parquet_path}. Uruchom najpierw `python src/dataset_builder.py`."
        )

    df = pd.read_parquet(parquet_path)[["raw_text", "voted_up"]].copy()
    df["raw_text"] = df["raw_text"].fillna("").astype(str)
    df["labels"] = df["voted_up"].astype(int)

    if max_samples is not None and max_samples < len(df):
        df = df.sample(n=max_samples, random_state=random_state).reset_index(drop=True)

    dataset = Dataset.from_pandas(df[["raw_text", "labels"]], preserve_index=False)

    def tokenize_batch(batch: Dict[str, Any]) -> Dict[str, Any]:
        return tokenizer(
            batch["raw_text"],
            truncation=True,
            max_length=max_length,
        )

    tokenized_dataset = dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=["raw_text"],
    )
    return tokenized_dataset


def finetune_transformer(
    train_path: Path,
    val_path: Path,
    model_output_dir: Path,
    model_name: str = SentimentPredictor.DEFAULT_MODEL,
    epochs: float = 2.0,
    batch_size: int = 16,
    eval_batch_size: int = 32,
    learning_rate: float = 2e-5,
    max_length: int = 512,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Przeprowadza fine-tuning Transformera z użyciem Trainer API i eksportuje wagi lokalnie.

    Args:
        train_path: Ścieżka do zbioru treningowego (`train.parquet`).
        val_path: Ścieżka do zbioru walidacyjnego (`val.parquet`).
        model_output_dir: Docelowy katalog eksportu wag i konfiguracji (`.save_model()`).
        model_name: Nazwa bazowego modelu HuggingFace.
        epochs: Liczba epok treningowych (zalecane 1–2).
        batch_size: Rozmiar paczki treningowej per urządzenie (chroni pamięć VRAM GPU).
        eval_batch_size: Rozmiar paczki walidacyjnej per urządzenie.
        learning_rate: Współczynnik uczenia dla AdamW.
        max_length: Maksymalna długość sekwencji tokenów (domyślnie 512).
        max_train_samples: Opcjonalny limit próbek treningowych (np. do szybkiego smoke-testu).
        max_val_samples: Opcjonalny limit próbek walidacyjnych.
        random_state: Ziarno losowości dla powtarzalności treningu.

    Returns:
        Dict[str, Any]: Historia straty treningowej, metryki walidacyjne oraz ścieżka zapisu modelu.
    """
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Inicjalizacja modelu '{model_name}' (urządzenie: {device_name})...")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label={0: "NEGATIVE", 1: "POSITIVE"},
        label2id={"NEGATIVE": 0, "POSITIVE": 1},
    )

    print("Tokenizacja zbiorów train i val (batched=True, bez usuwania stop-words i bez lematyzacji)...")
    train_dataset = prepare_tokenized_dataset(
        parquet_path=train_path,
        tokenizer=tokenizer,
        max_length=max_length,
        max_samples=max_train_samples,
        random_state=random_state,
    )
    val_dataset = prepare_tokenized_dataset(
        parquet_path=val_path,
        tokenizer=tokenizer,
        max_length=max_length,
        max_samples=max_val_samples,
        random_state=random_state,
    )
    print(f"  -> Train: {len(train_dataset)} próbek | Val: {len(val_dataset)} próbek")

    # Dynamiczne wyrównywanie długości paczek w locie (oszczędność pamięci VRAM GPU i szybszy trening)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    steps_per_epoch = max(1, len(train_dataset) // batch_size)
    logging_steps = max(1, min(20, steps_per_epoch // 4))

    checkpoints_dir = model_output_dir.parent / "_trainer_runs"
    training_kwargs: Dict[str, Any] = {
        "output_dir": str(checkpoints_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "learning_rate": learning_rate,
        "weight_decay": 0.01,
        "save_strategy": "no",
        "logging_strategy": "steps",
        "logging_steps": logging_steps,
        "fp16": torch.cuda.is_available(),
        "seed": random_state,
        "report_to": "none",
    }

    # Zgodność między starszym (evaluation_strategy) a nowszym (eval_strategy) API transformers
    ta_params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in ta_params:
        training_kwargs["eval_strategy"] = "epoch"
    else:
        training_kwargs["evaluation_strategy"] = "epoch"

    training_args = TrainingArguments(**training_kwargs)

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": val_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
    }
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    print(
        f"\nRozpoczynam fine-tuning ({epochs} epok, batch_size={batch_size}, "
        f"lr={learning_rate}, logging_steps={logging_steps})..."
    )
    trainer.train()

    loss_history = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    eval_metrics = trainer.evaluate()

    print("\n" + "=" * 60)
    print("WYNIKI FINE-TUNINGU TRANSFORMERA (ZBIÓR WALIDACYJNY)")
    print("=" * 60)
    if loss_history:
        print(f"Uśredniona strata treningowa (start -> koniec): {loss_history[0]:.4f} -> {loss_history[-1]:.4f}")
    print(f"Eval Loss:       {eval_metrics.get('eval_loss', float('nan')):.4f}")
    print(f"Accuracy:        {eval_metrics.get('eval_accuracy', float('nan')):.4f}")
    print(f"Precision Macro: {eval_metrics.get('eval_precision_macro', float('nan')):.4f}")
    print(f"Recall Macro:    {eval_metrics.get('eval_recall_macro', float('nan')):.4f}")
    print(f"Macro F1-Score:  {eval_metrics.get('eval_f1_macro', float('nan')):.4f}")
    print("=" * 60)

    model_output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(model_output_dir))
    tokenizer.save_pretrained(str(model_output_dir))
    print(f"\nZapisano model i tokenizator do: {model_output_dir}")

    return {
        "loss_history": loss_history,
        "eval_metrics": eval_metrics,
        "model_output_dir": str(model_output_dir),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tuning Transformera (DistilBERT) przez HuggingFace Trainer.")
    parser.add_argument("--model-name", type=str, default=SentimentPredictor.DEFAULT_MODEL)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "models" / "transformer_finetuned"))
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_file = PROJECT_ROOT / "data" / "processed" / "train" / "train.parquet"
    val_file = PROJECT_ROOT / "data" / "processed" / "val" / "val.parquet"
    output_dir = Path(args.output_dir)

    finetune_transformer(
        train_path=train_file,
        val_path=val_file,
        model_output_dir=output_dir,
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        max_train_samples=args.max_train_samples,
        max_val_samples=args.max_val_samples,
        random_state=args.seed,
    )

    config_file = output_dir / "config.json"
    weights_exist = (output_dir / "model.safetensors").exists() or (output_dir / "pytorch_model.bin").exists()
    assert config_file.exists(), f"Brak pliku konfiguracyjnego: {config_file}"
    assert weights_exist, f"Brak pliku wag modelu w katalogu: {output_dir}"

    print(f"\n[DoD SUCCESS] Fine-tuning zakończony. Zapisano wagi oraz config.json w {output_dir}.")
