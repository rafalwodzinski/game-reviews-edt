"""Optymalizacja hiperparametrów modelu Baseline ML przy użyciu Optuny bez Data Leakage."""

from pathlib import Path
import sys
from typing import Any, Dict, Optional
import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline_model import SAFE_STOPWORDS, build_baseline_pipeline


def tune_baseline_model(
    train_path: Path,
    model_output_path: Path,
    val_path: Optional[Path] = None,
    n_trials: int = 20,
    n_splits: int = 5,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Tunuje hiperparametry Baseline ML (TF-IDF max_features i LogisticRegression C) z Optuną.

    5-krotna walidacja krzyżowa (StratifiedKFold) wykonywana jest wyłącznie na zbiorze
    treningowym (`train.parquet`). Wszystkie transformatory znajdują się wewnątrz `Pipeline`,
    co gwarantuje brak Data Leakage pomiędzy foldami oraz brak wycieku ze zbioru walidacyjnego/testowego.

    Args:
        train_path: Ścieżka do pliku `train.parquet`.
        model_output_path: Ścieżka docelowa eksportu najlepszego modelu (`.joblib`).
        val_path: Opcjonalna ścieżka do `val.parquet` do jednorazowej ewaluacji końcowej.
        n_trials: Liczba prób (trials) w badaniu Optuny (domyślnie 20).
        n_splits: Liczba foldów w StratifiedKFold (domyślnie 5).
        random_state: Ziarno losowości dla powtarzalności eksperymentu.

    Returns:
        Dict[str, Any]: Najlepsze parametry, wynik CV Macro F1 oraz opcjonalne metryki na val.
    """
    if not train_path.exists():
        raise FileNotFoundError(
            f"Brak zbioru treningowego: {train_path}. Uruchom najpierw `python src/dataset_builder.py`."
        )

    train_df = pd.read_parquet(train_path)
    X_train = train_df["raw_text"]
    y_train = train_df["voted_up"].astype(int)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    def objective(trial: optuna.Trial) -> float:
        max_features = trial.suggest_int("max_features", 5000, 50000, step=2500)
        c_value = trial.suggest_float("C", 1e-2, 10.0, log=True)

        pipeline = build_baseline_pipeline(
            max_features=max_features,
            C=c_value,
            random_state=random_state,
        )

        scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1,
        )
        return float(np.mean(scores))

    print(
        f"Rozpoczynam optymalizację Optuna ({n_trials} prób, {n_splits}-fold StratifiedKFold, "
        f"metryka: f1_macro) na {len(X_train)} próbkach treningowych..."
    )
    sampler = optuna.samplers.TPESampler(seed=random_state)
    study = optuna.create_study(direction="maximize", sampler=sampler)
    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params
    best_cv_f1 = float(study.best_value)

    print("\n" + "=" * 60)
    print("WYNIKI OPTYMALIZACJI OPTUNA (5-FOLD STRATIFIED CV)")
    print("=" * 60)
    print(f"Najlepsze Macro F1 (CV): {best_cv_f1:.4f}")
    print(f"Najlepsze parametry:     {best_params}")
    print("=" * 60)

    print("\nDotrenowywanie najlepszego Pipeline na całym zbiorze treningowym...")
    best_pipeline = build_baseline_pipeline(
        max_features=best_params["max_features"],
        C=best_params["C"],
        random_state=random_state,
    )
    best_pipeline.fit(X_train, y_train)

    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_output_path)
    print(f"Zapisano zoptymalizowany model do: {model_output_path}")

    result: Dict[str, Any] = {
        "best_params": best_params,
        "best_cv_f1_macro": best_cv_f1,
        "model_path": str(model_output_path),
    }

    if val_path is not None and val_path.exists():
        val_df = pd.read_parquet(val_path)
        X_val = val_df["raw_text"]
        y_val = val_df["voted_up"].astype(int)

        y_pred = best_pipeline.predict(X_val)
        precision_macro = float(precision_score(y_val, y_pred, average="macro", zero_division=0))
        recall_macro = float(recall_score(y_val, y_pred, average="macro", zero_division=0))
        val_f1_macro = float(f1_score(y_val, y_pred, average="macro", zero_division=0))

        print("\n" + "=" * 60)
        print("EWALUACJA ZOPTYMALIZOWANEGO BASELINE ML (ZBIÓR WALIDACYJNY)")
        print("=" * 60)
        print(f"Precision (Macro): {precision_macro:.4f}")
        print(f"Recall (Macro):    {recall_macro:.4f}")
        print(f"Macro F1-Score:    {val_f1_macro:.4f}")
        print("-" * 60)
        print(
            classification_report(
                y_val,
                y_pred,
                target_names=["NEGATIVE (0)", "POSITIVE (1)"],
                digits=4,
                zero_division=0,
            )
        )
        print("=" * 60)

        result["val_metrics"] = {
            "precision": precision_macro,
            "recall": recall_macro,
            "macro_f1": val_f1_macro,
        }

    return result


if __name__ == "__main__":
    train_file = PROJECT_ROOT / "data" / "processed" / "train" / "train.parquet"
    val_file = PROJECT_ROOT / "data" / "processed" / "val" / "val.parquet"
    output_model = PROJECT_ROOT / "models" / "baseline_optuna_best.joblib"

    for neg in ("not", "no", "never", "isn't", "aren't"):
        assert neg not in SAFE_STOPWORDS, f"Błąd architektoniczny: słowo przeczące '{neg}' w stop-words!"

    tune_baseline_model(
        train_path=train_file,
        model_output_path=output_model,
        val_path=val_file,
        n_trials=20,
        n_splits=5,
        random_state=42,
    )
    assert output_model.exists(), f"Nie utworzono pliku modelu: {output_model}"
    print(f"\n[DoD SUCCESS] Zakończono 20 prób Optuny i zapisano model w {output_model}.")
