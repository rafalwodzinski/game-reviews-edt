"""Klasyczny model Baseline ML (TF-IDF + długość recenzji + LogisticRegression) bez Data Leakage."""

from pathlib import Path
from typing import Dict
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


# Żelazna zasada architektoniczna #2:
# W klasycznym Baseline ML usuwamy stop-words, ale BEZWZGLĘDNIE zachowujemy słowa przeczące,
# aby nie utracić odwrócenia sentymentu (np. "not good", "never buy", "isn't fun").
NEGATION_WORDS = {
    "no",
    "not",
    "nor",
    "never",
    "none",
    "nothing",
    "nowhere",
    "neither",
    "cannot",
    "cant",
    "can't",
    "don't",
    "doesn't",
    "didn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "won't",
    "wouldn't",
    "shouldn't",
    "couldn't",
    "haven't",
    "hasn't",
    "hadn't",
    "without",
}

SAFE_STOPWORDS = sorted(ENGLISH_STOP_WORDS - NEGATION_WORDS)


def compute_word_lengths(texts) -> np.ndarray:
    """Oblicza przybliżoną liczbę słów (len(text.split())) dla każdej recenzji.

    Zwraca macierz 2D [n_samples, 1] kompatybilną z obiektami Transformer w scikit-learn.
    """
    lengths = [len(str(text).split()) if pd.notna(text) else 0 for text in texts]
    return np.asarray(lengths, dtype=np.float64).reshape(-1, 1)


def build_baseline_pipeline(
    max_features: int = 20000,
    C: float = 1.0,
    random_state: int = 42,
) -> Pipeline:
    """Buduje kompletny Pipeline: (TF-IDF + skalowana długość tekstu) -> LogisticRegression.

    Wszystkie transformatory (TF-IDF oraz StandardScaler) są dopasowywane (fit) wyłącznie
    wewnątrz Pipeline na zbiorze treningowym, co eliminuje Data Leakage.

    Args:
        max_features: Maksymalna liczba cech (unigramów i bigramów) w słowniku TF-IDF.
        C: Odwrotność siły regularyzacji dla LogisticRegression.
        random_state: Ziarno losowości dla klasyfikatora.

    Returns:
        Pipeline: Gotowy obiekt scikit-learn Pipeline.
    """
    # Wektoryzator TF-IDF z bezpieczną bazą stop-words, unigramami + bigramami oraz obsługą apostrofów
    tfidf_vectorizer = TfidfVectorizer(
        stop_words=SAFE_STOPWORDS,
        ngram_range=(1, 2),
        token_pattern=r"(?u)\b\w+(?:'\w+)?\b",
        max_features=max_features,
        sublinear_tf=True,
    )

    # Podpotok obliczający i skalujący długość recenzji
    length_pipeline = Pipeline(
        steps=[
            ("word_count", FunctionTransformer(compute_word_lengths, validate=False)),
            ("scaler", StandardScaler()),
        ]
    )

    # Połączenie równoległe cech tekstowych TF-IDF oraz cechy numerycznej (długość recenzji)
    combined_features = FeatureUnion(
        transformer_list=[
            ("tfidf", tfidf_vectorizer),
            ("review_length", length_pipeline),
        ]
    )

    # Kompletny Pipeline: Ekstrakcja cech (Transformer) -> Klasyfikacja (Estimator)
    pipeline = Pipeline(
        steps=[
            ("features", combined_features),
            (
                "classifier",
                LogisticRegression(
                    C=C,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
    return pipeline


def train_and_evaluate(
    train_path: Path,
    val_path: Path,
    model_output_path: Path = None,
) -> Dict[str, float]:
    """Trenuje Pipeline wyłącznie na `train.parquet` i ewaluuje go na `val.parquet`.

    Args:
        train_path: Ścieżka do pliku train.parquet.
        val_path: Ścieżka do pliku val.parquet.
        model_output_path: Opcjonalna ścieżka zapisu wytrenowanego modelu (.joblib).

    Returns:
        Dict[str, float]: Słownik z metrykami Precision, Recall i Macro F1-Score.
    """
    if not train_path.exists():
        raise FileNotFoundError(f"Brak zbioru treningowego: {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Brak zbioru walidacyjnego: {val_path}")

    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)

    X_train = train_df["raw_text"]
    y_train = train_df["voted_up"].astype(int)

    X_val = val_df["raw_text"]
    y_val = val_df["voted_up"].astype(int)

    print(f"Trenowanie modelu Baseline ML wyłącznie na zbiorze treningowym ({len(X_train)} próbek)...")
    pipeline = build_baseline_pipeline()
    pipeline.fit(X_train, y_train)

    print(f"Ewaluacja modelu na zbiorze walidacyjnym ({len(X_val)} próbek)...")
    y_pred = pipeline.predict(X_val)

    precision_macro = float(precision_score(y_val, y_pred, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_val, y_pred, average="macro", zero_division=0))
    macro_f1 = float(f1_score(y_val, y_pred, average="macro", zero_division=0))

    print("\n" + "=" * 60)
    print("WYNIKI EWALUACJI BASELINE ML (ZBIÓR WALIDACYJNY)")
    print("=" * 60)
    print(f"Precision (Macro): {precision_macro:.4f}")
    print(f"Recall (Macro):    {recall_macro:.4f}")
    print(f"Macro F1-Score:    {macro_f1:.4f}")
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

    if model_output_path is not None:
        model_output_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, model_output_path)
        print(f"Zapisano wytrenowany pipeline do: {model_output_path}")

    return {
        "precision": precision_macro,
        "recall": recall_macro,
        "macro_f1": macro_f1,
    }


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    train_file = project_root / "data" / "processed" / "train" / "train.parquet"
    val_file = project_root / "data" / "processed" / "val" / "val.parquet"
    model_file = project_root / "models" / "baseline_tfidf_logreg.joblib"

    # Asercja architektoniczna #2: weryfikacja, że kluczowe przeczenia NIE znajdują się w SAFE_STOPWORDS
    for neg in ("not", "no", "never", "isn't", "aren't"):
        assert neg not in SAFE_STOPWORDS, f"Błąd architektoniczny: słowo przeczące '{neg}' w stop-words!"

    metrics = train_and_evaluate(
        train_path=train_file,
        val_path=val_file,
        model_output_path=model_file,
    )
    print("\n[DoD SUCCESS] Model Baseline ML wytrenowany na train.parquet i zwalidowany na val.parquet.")
