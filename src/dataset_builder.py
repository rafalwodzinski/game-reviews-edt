"""Moduł budowy korpusu, deduplikacji (brak Data Leakage) i stratyfikowanego podziału 70/15/15."""

from pathlib import Path
import sys
from typing import Dict, List, Tuple
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.scraper import fetch_reviews


# 5 popularnych, zróżnicowanych tytułów zapewniających duży wolumen opinii pozytywnych i negatywnych
DEFAULT_APP_IDS: Dict[str, str] = {
    "730": "Counter-Strike 2",
    "1091500": "Cyberpunk 2077",
    "1086940": "Baldur's Gate 3",
    "1245620": "Elden Ring",
    "570": "Dota 2",
}


def collect_corpus(
    app_ids: List[str],
    reviews_per_app: int = 1100,
    delay: float = 0.5,
) -> pd.DataFrame:
    """Pobiera korpus recenzji z wielu tytułów Steam i łączy je w jedną ramkę danych.

    Args:
        app_ids: Lista identyfikatorów gier ze sklepu Steam.
        reviews_per_app: Liczba czystych recenzji do pobrania dla każdej gry.
        delay: Opóźnienie (w sekundach) między kolejnymi zapytaniami do API.

    Returns:
        pd.DataFrame: Połączony surowy korpus z kolumnami ['review_id', 'raw_text', 'voted_up', 'app_id'].
    """
    frames: List[pd.DataFrame] = []

    for app_id in app_ids:
        title = DEFAULT_APP_IDS.get(app_id, app_id)
        print(f"Pobieranie ok. {reviews_per_app} recenzji dla gry '{title}' (app_id={app_id})...")
        df_game = fetch_reviews(app_id=app_id, num_reviews=reviews_per_app, delay=delay)
        df_game["app_id"] = str(app_id)
        print(f"  -> Pobrano {len(df_game)} czystych recenzji.")
        frames.append(df_game)

    if not frames:
        return pd.DataFrame(columns=["review_id", "raw_text", "voted_up", "app_id"])

    corpus = pd.concat(frames, ignore_index=True)
    return corpus


def deduplicate_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """Bezwzględnie usuwa duplikaty tekstowe na całym korpusie PRZED jakimkolwiek podziałem.

    Gwarantuje brak zjawiska Data Leakage polegającego na występowaniu identycznych recenzji
    jednocześnie w zbiorze treningowym i walidacyjnym/testowym.

    Args:
        df: Połączony korpus wejściowy.

    Returns:
        pd.DataFrame: Korpus bez duplikatów tekstu i ID oraz bez braków danych.
    """
    initial_count = len(df)
    clean_df = df.copy()

    # Normalizacja krawędziowych białych znaków i odrzucenie braków przed deduplikacją
    clean_df["raw_text"] = clean_df["raw_text"].astype(str).str.strip()
    clean_df["raw_text"] = clean_df["raw_text"].replace("", pd.NA)
    clean_df = clean_df.dropna(subset=["raw_text", "voted_up"])

    # Bezwzględna deduplikacja po treści recenzji oraz identyfikatorze
    clean_df = clean_df.drop_duplicates(subset=["review_id"], keep="first")
    clean_df = clean_df.drop_duplicates(subset=["raw_text"], keep="first")
    clean_df = clean_df.reset_index(drop=True)

    removed = initial_count - len(clean_df)
    print(f"[Deduplikacja] Usunięto {removed} duplikatów/pustych rekordów (pozostało: {len(clean_df)}).")
    return clean_df


def stratified_split_70_15_15(
    df: pd.DataFrame,
    target_col: str = "voted_up",
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Wydziela wektory cech i etykiety, a następnie dzieli dane stratyfikowanie: 70% / 15% / 15%.

    Args:
        df: Zdeduplikowany korpus danych.
        target_col: Nazwa kolumny z etykietą klasy do stratyfikacji (domyślnie 'voted_up').
        random_state: Ziarno losowości zapewniające powtarzalność podziału.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]: (train_df, val_df, test_df).
    """
    X = df.drop(columns=[target_col])
    y = df[target_col].astype(bool)

    # Krok 1: 70% train vs 30% temp (val + test) ze stratyfikacją po y
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        stratify=y,
        random_state=random_state,
    )

    # Krok 2: Podział 30% na pół -> 15% val i 15% test ze stratyfikacją po y_temp
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=random_state,
    )

    train_df = X_train.copy()
    train_df[target_col] = y_train
    val_df = X_val.copy()
    val_df[target_col] = y_val
    test_df = X_test.copy()
    test_df[target_col] = y_test

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def validate_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    target_col: str = "voted_up",
    max_dist_diff: float = 0.02,
) -> None:
    """Waliduje brak Data Leakage (zero wspólnych stringów) oraz zgodność rozkładu klas."""
    train_texts = set(train_df["raw_text"])
    val_texts = set(val_df["raw_text"])
    test_texts = set(test_df["raw_text"])

    overlap_train_test = train_texts & test_texts
    overlap_train_val = train_texts & val_texts
    overlap_val_test = val_texts & test_texts

    assert len(overlap_train_test) == 0, f"DATA LEAKAGE! Wspólne teksty train/test: {len(overlap_train_test)}"
    assert len(overlap_train_val) == 0, f"DATA LEAKAGE! Wspólne teksty train/val: {len(overlap_train_val)}"
    assert len(overlap_val_test) == 0, f"DATA LEAKAGE! Wspólne teksty val/test: {len(overlap_val_test)}"

    train_pos = float(train_df[target_col].mean())
    val_pos = float(val_df[target_col].mean())
    test_pos = float(test_df[target_col].mean())

    assert abs(train_pos - val_pos) <= max_dist_diff, (
        f"Rozbieżność stratyfikacji train ({train_pos:.4f}) vs val ({val_pos:.4f})"
    )
    assert abs(train_pos - test_pos) <= max_dist_diff, (
        f"Rozbieżność stratyfikacji train ({train_pos:.4f}) vs test ({test_pos:.4f})"
    )

    print("\n[Walidacja Data Leakage & Stratyfikacji]")
    print(f"  - Train: {len(train_df):>5} wierszy | voted_up=True: {train_pos:.2%}")
    print(f"  - Val:   {len(val_df):>5} wierszy | voted_up=True: {val_pos:.2%}")
    print(f"  - Test:  {len(test_df):>5} wierszy | voted_up=True: {test_pos:.2%}")
    print(f"  - Wspólne teksty (train & test): {len(overlap_train_test)}")
    print(f"  - Wspólne teksty (train & val):  {len(overlap_train_val)}")
    print(f"  - Wspólne teksty (val & test):   {len(overlap_val_test)}")


def save_splits_to_parquet(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    processed_dir: Path,
) -> Dict[str, Path]:
    """Zapisuje podziały do formatu binarnego .parquet w 3 dedykowanych katalogach."""
    paths = {
        "train": processed_dir / "train" / "train.parquet",
        "val": processed_dir / "val" / "val.parquet",
        "test": processed_dir / "test" / "test.parquet",
    }

    for split_name, df_split in [("train", train_df), ("val", val_df), ("test", test_df)]:
        out_path = paths[split_name]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_split.to_parquet(out_path, index=False, engine="pyarrow")
        print(f"Zapisano zbiór '{split_name}' -> {out_path} ({df_split.shape})")

    return paths


def build_dataset(
    app_ids: List[str] = None,
    reviews_per_app: int = 1100,
    processed_dir: Path = None,
    random_state: int = 42,
) -> Dict[str, Path]:
    """Uruchamia pełny potok: zbieranie korpusu -> deduplikacja -> podział 70/15/15 -> walidacja -> Parquet."""
    target_apps = app_ids or list(DEFAULT_APP_IDS.keys())
    output_root = processed_dir or (PROJECT_ROOT / "data" / "processed")

    raw_corpus = collect_corpus(app_ids=target_apps, reviews_per_app=reviews_per_app)
    dedup_corpus = deduplicate_corpus(raw_corpus)
    train_df, val_df, test_df = stratified_split_70_15_15(
        dedup_corpus,
        target_col="voted_up",
        random_state=random_state,
    )
    validate_splits(train_df, val_df, test_df, target_col="voted_up")
    return save_splits_to_parquet(train_df, val_df, test_df, processed_dir=output_root)


if __name__ == "__main__":
    saved_paths = build_dataset(reviews_per_app=1100, random_state=42)
    print("\n[DoD SUCCESS] Utworzono 3 pliki Parquet ze stratyfikacją i zerowym Data Leakage.")
