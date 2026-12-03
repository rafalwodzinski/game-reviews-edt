"""Moduł pobierania i wstępnego oczyszczania recenzji gier ze Steam Web API."""

from pathlib import Path
import re
import time
import pandas as pd
import requests


# Wzorce wykrywające szum typu ASCII art (zachowują litery, cyfry i normalną interpunkcję)
# 1. Skupiska >= 5 znaków specjalnych / symboli obok siebie (np. '.....', '/////', '|||||', './|()', Braille)
_SPECIAL_CLUSTER_RE = re.compile(r"[^\w\s]{5,}")
# 2. Ciągi >= 5 identycznych znaków niealfanumerycznych w rzędzie (np. '_____', '-----')
_REPEATED_NON_ALNUM_RE = re.compile(r"([^a-zA-Z0-9\s])\1{4,}")
# 3. Normalizacja nadmiarowych białych znaków po wycięciu artefaktów
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


def clean_ascii_noise(text: str) -> str:
    """Usuwa powtarzające się ciągi znaków specjalnych (ASCII art), zachowując litery i gramatykę.

    Zgodnie z zasadami architektonicznymi NLP dla potoku Transformera:
    - NIE usuwamy stop-words,
    - NIE lematyzujemy,
    - zachowujemy naturalną interpunkcję (np. apostrofy w 'isn't', wielokropek '...').

    Args:
        text: Surowy tekst recenzji.

    Returns:
        str: Oczyszczony tekst pozbawiony bloków ASCII art.
    """
    if not isinstance(text, str):
        return ""

    cleaned = _SPECIAL_CLUSTER_RE.sub(" ", text)
    cleaned = _REPEATED_NON_ALNUM_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def filter_reviews_dataframe(df: pd.DataFrame, min_words: int = 3) -> pd.DataFrame:
    """Czyści kolumnę `raw_text`, odrzuca puste/uszkodzone wiersze oraz opinie krótsze niż `min_words`.

    Args:
        df: Ramka danych z kolumnami ['review_id', 'raw_text', 'voted_up'].
        min_words: Minimalna liczba słów wymagana do zachowania recenzji (domyślnie 3).

    Returns:
        pd.DataFrame: Przefiltrowana ramka danych ze zresetowanym indeksem.
    """
    if df.empty:
        return df.copy()

    result = df.copy()
    result["raw_text"] = result["raw_text"].apply(clean_ascii_noise).str.strip()

    # Konwersja pustych ciągów po czyszczeniu na braki danych (pd.NA) i ich usunięcie
    result["raw_text"] = result["raw_text"].replace("", pd.NA)
    result = result.dropna(subset=["raw_text"])

    # Odfiltrowanie recenzji zawierających mniej niż min_words słów
    word_counts = result["raw_text"].str.split().str.len()
    result = result[word_counts >= min_words]

    return result.reset_index(drop=True)


def fetch_reviews(
    app_id: str,
    num_reviews: int = 600,
    min_words: int = 3,
    delay: float = 0.5,
) -> pd.DataFrame:
    """Pobiera iteracyjnie duże paczki recenzji ze Steam Web API z użyciem parametru `cursor`.

    Odpytuje publiczny endpoint Steam w pętli z opóźnieniem `time.sleep(delay)`,
    oczyszcza opinie z szumu ASCII art (`clean_ascii_noise`) oraz filtruje recenzje
    zawierające mniej niż `min_words` słów.

    Uwaga architektoniczna:
    Valve wycofało stary endpoint na domenie store.steampowered.com (zwraca HTTP 302
    przekierowujący na stronę główną HTML sklepu). Funkcja wykrywa tę sytuację
    i automatycznie przełącza się na aktywny, oficjalny endpoint Web API Valve:
    https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/

    Args:
        app_id: Identyfikator aplikacji na Steam (np. '730' dla CS2, '1091500' dla Cyberpunk 2077).
        num_reviews: Docelowa liczba czystych recenzji do pobrania (domyślnie 600).
        min_words: Minimalna liczba słów w recenzji po usunięciu szumu (domyślnie 3).
        delay: Opóźnienie w sekundach między kolejnymi zapytaniami API (domyślnie 0.5s).

    Returns:
        pd.DataFrame: Ramka danych zawierająca kolumny ['review_id', 'raw_text', 'voted_up'].
    """
    legacy_url = f"https://store.steampowered.com/appreviews/{app_id}?json=1&language=english"
    api_url = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
    headers = {
        "User-Agent": "SteamReviewScraper/1.0 (Educational NLP EDT Project)"
    }

    reviews_data = []
    seen_ids = set()
    cursor = "*"
    use_new_api = False
    page = 0
    max_pages = max(15, (num_reviews // 50) + 10)

    while len(reviews_data) < num_reviews and page < max_pages:
        if page > 0 and delay > 0:
            time.sleep(delay)

        page += 1
        per_page = 100  # Maksymalny rozmiar paczki obsługiwany przez Steam API
        batch = []
        new_cursor = None

        if not use_new_api:
            params = {
                "num_per_page": per_page,
                "cursor": cursor,
                "purchase_type": "all",
                "filter": "recent",
            }
            try:
                response = requests.get(
                    legacy_url,
                    params=params,
                    headers=headers,
                    timeout=10,
                    allow_redirects=False,
                )
                if response.status_code in (301, 302, 303, 307) or "json" not in response.headers.get("Content-Type", ""):
                    use_new_api = True
                else:
                    response.raise_for_status()
                    payload = response.json()
                    batch = payload.get("reviews", [])
                    new_cursor = payload.get("cursor")
            except Exception:
                use_new_api = True

        if use_new_api:
            params = {
                "appid": app_id,
                "language": "english",
                "num_per_page": per_page,
                "cursor": cursor,
                "purchase_type": "all",
                "filter": "recent",
            }
            response = requests.get(
                api_url,
                params=params,
                headers=headers,
                timeout=10,
            )
            response.raise_for_status()
            payload = response.json()
            resp_body = payload.get("response", {})
            batch = resp_body.get("reviews", [])
            new_cursor = resp_body.get("cursor")

        if not batch:
            break

        for item in batch:
            review_id = str(item.get("recommendationid", ""))
            if not review_id or review_id in seen_ids:
                continue

            cleaned_text = clean_ascii_noise(str(item.get("review", "")))
            if len(cleaned_text.split()) < min_words:
                continue

            seen_ids.add(review_id)
            reviews_data.append({
                "review_id": review_id,
                "raw_text": cleaned_text,
                "voted_up": bool(item.get("voted_up", False)),
            })

            if len(reviews_data) >= num_reviews:
                break

        if not new_cursor or new_cursor == cursor:
            break
        cursor = new_cursor

    df = pd.DataFrame(reviews_data, columns=["review_id", "raw_text", "voted_up"])
    return filter_reviews_dataframe(df, min_words=min_words)


if __name__ == "__main__":
    APP_ID = "730"  # Counter-Strike 2 (popularna gra masowa)
    TARGET_COUNT = 600

    project_root = Path(__file__).resolve().parent.parent
    output_path = project_root / "data" / "steam_reviews_clean.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Iteracyjne pobieranie {TARGET_COUNT} czystych recenzji dla app_id={APP_ID}...")
    df_reviews = fetch_reviews(app_id=APP_ID, num_reviews=TARGET_COUNT)

    # Weryfikacja DoD
    assert len(df_reviews) >= 500, f"Błąd DoD: oczekiwano >= 500 wierszy, pobrano {len(df_reviews)}"
    has_ascii_block = df_reviews["raw_text"].str.contains(r"[\./\\|()]{5,}", regex=True, na=False).any()
    assert not has_ascii_block, "Błąd DoD: wykryto bloki >= 5 znaków specjalnych (kropek/ukośników)!"

    df_reviews.to_csv(output_path, index=False, encoding="utf-8")
    print(f"[DoD SUCCESS] Zapisano {len(df_reviews)} czystych recenzji do {output_path} (wymiary: {df_reviews.shape}).")
