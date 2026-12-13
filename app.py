"""Interfejs graficzny Streamlit z fine-tuned DistilBERT, wykresem Plotly i trybem Fallback Mode."""

from pathlib import Path
from typing import Tuple
import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from src.predictor import SentimentPredictor
from src.scraper import fetch_reviews

PROJECT_ROOT = Path(__file__).resolve().parent
FINETUNED_MODEL_DIR = PROJECT_ROOT / "models" / "transformer_finetuned"
FALLBACK_CSV_PATH = PROJECT_ROOT / "data" / "contract_sample.csv"


def resolve_model_source() -> Tuple[str, str]:
    """Wybiera lokalny model distilbert-finetuned, a w razie jego braku model bazowy."""
    if (FINETUNED_MODEL_DIR / "config.json").exists():
        return str(FINETUNED_MODEL_DIR), "distilbert-finetuned (lokalny)"
    return SentimentPredictor.DEFAULT_MODEL, f"{SentimentPredictor.DEFAULT_MODEL} (domyślny)"


@st.cache_resource
def get_predictor(model_source: str) -> SentimentPredictor:
    """Ładuje i buforuje w pamięci RAM instancję SentimentPredictor.

    Dzięki dekoratorowi @st.cache_resource model i tokenizator są ładowane
    tylko raz przy pierwszym uruchomieniu, a nie po każdym kliknięciu w interfejsie.
    """
    return SentimentPredictor(model_name=model_source)


def load_fallback_sample(num_reviews: int) -> pd.DataFrame:
    """Wczytuje lokalną zapasową próbkę recenzji z pliku CSV na wypadek braku łączności."""
    if not FALLBACK_CSV_PATH.exists():
        raise FileNotFoundError(f"Brak zapasowego pliku CSV: {FALLBACK_CSV_PATH}")
    df_fallback = pd.read_csv(FALLBACK_CSV_PATH)
    return df_fallback.head(int(num_reviews)).reset_index(drop=True)


def load_reviews_with_fallback(
    app_id: str,
    num_reviews: int,
    simulate_offline: bool = False,
) -> Tuple[pd.DataFrame, bool]:
    """Pobiera recenzje ze Steam API z pełnym zabezpieczeniem Fallback Mode.

    W przypadku błędu sieciowego (requests.exceptions.RequestException), zerwania TCP
    lub braku danych dla podanego App ID płynnie przełącza aplikację na lokalny plik CSV.
    """
    try:
        if simulate_offline:
            raise requests.exceptions.ConnectionError("Symulacja zerwania łączności TCP (Fallback Mode).")

        df_reviews = fetch_reviews(app_id=app_id, num_reviews=int(num_reviews))
        if df_reviews.empty:
            return load_fallback_sample(num_reviews), True
        return df_reviews, False
    except requests.exceptions.RequestException:
        return load_fallback_sample(num_reviews), True
    except Exception:
        return load_fallback_sample(num_reviews), True


def build_sentiment_pie_chart(df_predicted: pd.DataFrame):
    """Buduje interaktywny wykres kołowy Plotly z udziałem recenzji pozytywnych i negatywnych."""
    counts = (
        df_predicted["sentiment_label"]
        .value_counts()
        .rename_axis("Sentyment")
        .reset_index(name="Liczba recenzji")
    )

    fig = px.pie(
        counts,
        names="Sentyment",
        values="Liczba recenzji",
        color="Sentyment",
        color_discrete_map={
            "POSITIVE": "#2ecc71",
            "NEGATIVE": "#e74c3c",
        },
        hole=0.35,
        title="Rozkład sentymentu przeanalizowanej paczki recenzji",
    )
    fig.update_traces(textposition="inside", textinfo="percent+label+value")
    fig.update_layout(margin=dict(t=45, b=15, l=15, r=15))
    return fig


def main():
    st.set_page_config(
        page_title="Steam Reviews Sentiment Analyzer",
        page_icon="🎮",
        layout="wide",
    )

    model_source, model_display_name = resolve_model_source()

    st.title("🎮 Steam Reviews Sentiment Analyzer")
    st.markdown(
        f"Aplikacja łącząca **Scraper Steam Web API**, przeuczony model **{model_display_name}** "
        "oraz tryb ratunkowy **Fallback Mode** (odporny na brak łączności sieciowej)."
    )

    with st.sidebar:
        st.header("⚙️ Ustawienia")
        st.caption(f"**Aktywny model:** `{model_display_name}`")
        simulate_offline = st.checkbox(
            "Symuluj brak łączności (Fallback Mode)",
            value=False,
            help="Pozwala przetestować działanie trybu ratunkowego bez rozłączania internetu.",
        )

    col_input, col_num = st.columns([3, 1])
    with col_input:
        app_id = st.text_input(
            label="Steam App ID:",
            value="730",
            help="Identyfikator gry ze sklepu Steam (np. 730 dla CS2, 1091500 dla Cyberpunk 2077, 1086940 dla Baldur's Gate 3)",
        )
    with col_num:
        num_reviews = st.number_input(
            label="Liczba recenzji:",
            min_value=5,
            max_value=100,
            value=20,
            step=5,
            help="Liczba najnowszych recenzji do pobrania i przeanalizowania (maks. 100 na zapytanie).",
        )

    button_clicked = st.button("🚀 Pobierz i analizuj sentyment", type="primary")

    if button_clicked:
        if not app_id.strip():
            st.warning("Praca z danymi podręcznymi")
            df_reviews = load_fallback_sample(int(num_reviews))
            used_fallback = True
        else:
            with st.spinner("1/2: Pobieranie recenzji ze Steam API..."):
                df_reviews, used_fallback = load_reviews_with_fallback(
                    app_id=app_id.strip(),
                    num_reviews=int(num_reviews),
                    simulate_offline=simulate_offline,
                )

            if used_fallback:
                st.warning("Praca z danymi podręcznymi")

        with st.spinner("2/2: Inferencja modelu Transformera..."):
            predictor = get_predictor(model_source)
            df_predicted = predictor.predict(df_reviews, text_col="raw_text")

        if not used_fallback:
            st.success(f"Pomyślnie pobrano i przeanalizowano {len(df_predicted)} recenzji ze Steam API!")
        else:
            st.info(f"Przeanalizowano {len(df_predicted)} recenzji z lokalnej próby zapasowej (`contract_sample.csv`).")

        # Podsumowanie metryk (dedykowane karty st.metric)
        total = len(df_predicted)
        pos_count = int((df_predicted["sentiment_label"] == "POSITIVE").sum())
        neg_count = int((df_predicted["sentiment_label"] == "NEGATIVE").sum())
        pos_pct = (pos_count / total) if total > 0 else 0.0
        neg_pct = (neg_count / total) if total > 0 else 0.0

        m1, m2, m3 = st.columns(3)
        m1.metric("Liczba przeanalizowanych recenzji", total)
        m2.metric("Pozytywne recenzje (Model)", f"{pos_count}", delta=f"{pos_pct:.1%} całości")
        m3.metric("Negatywne recenzje (Model)", f"{neg_count}", delta=f"-{neg_pct:.1%} całości", delta_color="inverse")

        # Interaktywny wykres kołowy Plotly + zestawienie wyników
        col_chart, col_table = st.columns([2, 3])
        with col_chart:
            st.subheader("🥧 Podział sentymentu")
            fig = build_sentiment_pie_chart(df_predicted)
            st.plotly_chart(fig, width="stretch")

        with col_table:
            st.subheader("📊 Zestawienie wyników")
            st.dataframe(
                df_predicted[["review_id", "raw_text", "voted_up", "sentiment_label"]],
                width="stretch",
                column_config={
                    "review_id": st.column_config.TextColumn("ID Recenzji"),
                    "raw_text": st.column_config.TextColumn("Treść opinii", width="large"),
                    "voted_up": st.column_config.CheckboxColumn("Rekomendacja Steam"),
                    "sentiment_label": st.column_config.TextColumn("Predykcja Transformera"),
                },
            )


if __name__ == "__main__":
    main()
