"""Analiza błędów klasyfikacji, przesunięcia domeny ([UNK]) i progu zaufania (threshold != 0.5)."""

import argparse
from collections import Counter
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predictor import SentimentPredictor
from src.scraper import fetch_reviews


def resolve_model_source(model_path: str = None) -> str:
    """Wybiera źródło modelu: podaną ścieżkę, lokalny fine-tuned Transformer lub model domyślny."""
    if model_path:
        return model_path

    finetuned_dir = PROJECT_ROOT / "models" / "transformer_finetuned"
    if (finetuned_dir / "config.json").exists():
        return str(finetuned_dir)

    return SentimentPredictor.DEFAULT_MODEL


def analyze_unk_tokens(
    texts: List[str],
    tokenizer: AutoTokenizer,
    max_length: int = 512,
) -> Dict[str, Any]:
    """Zlicza tokeny [UNK] w tokenizatorze oraz wyłapuje konkretne nierozpoznane słowa."""
    unk_id = tokenizer.unk_token_id
    unk_token = tokenizer.unk_token or "[UNK]"

    total_tokens = 0
    unk_token_count = 0
    oov_words: Counter = Counter()

    for text in texts:
        text_str = str(text) if pd.notna(text) else ""
        token_ids = tokenizer.encode(
            text_str,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
        )
        total_tokens += len(token_ids)
        unk_token_count += sum(1 for tid in token_ids if tid == unk_id)

        for word in text_str.split():
            subtokens = tokenizer.tokenize(word)
            if unk_token in subtokens:
                oov_words[word] += 1

    unk_rate_pct = (unk_token_count / total_tokens * 100.0) if total_tokens > 0 else 0.0
    return {
        "total_tokens": total_tokens,
        "unk_token_count": unk_token_count,
        "unk_rate_pct": unk_rate_pct,
        "oov_words": oov_words,
    }


def predict_with_logits(
    df: pd.DataFrame,
    model_source: str,
    batch_size: int = 32,
    max_length: int = 512,
) -> Tuple[pd.DataFrame, AutoTokenizer]:
    """Wykonuje inferencję Transformera i dopisuje logity oraz prawdopodobieństwo klasy POSITIVE."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Ładowanie modelu '{model_source}' na urządzenie: {device}...")

    tokenizer = AutoTokenizer.from_pretrained(model_source)
    model = AutoModelForSequenceClassification.from_pretrained(model_source)
    model.to(device)
    model.eval()

    texts = [str(t) if pd.notna(t) else "" for t in df["raw_text"]]
    logits_neg: List[float] = []
    logits_pos: List[float] = []
    probs_pos: List[float] = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1)

        logits_cpu = logits.cpu().tolist()
        probs_cpu = probs.cpu().tolist()

        for row_logits, row_probs in zip(logits_cpu, probs_cpu):
            logits_neg.append(float(row_logits[0]))
            logits_pos.append(float(row_logits[1]))
            probs_pos.append(float(row_probs[1]))

    result_df = df.copy()
    result_df["true_label"] = result_df["voted_up"].astype(int)
    result_df["logit_neg"] = logits_neg
    result_df["logit_pos"] = logits_pos
    result_df["prob_pos"] = probs_pos
    result_df["logit_margin"] = (result_df["logit_pos"] - result_df["logit_neg"]).abs()
    return result_df, tokenizer


def evaluate_thresholds(
    df: pd.DataFrame,
    thresholds: List[float],
) -> List[Dict[str, Any]]:
    """Ocenia macierz pomyłek i metryki dla różnych progów zaufania (threshold != 0.5)."""
    y_true = df["true_label"].to_numpy()
    prob_pos = df["prob_pos"].to_numpy()

    rows: List[Dict[str, Any]] = []
    for thr in thresholds:
        y_pred = (prob_pos >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": thr,
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
                "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
                "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            }
        )
    return rows


def get_top_confident_errors(
    df: pd.DataFrame,
    threshold: float = 0.5,
    top_k: int = 5,
) -> pd.DataFrame:
    """Zwraca Top K błędnie sklasyfikowanych recenzji o najwyższej pewności logitowej."""
    eval_df = df.copy()
    eval_df["pred_label"] = (eval_df["prob_pos"] >= threshold).astype(int)
    errors_df = eval_df[eval_df["pred_label"] != eval_df["true_label"]].copy()

    if errors_df.empty:
        return errors_df

    errors_df["error_type"] = errors_df.apply(
        lambda r: "False Positive (FP)" if r["pred_label"] == 1 else "False Negative (FN)",
        axis=1,
    )
    errors_df = errors_df.sort_values(by="logit_margin", ascending=False).head(top_k)
    return errors_df.reset_index(drop=True)


def sanitize_md_cell(text: str, max_chars: int = 140) -> str:
    """Czyści tekst recenzji do bezpiecznego wyświetlenia w komórce tabeli Markdown."""
    cleaned = " ".join(str(text).split()).replace("|", "\\|")
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3] + "..."
    return cleaned


def build_markdown_report(
    app_id: str,
    model_source: str,
    sample_size: int,
    unk_stats: Dict[str, Any],
    threshold_rows: List[Dict[str, Any]],
    top_errors: pd.DataFrame,
) -> str:
    """Generuje zwięzły raport Markdown podsumowujący [UNK], progi zaufania i Top 5 błędów."""
    unk_pct = unk_stats["unk_rate_pct"]
    unk_status = "PASS (< 1%)" if unk_pct < 1.0 else "WARNING (>= 1%)"
    top_oov = unk_stats["oov_words"].most_common(10)
    oov_summary = ", ".join(f"`{w}` ({c}x)" for w, c in top_oov) if top_oov else "_brak słów z markerem `[UNK]`_"

    try:
        display_model = Path(model_source).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        display_model = model_source

    lines: List[str] = [
        "# Raport analizy błędów i Domain Consistency (Issue #9)",
        "",
        f"- **Gra (Steam App ID):** `{app_id}`",
        f"- **Liczba pobranych surowych recenzji:** `{sample_size}`",
        f"- **Model:** `{display_model}`",
        "",
        "## 1. Domain Consistency — analiza tokenów `[UNK]`",
        "",
        "| Metryka | Wartość | Status DoD |",
        "|---|---|---|",
        f"| Łączna liczba tokenów | `{unk_stats['total_tokens']}` | — |",
        f"| Liczba tokenów `[UNK]` | `{unk_stats['unk_token_count']}` | — |",
        f"| Udział `[UNK]` | `{unk_pct:.4f}%` | **{unk_status}** |",
        "",
        f"**Nierozpoznane słowa (próbka z markerem `[UNK]`):** {oov_summary}",
        "",
        "## 2. Ewaluacja progu zaufania (`threshold != 0.5`) i `confusion_matrix`",
        "",
        "| Próg (`threshold`) | TN | FP | FN | TP | Accuracy | Precision (Macro) | Recall (Macro) | Macro F1 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for row in threshold_rows:
        lines.append(
            f"| `{row['threshold']:.2f}` | {row['tn']} | {row['fp']} | {row['fn']} | {row['tp']} | "
            f"{row['accuracy']:.4f} | {row['precision_macro']:.4f} | {row['recall_macro']:.4f} | "
            f"**{row['f1_macro']:.4f}** |"
        )

    lines.extend(
        [
            "",
            "## 3. Top 5 błędnych predykcji z najwyższą pewnością logitową (`threshold = 0.50`)",
            "",
        ]
    )

    if top_errors.empty:
        lines.append("_Brak błędów klasyfikacji w pobranej próbie 100 recenzji._")
    else:
        lines.extend(
            [
                "| # | Typ błędu | Prawda | Predykcja | Pewność logitowa (`|Δlogit|`) | `P(POS)` | Fragment recenzji |",
                "|---:|---|---:|---:|---:|---:|---|",
            ]
        )
        for idx, row in top_errors.iterrows():
            true_str = "POS (1)" if row["true_label"] == 1 else "NEG (0)"
            pred_str = "POS (1)" if row["pred_label"] == 1 else "NEG (0)"
            snippet = sanitize_md_cell(row["raw_text"])
            lines.append(
                f"| {idx + 1} | {row['error_type']} | {true_str} | {pred_str} | "
                f"`{row['logit_margin']:.3f}` | `{row['prob_pos']:.4f}` | {snippet} |"
            )

    lines.append("")
    return "\n".join(lines)


def run_error_analysis(
    app_id: str = "730",
    num_reviews: int = 100,
    model_path: str = None,
    report_path: Path = None,
) -> Dict[str, Any]:
    """Uruchamia pełną analizę błędów i Domain Consistency na 100 surowych recenzjach Steam."""
    print(f"Pobieranie {num_reviews} surowych recenzji ze Steam API (app_id={app_id})...")
    df_raw = fetch_reviews(app_id=app_id, num_reviews=num_reviews, delay=0.3)
    if df_raw.empty:
        raise RuntimeError(f"Nie udało się pobrać recenzji dla app_id={app_id}.")
    print(f"  -> Pobrano {len(df_raw)} recenzji.")

    model_source = resolve_model_source(model_path)
    df_scored, tokenizer = predict_with_logits(df_raw, model_source=model_source)

    unk_stats = analyze_unk_tokens(df_scored["raw_text"].tolist(), tokenizer=tokenizer)
    thresholds = [0.30, 0.50, 0.70, 0.85]
    threshold_rows = evaluate_thresholds(df_scored, thresholds=thresholds)
    top_errors = get_top_confident_errors(df_scored, threshold=0.50, top_k=5)

    report_md = build_markdown_report(
        app_id=app_id,
        model_source=model_source,
        sample_size=len(df_scored),
        unk_stats=unk_stats,
        threshold_rows=threshold_rows,
        top_errors=top_errors,
    )

    print("\n" + report_md)

    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_md, encoding="utf-8")
        print(f"Zapisano raport Markdown do: {report_path}")

    assert unk_stats["unk_rate_pct"] < 1.0, (
        f"Przekroczono próg DoD dla [UNK]: {unk_stats['unk_rate_pct']:.4f}% >= 1.0%"
    )
    print(
        f"\n[DoD SUCCESS] Udział [UNK] = {unk_stats['unk_rate_pct']:.4f}% (< 1%), "
        f"wygenerowano tabelę progów oraz Top {len(top_errors)} błędów w Markdown."
    )
    return {
        "unk_stats": unk_stats,
        "threshold_rows": threshold_rows,
        "top_errors": top_errors,
        "report_md": report_md,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analiza błędów klasyfikacji i Domain Consistency (Issue #9).")
    parser.add_argument("--app-id", type=str, default="730", help="Steam App ID popularnej gry (domyślnie 730 - CS2).")
    parser.add_argument("--num-reviews", type=int, default=100, help="Liczba surowych recenzji do pobrania.")
    parser.add_argument("--model-path", type=str, default=None, help="Opcjonalna ścieżka do lokalnego modelu.")
    parser.add_argument(
        "--report-path",
        type=str,
        default=str(PROJECT_ROOT / "reports" / "error_analysis_report.md"),
        help="Ścieżka zapisu raportu Markdown.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_error_analysis(
        app_id=args.app_id,
        num_reviews=args.num_reviews,
        model_path=args.model_path,
        report_path=Path(args.report_path),
    )
