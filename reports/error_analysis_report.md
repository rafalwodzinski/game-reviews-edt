# Raport analizy błędów i Domain Consistency (Issue #9)

- **Gra (Steam App ID):** `730`
- **Liczba pobranych surowych recenzji:** `100`
- **Model:** `models/transformer_finetuned`

## 1. Domain Consistency — analiza tokenów `[UNK]`

| Metryka | Wartość | Status DoD |
|---|---|---|
| Łączna liczba tokenów | `6685` | — |
| Liczba tokenów `[UNK]` | `5` | — |
| Udział `[UNK]` | `0.0748%` | **PASS (< 1%)** |

**Nierozpoznane słowa (próbka z markerem `[UNK]`):** `🔥` (2x), `🔥**` (1x), `🔥🎯**` (1x), `🚫` (1x)

## 2. Ewaluacja progu zaufania (`threshold != 0.5`) i `confusion_matrix`

| Próg (`threshold`) | TN | FP | FN | TP | Accuracy | Precision (Macro) | Recall (Macro) | Macro F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `0.30` | 34 | 11 | 9 | 46 | 0.8000 | 0.7989 | 0.7960 | **0.7971** |
| `0.50` | 34 | 11 | 10 | 45 | 0.7900 | 0.7881 | 0.7869 | **0.7874** |
| `0.70` | 35 | 10 | 10 | 45 | 0.8000 | 0.7980 | 0.7980 | **0.7980** |
| `0.85` | 38 | 7 | 11 | 44 | 0.8200 | 0.8191 | 0.8222 | **0.8193** |

## 3. Top 5 błędnych predykcji z najwyższą pewnością logitową (`threshold = 0.50`)

| # | Typ błędu | Prawda | Predykcja | Pewność logitowa (`|Δlogit|`) | `P(POS)` | Fragment recenzji |
|---:|---|---:|---:|---:|---:|---|
| 1 | False Positive (FP) | NEG (0) | POS (1) | `7.406` | `0.9994` | Great game for autistic cheater kids, volvo thank you for bad anti cheat |
| 2 | False Positive (FP) | NEG (0) | POS (1) | `7.057` | `0.9991` | This was more than just a simple game in my life, it was a friend, It was there when i needed it, and it always had exactly what i craved... |
| 3 | False Positive (FP) | NEG (0) | POS (1) | `6.767` | `0.9988` | With this game valve has captured testicular cancer in a bottle,an astonishing feat |
| 4 | False Negative (FN) | POS (1) | NEG (0) | `6.556` | `0.0014` | First point of why this game is bad. #1 FortRichards2.0 talks to all the gay femboy furrys while i try to lock in |
| 5 | False Positive (FP) | NEG (0) | POS (1) | `6.227` | `0.9980` | VAC Live sounds good in theory, but it needs fixing. I never used cheats, played CS since 2005, continuously since CS:GO dropped. Funtime... |
