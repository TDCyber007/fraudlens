# FraudLens - Hybrid Fraud Detection System

Detects suspicious card transactions by combining **supervised classification** (Random Forest) with
**unsupervised anomaly detection** (Isolation Forest) into one explainable **0-100 risk score**.

## What makes it different
- Behavioural features are engineered **in SQL** (window functions: LAG, running average, 1-hour velocity).
- Hybrid score = 0.7 x classifier probability + 0.3 x anomaly score, so novel fraud still gets flagged.
- Decision threshold is tuned on a validation slice; **chronological split** prevents time leakage.
- Four labelled fraud patterns: `burst`, `geo_hop` (impossible travel), `night_high`, `card_testing`.
- Risk bands: Low (<30), Medium (30-60), High (60+).

## Run
```
pip install -r requirements.txt
python run_pipeline.py        # trains, evaluates, writes reports/ and models/
pytest                        # 10 tests
streamlit run app.py          # interactive dashboard
```

## Results (synthetic data, held-out last 20% by time)
ROC-AUC 0.997, PR-AUC 0.973, fraud precision 1.00, recall 0.95, F1 0.97.
Data is synthetic, so real-world scores will be lower; swap in a real dataset (e.g. Kaggle credit-card fraud) by matching the columns in `fraudlens/data.py`.

## Structure
`fraudlens/data.py` generator | `features.sql` + `db.py` SQL features | `features.py` matrix | `model.py` hybrid model | `viz.py` charts | `tests/`
