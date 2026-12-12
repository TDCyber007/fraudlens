import numpy as np, pandas as pd, pytest
from fraudlens.data import generate_transactions
from fraudlens.db import build_features
from fraudlens.features import make_matrix, haversine
from fraudlens.model import FraudDetector, risk_band, evaluate

@pytest.fixture(scope="module")
def pipeline():
    raw = generate_transactions(n_legit=4000, n_cards=200, seed=1)
    f = build_features(raw); X, y = make_matrix(f), f["is_fraud"]
    n = len(f); a, b = int(.6*n), int(.8*n)
    m = FraudDetector().fit(X[:a], y[:a], X[a:b], y[a:b])
    return raw, f, X, y, m, b

def test_generator_reproducible_and_fraud_rate():
    a = generate_transactions(n_legit=1000, seed=3); b = generate_transactions(n_legit=1000, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert 0.01 < a.is_fraud.mean() < 0.05 and a.txn_id.is_unique

def test_sql_features_shape_and_no_leak(pipeline):
    raw, f, *_ = pipeline
    assert len(f) == len(raw) and f.txn_count_1h.min() >= 1
    first = f.sort_values("ts").groupby("card_id").head(1)
    assert first.secs_since_prev.isna().all()

def test_burst_pattern_has_high_velocity(pipeline):
    _, f, *_ = pipeline
    assert f[f.pattern=="burst"].txn_count_1h.max() >= 4

def test_haversine_known_distance():
    assert haversine(19.07,72.87,28.61,77.20) == pytest.approx(1150, rel=0.05)

def test_matrix_numeric_no_nan(pipeline):
    X = pipeline[2]
    assert not X.isna().any().any() and all(np.issubdtype(t, np.number) for t in X.dtypes)

def test_scores_in_range_and_labels(pipeline):
    *_, X, y, m, b = pipeline[0], pipeline[1], pipeline[2], pipeline[3], pipeline[4], pipeline[5]
    p = m.predict(X)
    assert p.risk_score.between(0, 100).all() and set(p.label) <= {"legitimate","suspicious"}

def test_model_quality_on_holdout(pipeline):
    _, _, X, y, m, b = pipeline
    res = evaluate(m, X[b:], y[b:])
    assert res["roc_auc"] > 0.9 and res["pr_auc"] > 0.5

def test_fraud_scores_higher_than_legit(pipeline):
    _, _, X, y, m, b = pipeline
    s = m.risk_score(X[b:]); assert s[y[b:]==1].mean() > s[y[b:]==0].mean() + 20

def test_risk_bands():
    assert [risk_band(v) for v in (5, 45, 95)] == ["Low","Medium","High"]

def test_save_load_roundtrip(pipeline, tmp_path):
    _, _, X, _, m, _ = pipeline
    m.save(tmp_path/"m.joblib"); m2 = FraudDetector.load(tmp_path/"m.joblib")
    np.testing.assert_allclose(m.risk_score(X[:50]), m2.risk_score(X[:50]))
