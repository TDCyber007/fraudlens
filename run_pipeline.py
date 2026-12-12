"""End-to-end: generate -> SQL features -> train -> evaluate -> charts -> save model & scored CSV."""
import json, pathlib
from fraudlens.data import generate_transactions
from fraudlens.db import build_features
from fraudlens.features import make_matrix
from fraudlens.model import FraudDetector, evaluate
from fraudlens.viz import save_all

def main():
    raw = generate_transactions()
    f = build_features(raw)
    X, y = make_matrix(f), f["is_fraud"]
    n = len(f); a, b = int(.6*n), int(.8*n)          # chronological split
    m = FraudDetector().fit(X[:a], y[:a], X[a:b], y[a:b])
    res = evaluate(m, X[b:], y[b:])
    pathlib.Path("reports").mkdir(exist_ok=True)
    json.dump(res, open("reports/metrics.json","w"), indent=2)
    pred = m.predict(X)
    scored = f.join(pred); scored.to_csv("reports/scored_transactions.csv", index=False)
    save_all(scored); pathlib.Path("models").mkdir(exist_ok=True); m.save("models/fraud_detector.joblib")
    r = res["report"]["fraud"]
    print(f"ROC-AUC {res['roc_auc']:.3f} | PR-AUC {res['pr_auc']:.3f} | P {r['precision']:.2f} R {r['recall']:.2f} F1 {r['f1-score']:.2f}")
    print("Confusion [[TN,FP],[FN,TP]]:", res["confusion"])

if __name__ == "__main__": main()
