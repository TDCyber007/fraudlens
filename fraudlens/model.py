import numpy as np, pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_auc_score, classification_report, confusion_matrix

BANDS = [(0, 30, "Low"), (30, 60, "Medium"), (60, 101, "High")]

def risk_band(score):
    for lo, hi, name in BANDS:
        if lo <= score < hi: return name
    return "High"

class FraudDetector:
    """Hybrid: supervised RandomForest + unsupervised IsolationForest -> 0-100 risk score."""
    def __init__(self, w_clf=0.7, seed=42):
        self.w = w_clf
        self.clf = RandomForestClassifier(n_estimators=250, min_samples_leaf=2, class_weight="balanced_subsample",
                                          n_jobs=-1, random_state=seed)
        self.iso = IsolationForest(n_estimators=200, contamination="auto", random_state=seed)
        self.threshold = 50.0
        self._lo = self._hi = None

    def _anomaly(self, X):
        raw = -self.iso.score_samples(X)
        return np.clip((raw - self._lo) / (self._hi - self._lo + 1e-9), 0, 1)

    def fit(self, X, y, X_val=None, y_val=None):
        self.clf.fit(X, y); self.iso.fit(X)
        raw = -self.iso.score_samples(X)
        self._lo, self._hi = np.percentile(raw, 1), np.percentile(raw, 99.9)
        if X_val is not None:
            s = self.risk_score(X_val); p, r, t = precision_recall_curve(y_val, s)
            f1 = 2*p*r/(p+r+1e-9); self.threshold = float(t[np.argmax(f1[:-1])])
        return self

    def risk_score(self, X):
        s = self.w*self.clf.predict_proba(X)[:, 1] + (1-self.w)*self._anomaly(X)
        return np.round(100*s, 2)

    def predict(self, X):
        s = self.risk_score(X)
        return pd.DataFrame({"risk_score": s, "risk_band": [risk_band(v) for v in s],
                             "label": np.where(s >= self.threshold, "suspicious", "legitimate")}, index=X.index)

    def save(self, path): joblib.dump(self, path)
    @staticmethod
    def load(path): return joblib.load(path)

def evaluate(model, X, y):
    s = model.risk_score(X); pred = (s >= model.threshold).astype(int)
    return {"roc_auc": roc_auc_score(y, s), "pr_auc": average_precision_score(y, s),
            "threshold": model.threshold, "confusion": confusion_matrix(y, pred).tolist(),
            "report": classification_report(y, pred, target_names=["legit","fraud"], output_dict=True, zero_division=0)}
