import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns, numpy as np, pathlib

def save_all(df, out="reports"):
    """df needs: ts, hour, amount, pattern, is_fraud, risk_score, category, lat, lon"""
    out = pathlib.Path(out); out.mkdir(exist_ok=True, parents=True)
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(7,4))
    sns.histplot(data=df, x="risk_score", hue=df["is_fraud"].map({0:"legit",1:"fraud"}), bins=40, log_scale=(False,True), ax=ax)
    ax.set_title("Risk score distribution"); fig.tight_layout(); fig.savefig(out/"risk_distribution.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7,4))
    rate = df.groupby("hour")["is_fraud"].mean()*100
    ax.bar(rate.index, rate.values, color="#c0392b"); ax.set_xlabel("Hour of day"); ax.set_ylabel("Fraud rate %")
    ax.set_title("Fraud rate by hour"); fig.tight_layout(); fig.savefig(out/"fraud_by_hour.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7,4))
    sns.scatterplot(data=df.sample(min(len(df),6000), random_state=0), x="amount", y="risk_score",
                    hue=df["is_fraud"].map({0:"legit",1:"fraud"}), alpha=.5, ax=ax); ax.set_xscale("log")
    ax.set_title("Amount vs risk score"); fig.tight_layout(); fig.savefig(out/"amount_vs_risk.png", dpi=120); plt.close(fig)

    fp = df[df.is_fraud==1]
    if len(fp):
        fig, ax = plt.subplots(figsize=(6,4))
        fp["pattern"].value_counts().plot.barh(ax=ax, color="#2c3e50"); ax.set_title("Fraud patterns (count)")
        fig.tight_layout(); fig.savefig(out/"fraud_patterns.png", dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7,4))
    ax.scatter(df.lon, df.lat, s=4, c="lightgrey", label="legit")
    ax.scatter(fp.lon, fp.lat, s=14, c="red", label="fraud"); ax.legend(); ax.set_title("Geographic spread")
    fig.tight_layout(); fig.savefig(out/"geo_map.png", dpi=120); plt.close(fig)
