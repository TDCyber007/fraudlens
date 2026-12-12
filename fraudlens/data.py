"""Synthetic transaction generator with four injected fraud patterns."""
import numpy as np, pandas as pd

CATS = ["grocery","fuel","dining","travel","electronics","fashion","utilities","entertainment"]
CITIES = {"Mumbai":(19.07,72.87),"Delhi":(28.61,77.20),"Bengaluru":(12.97,77.59),
          "Chennai":(13.08,80.27),"Kolkata":(22.57,88.36),"Hyderabad":(17.38,78.48)}
FOREIGN = [(51.5,-0.12),(40.7,-74.0),(1.35,103.8),(25.2,55.3)]

def generate_transactions(n_legit=15000, n_cards=600, days=60, fraud_rate=0.02, seed=42):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-01")
    city_names = list(CITIES)
    home = {c: city_names[rng.integers(len(city_names))] for c in range(n_cards)}
    base = {c: rng.lognormal(6.0, 0.5) for c in range(n_cards)}
    rows = []
    for _ in range(n_legit):
        c = int(rng.integers(n_cards)); lat, lon = CITIES[home[c]]
        hour = int(np.clip(rng.normal(14, 4), 6, 23))
        ts = start + pd.Timedelta(days=int(rng.integers(days)), hours=hour,
                                  minutes=int(rng.integers(60)), seconds=int(rng.integers(60)))
        rows.append((c, ts, round(float(rng.lognormal(np.log(base[c]), 0.6)), 2),
                     CATS[rng.integers(len(CATS))], rng.choice(["pos","online","atm"], p=[.6,.35,.05]),
                     lat+rng.normal(0,.05), lon+rng.normal(0,.05), 0, "legit"))
    n_fraud = int(n_legit*fraud_rate/(1-fraud_rate))
    made = 0
    while made < n_fraud:
        c = int(rng.integers(n_cards)); lat, lon = CITIES[home[c]]
        t0 = start + pd.Timedelta(days=int(rng.integers(days)), hours=int(rng.integers(24)),
                                  minutes=int(rng.integers(60)))
        p = rng.choice(["burst","geo_hop","night_high","card_testing"])
        if p == "burst":
            for i in range(int(rng.integers(5,9))):
                rows.append((c, t0+pd.Timedelta(minutes=2*i), round(float(base[c]*rng.uniform(2,5)),2),
                             "electronics","online",lat,lon,1,p)); made += 1
        elif p == "geo_hop":
            f = FOREIGN[rng.integers(len(FOREIGN))]
            rows.append((c, t0, round(float(base[c]*rng.uniform(1,3)),2), "travel","pos",f[0],f[1],1,p)); made += 1
        elif p == "night_high":
            t = t0.normalize()+pd.Timedelta(hours=int(rng.integers(1,5)),minutes=int(rng.integers(60)))
            rows.append((c, t, round(float(base[c]*rng.uniform(6,12)),2),"electronics","online",lat,lon,1,p)); made += 1
        else:
            for i in range(int(rng.integers(4,8))):
                rows.append((c, t0+pd.Timedelta(minutes=i), round(float(rng.uniform(1,15)),2),
                             "entertainment","online",lat,lon,1,p)); made += 1
    df = pd.DataFrame(rows, columns=["card_id","ts","amount","category","channel","lat","lon","is_fraud","pattern"])
    df = df.sort_values("ts").reset_index(drop=True)
    df.insert(0, "txn_id", np.arange(1, len(df)+1))
    return df
