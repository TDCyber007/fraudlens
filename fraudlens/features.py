import numpy as np, pandas as pd
from .data import CATS

def haversine(lat1, lon1, lat2, lon2):
    p = np.pi/180
    a = np.sin((lat2-lat1)*p/2)**2 + np.cos(lat1*p)*np.cos(lat2*p)*np.sin((lon2-lon1)*p/2)**2
    return 12742*np.arcsin(np.sqrt(a))

def make_matrix(f):
    """Turn SQL features into a numeric model matrix."""
    X = pd.DataFrame(index=f.index)
    X["log_amount"] = np.log1p(f["amount"])
    X["hour"] = f["hour"]
    X["is_night"] = f["hour"].between(0, 5).astype(int)
    X["secs_since_prev"] = f["secs_since_prev"].fillna(86400*30).clip(upper=86400*30)
    X["log_secs_prev"] = np.log1p(X["secs_since_prev"])
    d = haversine(f["prev_lat"], f["prev_lon"], f["lat"], f["lon"]).fillna(0)
    X["dist_km"] = d
    hrs = (X["secs_since_prev"]/3600).clip(lower=1/60)
    X["speed_kmh"] = (d/hrs).clip(upper=20000)
    X["amount_ratio"] = f["amount_ratio"].fillna(1).clip(upper=50)
    X["txn_count_1h"] = f["txn_count_1h"]
    X["is_online"] = (f["channel"] == "online").astype(int)
    for c in CATS: X["cat_"+c] = (f["category"] == c).astype(int)
    return X
