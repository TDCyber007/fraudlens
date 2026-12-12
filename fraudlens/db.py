import sqlite3, pathlib, pandas as pd
SQL = pathlib.Path(__file__).with_name("features.sql").read_text()

def build_features(df, db_path=":memory:"):
    """Load transactions into SQLite and return SQL-engineered features."""
    con = sqlite3.connect(db_path)
    d = df.copy(); d["ts"] = d["ts"].dt.strftime("%Y-%m-%d %H:%M:%S")
    d.to_sql("transactions", con, if_exists="replace", index=False)
    con.execute("CREATE INDEX IF NOT EXISTS ix_card_ts ON transactions(card_id, ts)")
    out = pd.read_sql_query(SQL, con, parse_dates=["ts"])
    con.close()
    return out
