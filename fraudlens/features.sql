-- Behavioural features computed in SQL (SQLite >= 3.25, window functions)
SELECT
  t.txn_id, t.card_id, t.ts, t.amount, t.category, t.channel, t.lat, t.lon, t.is_fraud, t.pattern,
  CAST(strftime('%H', t.ts) AS INTEGER) AS hour,
  CAST(strftime('%s', t.ts) AS INTEGER) - CAST(strftime('%s', LAG(t.ts) OVER w) AS INTEGER) AS secs_since_prev,
  LAG(t.lat) OVER w AS prev_lat,
  LAG(t.lon) OVER w AS prev_lon,
  t.amount / NULLIF(AVG(t.amount) OVER (PARTITION BY t.card_id ORDER BY t.ts
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0) AS amount_ratio,
  (SELECT COUNT(*) FROM transactions x
    WHERE x.card_id = t.card_id AND x.ts <= t.ts
      AND x.ts > datetime(t.ts, '-1 hour')) AS txn_count_1h
FROM transactions t
WINDOW w AS (PARTITION BY t.card_id ORDER BY t.ts)
ORDER BY t.ts;
