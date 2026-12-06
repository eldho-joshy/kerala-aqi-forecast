"""forecast_eval.py: does weather help next-day AQI beyond persistence / autoregression?

PRE-REGISTERED SPEC (commit this file BEFORE running it on the real data; do not
change anything below after seeing results, only report):
  Task      : at origin day t, predict raw AQI on day t+1, per city.
  Test      : origins 2022-01-01 .. end of data. Expanding window, refit every 30 days.
              Climatologies (month-of-year means) are re-estimated from data BEFORE
              each refit date only. No hyperparameters are tuned (ridge alpha fixed).
  Models    : persistence | climatology | ar1 (anomaly) | ar (anomaly lags 0-2 + 7d mean)
              | ar_w  = ar + weather known at t (honest)
              | ar_w_oracle = ar + weather of day t+1 (UPPER BOUND, needs a weather forecast)
  Question  : ar_w vs ar  (comparator fixed in advance, not chosen on test results).
  Metric    : MAE on raw AQI, paired differences, moving-block bootstrap (14d, 2000 draws), 95% CI.
  Scenarios : full  = all evaluable days
              clean = drop days where y(t) or y(t+1) is flagged (AQI > 31-day centered median + 100)
  City rule : weather HELPS in a city only if the CI of MAE(ar) - MAE(ar_w) is entirely > 0
              in BOTH scenarios.
  Overall   : HELPS if >= 5 evaluated cities help; NO if <= 2; otherwise MIXED.
Run from project root:  python src/forecast_eval.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
CITIES = ["Thiruvananthapuram", "Kochi", "Ernakulam", "Eloor",
          "Thrissur", "Kozhikode", "Kannur", "Kollam"]
TEST_START = pd.Timestamp("2022-01-01")
REFIT_DAYS, MIN_TRAIN, MIN_TEST = 30, 300, 150
ALPHA, BLOCK, NBOOT, FLAG_THR = 10.0, 14, 2000, 100
WV = ["rain_mm", "rh_mean", "cloud_mean", "temp_mean", "wind_mean",
      "pressure_mean", "u_mean", "v_mean"]
MODELS = ["persistence", "climatology", "ar1", "ar", "ar_w", "ar_w_oracle"]


def load(city):
    a = pd.read_csv(ROOT / "data/raw/aqi" / f"{city}.csv")
    a.columns = [c.strip() for c in a.columns]
    a["date"] = pd.to_datetime(a["date"], errors="coerce")
    a["aqi"] = pd.to_numeric(a["Index Value"], errors="coerce")
    a = a.dropna(subset=["date", "aqi"]).groupby("date")["aqi"].mean()
    w = pd.read_csv(ROOT / "data/processed" / f"weather_daily_{city}.csv")
    dc = "date" if "date" in w.columns else w.columns[0]
    w[dc] = pd.to_datetime(w[dc]); w = w.set_index(dc).sort_index()
    idx = pd.date_range(w.index.min(), w.index.max(), freq="D")
    w = w.reindex(idx)[WV].copy()
    w["rain_mm"] = np.log1p(w["rain_mm"].clip(lower=0))
    return a.reindex(idx), w


def ridge_fit_predict(Xtr, ytr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0).replace(0, 1)
    A = ((Xtr - mu) / sd).values; B = ((Xte - mu) / sd).values
    ym = ytr.mean()
    coef = np.linalg.solve(A.T @ A + ALPHA * np.eye(A.shape[1]), A.T @ (ytr.values - ym))
    return B @ coef + ym


def features(ya, wa):
    ar = pd.DataFrame({"y0": ya, "y1": ya.shift(1), "y2": ya.shift(2),
                       "m7": ya.rolling(7, min_periods=3).mean()})
    hon = pd.concat([wa[WV].add_suffix("_0"),
                     wa[["rain_mm", "rh_mean"]].shift(1).add_suffix("_1"),
                     wa[["rain_mm"]].shift(2).add_suffix("_2")], axis=1)
    ora = pd.concat([wa[WV].shift(-1).add_suffix("_0"),
                     wa[["rain_mm", "rh_mean"]].add_suffix("_1"),
                     wa[["rain_mm"]].shift(1).add_suffix("_2")], axis=1)
    return ar, hon, ora


def predict_city(a, w):
    med = a.rolling(31, center=True, min_periods=21).median()
    flag = ((a - med) > FLAG_THR).fillna(False).astype(bool)
    end = a.index.max()
    out = []
    bs = TEST_START
    while bs < end:
        be = min(bs + pd.Timedelta(days=REFIT_DAYS), end)
        known = a[a.index < bs].dropna()
        if len(known) < MIN_TRAIN:
            bs = be; continue
        cy = known.groupby(known.index.month).mean()
        cw = w[w.index < bs].groupby(w[w.index < bs].index.month).mean()
        ya = a - cy.reindex(a.index.month).values
        wa = w - cw.reindex(w.index.month).values
        ar, hon, ora = features(ya, wa)
        tgt = ya.shift(-1)
        sets = {"ar1": ar[["y0"]], "ar": ar,
                "ar_w": pd.concat([ar, hon], axis=1),
                "ar_w_oracle": pd.concat([ar, ora], axis=1)}
        allX = pd.concat([ar, hon, ora], axis=1)
        te = allX.index[(allX.index >= bs) & (allX.index < be)]
        ok = allX.loc[te].notna().all(axis=1) & tgt.loc[te].notna() & a.loc[te].notna()
        te = te[ok.values]
        if len(te) == 0:
            bs = be; continue
        trn_idx = ya.index[ya.index <= bs - pd.Timedelta(days=2)]
        pred = {}
        for m, X in sets.items():
            r = X.loc[trn_idx].notna().all(axis=1) & tgt.loc[trn_idx].notna()
            tri = trn_idx[r.values]
            if len(tri) < MIN_TRAIN:
                pred[m] = None; continue
            pred[m] = ridge_fit_predict(X.loc[tri], tgt.loc[tri], X.loc[te])
        if any(v is None for v in pred.values()):
            bs = be; continue
        nxt = te + pd.Timedelta(days=1)
        clim_next = cy.reindex(nxt.month).values
        df = pd.DataFrame({"y": a.shift(-1).loc[te].values,
                           "persistence": a.loc[te].values,
                           "climatology": clim_next}, index=te)
        for m in ["ar1", "ar", "ar_w", "ar_w_oracle"]:
            df[m] = clim_next + pred[m]
        df["flag"] = flag.loc[te].values.astype(bool) | flag.shift(-1).fillna(False).loc[te].values.astype(bool)
        out.append(df); bs = be
    return pd.concat(out) if out else pd.DataFrame()


def block_ci(d, rng):
    n = len(d); nb = int(np.ceil(n / BLOCK))
    st = rng.integers(0, n - BLOCK + 1, (NBOOT, nb))
    idx = (st[:, :, None] + np.arange(BLOCK)).reshape(NBOOT, -1)[:, :n]
    m = d[idx].mean(1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    rng = np.random.default_rng(0)
    rows, cmp_rows = [], []
    for c in CITIES:
        try:
            a, w = load(c)
        except Exception as e:
            print(f"skip {c}: {e}"); continue
        df = predict_city(a, w)
        if len(df) < MIN_TEST:
            print(f"skip {c}: only {len(df)} evaluable test days"); continue
        for scen, d in [("full", df), ("clean", df[~df["flag"]])]:
            if len(d) < MIN_TEST: continue
            e = {m: (d[m] - d["y"]).abs() for m in MODELS}
            row = {"city": c, "scenario": scen, "n": len(d), "n_flagged_total": int(df["flag"].sum())}
            for m in MODELS:
                row[f"MAE_{m}"] = e[m].mean()
            rows.append(row)
            for name, base, chal in [("ar_w_vs_ar", "ar", "ar_w"),
                                     ("ar_vs_persistence", "persistence", "ar"),
                                     ("ar_w_vs_persistence", "persistence", "ar_w"),
                                     ("oracle_vs_ar", "ar", "ar_w_oracle")]:
                dm, lo, hi = block_ci((e[base] - e[chal]).values, rng)
                cmp_rows.append({"city": c, "scenario": scen, "comparison": name,
                                 "dMAE": dm, "lo": lo, "hi": hi, "n": len(d)})
    if not rows:
        print("nothing evaluable"); return
    R = pd.DataFrame(rows); C = pd.DataFrame(cmp_rows)
    pd.set_option("display.width", 220)
    print("MAE on raw AQI (lower is better):")
    print(R.round(2).to_string(index=False))
    print("\nPaired MAE gain (positive = second model better), 95% block-bootstrap CI:")
    print(C.round(2).to_string(index=False))
    q = C[C.comparison == "ar_w_vs_ar"]
    helps = []
    for c in q.city.unique():
        s = q[q.city == c]
        ok = len(s) == 2 and (s["lo"] > 0).all()
        helps.append((c, ok))
    k = sum(o for _, o in helps)
    verdict = "HELPS" if k >= 5 else "NO" if k <= 2 else "MIXED"
    print(f"\nPRE-REGISTERED VERDICT: weather helps in {k}/{len(helps)} cities -> {verdict}")
    print({c: o for c, o in helps})
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    R.to_csv(out / "forecast_mae.csv", index=False); C.to_csv(out / "forecast_comparisons.csv", index=False)
    print("Wrote results/forecast_mae.csv and results/forecast_comparisons.csv")


if __name__ == "__main__":
    main()
