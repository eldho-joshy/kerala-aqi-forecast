"""forecast_eval_gb.py: third analysis - does a NONLINEAR model find a weather benefit?

Answers the objection "you only tried ridge". Identical to forecast_eval.py (same
features, test window 2022-01-01+, 30-day refits, climatology from past data only,
block bootstrap, spike flag) except every learned model (ar1, ar, ar_w, ar_w_oracle)
uses HistGradientBoostingRegressor with FIXED settings, no tuning:
  loss=absolute_error, max_iter=100, learning_rate=0.05, max_depth=3,
  min_samples_leaf=40, l2_regularization=1.0, random_state=0.
Run on BOTH datasets: raw (as published) and qc (frozen runs and post-gap days masked,
see forecast_eval_qc.py). Same verdict rule as the QC run: HELPS if weather helps in
>= 60% of evaluated cities, NO if <= 25%, else MIXED; 'helps' = 95% CI of
MAE(ar)-MAE(ar_w) entirely > 0 in BOTH full and clean scenarios.
Overall: HELPS only if both datasets say HELPS; NO only if both say NO; else MIXED.
Run from the project root:  python -W ignore src/forecast_eval_gb.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
import forecast_eval as fe
import forecast_eval_qc as qc


def gb_fit_predict(Xtr, ytr, Xte):
    m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=100, learning_rate=0.05,
                                      max_depth=3, min_samples_leaf=40, l2_regularization=1.0,
                                      early_stopping=False, random_state=0)
    m.fit(Xtr.values, ytr.values)
    return m.predict(Xte.values)


fe.ridge_fit_predict = gb_fit_predict   # predict_city looks this up at call time


def run(dataset, rng):
    rows, cmp_rows = [], []
    for c in fe.CITIES:
        try:
            a, w = fe.load(c)
        except Exception as e:
            print(f"skip {c}: {e}"); continue
        if dataset == "qc":
            a = qc.qc_mask(a)[0]
        df = fe.predict_city(a, w)
        if len(df) < fe.MIN_TEST:
            print(f"[{dataset}] {c}: not evaluable ({len(df)} test days)"); continue
        for scen, d in [("full", df), ("clean", df[~df["flag"]])]:
            if len(d) < fe.MIN_TEST: continue
            e = {m: (d[m] - d["y"]).abs() for m in fe.MODELS}
            row = {"dataset": dataset, "city": c, "scenario": scen, "n": len(d)}
            for m in fe.MODELS: row[f"MAE_{m}"] = e[m].mean()
            rows.append(row)
            for name, base, chal in [("ar_w_vs_ar", "ar", "ar_w"), ("ar_vs_persistence", "persistence", "ar"),
                                     ("oracle_vs_ar", "ar", "ar_w_oracle")]:
                dm, lo, hi = fe.block_ci((e[base] - e[chal]).values, rng)
                cmp_rows.append({"dataset": dataset, "city": c, "scenario": scen, "comparison": name,
                                 "dMAE": dm, "lo": lo, "hi": hi, "n": len(d)})
    return pd.DataFrame(rows), pd.DataFrame(cmp_rows)


def verdict(C):
    q = C[C.comparison == "ar_w_vs_ar"]
    res = {c: bool(len(s) == 2 and (s["lo"] > 0).all()) for c, s in q.groupby("city")}
    k, n = sum(res.values()), len(res)
    return (("HELPS" if k >= 0.6 * n else "NO" if k <= 0.25 * n else "MIXED") if n else "n/a"), k, n, res


def main():
    rng = np.random.default_rng(0)
    pd.set_option("display.width", 220)
    allR, allC, V = [], [], {}
    for ds in ["raw", "qc"]:
        R, C = run(ds, rng)
        if R.empty: continue
        allR.append(R); allC.append(C)
        print(f"\n===== GRADIENT BOOSTING, dataset={ds} =====")
        print(R.drop(columns="dataset").round(2).to_string(index=False))
        print(C[C.comparison == "ar_w_vs_ar"].drop(columns="dataset").round(2).to_string(index=False))
        V[ds] = verdict(C)
        v, k, n, res = V[ds]
        print(f"[{ds}] weather helps in {k}/{n} cities -> {v}  {res}")
    vs = {d: V[d][0] for d in V}
    overall = "HELPS" if all(v == "HELPS" for v in vs.values()) else "NO" if all(v == "NO" for v in vs.values()) else "MIXED"
    print(f"\nGB OVERALL VERDICT: {vs} -> {overall}")
    out = fe.ROOT / "results"; out.mkdir(exist_ok=True)
    pd.concat(allR).to_csv(out / "forecast_mae_gb.csv", index=False)
    pd.concat(allC).to_csv(out / "forecast_comparisons_gb.csv", index=False)
    print("Wrote results/forecast_mae_gb.csv and results/forecast_comparisons_gb.csv")


if __name__ == "__main__":
    main()
