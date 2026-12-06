"""forecast_eval_qc.py: SENSITIVITY analysis with data-quality masking (POST-HOC).

Written AFTER stickiness_audit.py showed frozen/stale AQI values in several cities
(Eloor 2021-23, Kozhikode 2023, Kannur 2023, Thrissur 2021-23). It does NOT replace
the primary pre-registered result from forecast_eval.py. Both get reported.

QC rules (fixed before this was run on real data):
  1. Any run of >= 5 consecutive calendar days with the IDENTICAL AQI is treated as a
     frozen sensor: every day of the run is set to missing.
     (Thiruvananthapuram's longest run is 4, so a clean station is untouched.)
  2. The first observed day after a missing day is set to missing (post-gap artifact).
Everything else (models, test window, bootstrap, spike flag) is identical to forecast_eval.py.
Verdict rule (proportional, because fewer cities survive): HELPS if weather helps in
>= 60% of evaluated cities, NO if <= 25%, else MIXED. 'Helps' = 95% CI of MAE(ar)-MAE(ar_w)
entirely > 0 in both full and clean scenarios.
Run from the project root:  python src/forecast_eval_qc.py
"""
import sys
import numpy as np
import pandas as pd
import forecast_eval as fe


def qc_mask(a):
    a = a.copy()
    obs = a.notna()
    # rule 1: frozen runs (calendar-consecutive identical values)
    same = (a == a.shift(1)) & obs & a.shift(1).notna()
    grp = (~same).cumsum()
    run_len = same.groupby(grp).transform("sum") + 1
    frozen = obs & (run_len >= 5)
    # rule 2: first observed day after a gap
    postgap = obs & a.shift(1).isna() & a.ffill().shift(1).notna()
    out = a.mask(frozen | postgap)
    return out, int(frozen.sum()), int(postgap.sum()), int(obs.sum())


def main():
    rng = np.random.default_rng(0)
    rows, cmp_rows = [], []
    for c in fe.CITIES:
        try:
            a, w = fe.load(c)
        except Exception as e:
            print(f"skip {c}: {e}"); continue
        a, nf, npg, nobs = qc_mask(a)
        print(f"{c:20s} observed={nobs:5d} frozen-masked={nf:4d} postgap-masked={npg:4d} kept={int(a.notna().sum())}")
        df = fe.predict_city(a, w)
        if len(df) < fe.MIN_TEST:
            print(f"   -> not evaluable: only {len(df)} test days after QC"); continue
        for scen, d in [("full", df), ("clean", df[~df["flag"]])]:
            if len(d) < fe.MIN_TEST: continue
            e = {m: (d[m] - d["y"]).abs() for m in fe.MODELS}
            row = {"city": c, "scenario": scen, "n": len(d)}
            for m in fe.MODELS: row[f"MAE_{m}"] = e[m].mean()
            rows.append(row)
            for name, base, chal in [("ar_w_vs_ar", "ar", "ar_w"), ("ar_vs_persistence", "persistence", "ar"),
                                     ("ar_w_vs_persistence", "persistence", "ar_w"), ("oracle_vs_ar", "ar", "ar_w_oracle")]:
                dm, lo, hi = fe.block_ci((e[base] - e[chal]).values, rng)
                cmp_rows.append({"city": c, "scenario": scen, "comparison": name,
                                 "dMAE": dm, "lo": lo, "hi": hi, "n": len(d)})
    if not rows:
        print("nothing evaluable"); return
    R, C = pd.DataFrame(rows), pd.DataFrame(cmp_rows)
    pd.set_option("display.width", 220)
    print("\nMAE after QC (lower is better):"); print(R.round(2).to_string(index=False))
    print("\nPaired MAE gain (positive = second model better), 95% CI:"); print(C.round(2).to_string(index=False))
    q = C[C.comparison == "ar_w_vs_ar"]
    res = {c: bool(len(s) == 2 and (s["lo"] > 0).all()) for c, s in q.groupby("city")}
    k, n = sum(res.values()), len(res)
    verdict = "HELPS" if k >= 0.6 * n else "NO" if k <= 0.25 * n else "MIXED"
    print(f"\nQC SENSITIVITY VERDICT: weather helps in {k}/{n} evaluated cities -> {verdict}")
    print(res)
    out = fe.ROOT / "results"; out.mkdir(exist_ok=True)
    R.to_csv(out / "forecast_mae_qc.csv", index=False); C.to_csv(out / "forecast_comparisons_qc.csv", index=False)
    print("Wrote results/forecast_mae_qc.csv and results/forecast_comparisons_qc.csv")


if __name__ == "__main__":
    main()
