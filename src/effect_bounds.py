"""effect_bounds.py: how large a weather benefit is still consistent with the data?

A non-significant result is not evidence of no effect. For each city and analysis this
converts the 95% CI of the MAE gain (autoregression minus autoregression+weather) into
percent of the autoregression's MAE:
  best_case_gain_pct = upper CI bound / MAE_ar * 100   (largest benefit the data allow)
  worst_case_pct     = lower CI bound / MAE_ar * 100   (negative = weather could hurt this much)
A small best_case_gain_pct means the data rule out any useful benefit, not just a large one.
Reads results/*.csv, writes results/effect_bounds.csv. Run from the project root:
  python src/effect_bounds.py
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
R = ROOT / "results"


def load(cmp_file, mae_file, model, dataset, ds_col=False):
    c, m = pd.read_csv(R / cmp_file), pd.read_csv(R / mae_file)
    if ds_col:
        c, m = c[c.dataset == dataset], m[m.dataset == dataset]
    c = c[(c.comparison == "ar_w_vs_ar") & (c.scenario == "full")]
    m = m[m.scenario == "full"][["city", "MAE_ar"]]
    d = c.merge(m, on="city")
    d["best_case_gain_pct"] = 100 * d["hi"] / d["MAE_ar"]
    d["worst_case_pct"] = 100 * d["lo"] / d["MAE_ar"]
    d["model"], d["dataset"] = model, dataset
    return d[["model", "dataset", "city", "dMAE", "lo", "hi", "MAE_ar", "best_case_gain_pct", "worst_case_pct"]]


parts = [load("forecast_comparisons.csv", "forecast_mae.csv", "ridge", "raw"),
         load("forecast_comparisons_qc.csv", "forecast_mae_qc.csv", "ridge", "qc")]
if (R / "forecast_comparisons_gb.csv").exists():
    parts += [load("forecast_comparisons_gb.csv", "forecast_mae_gb.csv", "gradient boosting", ds, True)
              for ds in ["raw", "qc"]]
D = pd.concat(parts)
pd.set_option("display.width", 200)
print(D.round(2).to_string(index=False))
D.to_csv(R / "effect_bounds.csv", index=False)
print("\nLargest benefit consistent with the data (best_case_gain_pct), by analysis:")
print(D.groupby(["model", "dataset"])["best_case_gain_pct"].agg(["min", "median", "max"]).round(1))
print("\nWrote results/effect_bounds.csv")
