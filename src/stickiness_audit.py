"""stickiness_audit.py: why does 'tomorrow = today' beat an autoregression?

Checks, per city and year, how often consecutive daily AQI values are IDENTICAL or
nearly so (stale / forward-filled / frozen-sensor signature), how long the longest
identical run is, how big day-to-day moves are, and whether values right after a
missing day behave differently (post-gap artifact hypothesis).
Run from the project root:  python src/stickiness_audit.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
CITIES = ["Thiruvananthapuram", "Kochi", "Ernakulam", "Eloor",
          "Thrissur", "Kozhikode", "Kannur", "Kollam"]


def load(city):
    a = pd.read_csv(ROOT / "data/raw/aqi" / f"{city}.csv")
    a.columns = [c.strip() for c in a.columns]
    a["date"] = pd.to_datetime(a["date"], errors="coerce")
    a["aqi"] = pd.to_numeric(a["Index Value"], errors="coerce")
    a = a.dropna(subset=["date", "aqi"]).groupby("date")["aqi"].mean()
    return a.reindex(pd.date_range(a.index.min(), a.index.max(), freq="D"))


def longest_run(s):
    s = s.dropna(); best = cur = 1; bd = s.index[0]
    for i in range(1, len(s)):
        if s.iloc[i] == s.iloc[i - 1] and (s.index[i] - s.index[i - 1]).days == 1:
            cur += 1
            if cur > best: best, bd = cur, s.index[i]
        else:
            cur = 1
    return best, bd


def main():
    pd.set_option("display.width", 200)
    yearly, summ, gap = [], [], []
    for c in CITIES:
        try:
            a = load(c)
        except Exception as e:
            print(f"skip {c}: {e}"); continue
        prev = a.shift(1); pair = a.notna() & prev.notna()
        d = (a - prev)[pair]
        for y, g in d.groupby(d.index.year):
            yearly.append({"city": c, "year": y, "pairs": len(g),
                           "pct_identical": round(100 * (g == 0).mean(), 1),
                           "pct_within2": round(100 * (g.abs() <= 2).mean(), 1),
                           "median_abs_move": round(g.abs().median(), 1)})
        n, dt = longest_run(a)
        summ.append({"city": c, "obs_days": int(a.notna().sum()), "pct_identical_all": round(100 * (d == 0).mean(), 1),
                     "longest_identical_run": n, "run_ends": str(dt.date())})
        # post-gap: first observed day after >=1 missing day, compared to last observed value before the gap
        last = a.ffill().shift(1)
        miss_before = a.notna() & prev.isna() & last.notna()
        mv = (a - last)[miss_before].abs(); nv = d.abs()
        gap.append({"city": c, "n_postgap": int(miss_before.sum()),
                    "median_abs_move_postgap": round(mv.median(), 1) if len(mv) else np.nan,
                    "p90_postgap": round(mv.quantile(.9), 1) if len(mv) else np.nan,
                    "median_abs_move_consecutive": round(nv.median(), 1),
                    "p90_consecutive": round(nv.quantile(.9), 1)})
    Y = pd.DataFrame(yearly)
    print("Overall:"); print(pd.DataFrame(summ).to_string(index=False))
    print("\n% of consecutive-day pairs with IDENTICAL AQI, by year:")
    print(Y.pivot(index="city", columns="year", values="pct_identical").to_string())
    print("\nMedian absolute day-to-day move, by year:")
    print(Y.pivot(index="city", columns="year", values="median_abs_move").to_string())
    print("\nFirst day after a gap vs normal consecutive days:")
    print(pd.DataFrame(gap).to_string(index=False))
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    Y.to_csv(out / "aqi_stickiness_by_year.csv", index=False)
    print("\nWrote results/aqi_stickiness_by_year.csv")


if __name__ == "__main__":
    main()
