"""align_check.py v2: deseasonalized lag scan of AQI vs weather.

Why: v1 correlated raw series. Both AQI and weather follow the monsoon cycle,
so every lag looked alike (rain r ~ -0.4 at all lags) and the 'best lag' was
meaningless. Here the seasonal cycle is removed first, so only day-to-day
co-movement remains.

CAVEAT: the centered rolling window uses future days. This is a DIAGNOSTIC
only. Never use centered-window features in the forecasting model.

Convention: k=-1 means weather ONE DAY EARLIER than the AQI day.
Run from the project root:  python src/align_check.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
CITIES = ["Thiruvananthapuram", "Kochi", "Ernakulam", "Eloor",
          "Thrissur", "Kozhikode", "Kannur", "Kollam"]
VARS = ["rain_mm", "wind_mean", "rh_mean", "temp_mean", "cloud_mean", "pressure_mean"]
KS = list(range(-3, 4))
WIN = 31
SPLIT = pd.Timestamp("2021-01-01")


def load(city):
    a = pd.read_csv(ROOT / "data/raw/aqi" / f"{city}.csv")
    a.columns = [c.strip() for c in a.columns]
    a["date"] = pd.to_datetime(a["date"], errors="coerce")
    a["aqi"] = pd.to_numeric(a["Index Value"], errors="coerce")
    a = a.dropna(subset=["date", "aqi"]).groupby("date")["aqi"].mean()
    w = pd.read_csv(ROOT / "data/processed" / f"weather_daily_{city}.csv")
    dc = "date" if "date" in w.columns else w.columns[0]
    w[dc] = pd.to_datetime(w[dc])
    w = w.set_index(dc).sort_index()
    idx = pd.date_range(w.index.min(), w.index.max(), freq="D")
    return a.reindex(idx), w.reindex(idx)


def deseason(a, w):
    a_d = a - a.rolling(WIN, center=True, min_periods=21).median()
    w_d = pd.DataFrame(index=w.index)
    for v in VARS:
        x = np.log1p(w[v].clip(lower=0)) if v == "rain_mm" else w[v]
        w_d[v] = x - x.rolling(WIN, center=True, min_periods=21).mean()
    return a_d, w_d


def scan(a_d, w_d, mask=None):
    out = {}
    for v in VARS:
        row = {}
        for k in KS:
            x = w_d[v].shift(-k)
            df = pd.concat([a_d, x], axis=1).dropna()
            if mask is not None:
                df = df[mask(df.index)]
            row[k] = spearmanr(df.iloc[:, 0], df.iloc[:, 1])[0] if len(df) > 150 else np.nan
        out[v] = row
    return pd.DataFrame(out).T  # rows=var, cols=k


def main():
    per_city, a_all = {}, {}
    for c in CITIES:
        try:
            a, w = load(c)
        except Exception as e:
            print(f"skip {c}: {e}")
            continue
        a_d, w_d = deseason(a, w)
        a_all[c] = (a, a_d)
        per_city[c] = {"all": scan(a_d, w_d),
                       "h1": scan(a_d, w_d, lambda i: i < SPLIT),
                       "h2": scan(a_d, w_d, lambda i: i >= SPLIT)}
    cities = list(per_city)
    rows = []
    for c in cities:
        for v in VARS:
            for k in KS:
                rows.append({"city": c, "var": v, "k": k, "rho": per_city[c]["all"].loc[v, k],
                             "rho_h1": per_city[c]["h1"].loc[v, k], "rho_h2": per_city[c]["h2"].loc[v, k]})
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 200)

    print("DESEASONALIZED Spearman, AQI(t) vs weather(t+k). k=-1 = weather one day EARLIER")
    print("(median over cities; n cities with that lag as best in brackets)\n")
    med = res.pivot_table(index="var", columns="k", values="rho", aggfunc="median").round(3)
    best = res.loc[res.groupby(["city", "var"])["rho"].apply(lambda s: s.abs().idxmax())]
    cnt = best.pivot_table(index="var", columns="k", values="city", aggfunc="count").reindex(columns=KS).fillna(0).astype(int)
    print("Median rho:"); print(med.to_string()); print("\nBest-|rho| lag counts:"); print(cnt.to_string())

    print("\nPer-city rain_mm and wind_mean:")
    for v in ["rain_mm", "wind_mean"]:
        print(f"--- {v}")
        print(res[res["var"] == v].pivot(index="city", columns="k", values="rho").loc[cities].round(3).to_string())

    print("\nSplit-half stability: best lag in 2017-07..2020 vs 2021..2023")
    for v in ["rain_mm", "rh_mean", "cloud_mean"]:
        def bk(h, c):
            r = per_city[c][h].loc[v].abs()
            return int(r.idxmax()) if r.notna().any() else None
        s = {c: (bk("h1", c), bk("h2", c)) for c in cities}
        ok = {c: t for c, t in s.items() if None not in t}
        agree = sum(1 for a, b in ok.values() if a == b)
        print(f"{v:11s} halves agree in {agree}/{len(ok)} comparable cities  {s}")

    print("\nLag-1 autocorrelation of deseasonalized AQI (persistence strength after removing season):")
    for c in cities:
        a_d = a_all[c][1]
        df = pd.concat([a_d, a_d.shift(1)], axis=1).dropna()
        print(f"  {c:20s} {spearmanr(df.iloc[:,0], df.iloc[:,1])[0]:.3f}")

    print("\nTop-3 deseasonalized spikes (prev day, day, next day raw AQI) - isolated vs multi-day:")
    for c in cities:
        a, a_d = a_all[c]
        for d in a_d.nlargest(3).index:
            pv, nx = a.get(d - pd.Timedelta(days=1)), a.get(d + pd.Timedelta(days=1))
            f = lambda x: "NA" if pd.isna(x) else f"{x:.0f}"
            print(f"  {c:20s} {d.date()}  {f(pv)} -> {f(a[d])} -> {f(nx)}")

    out = ROOT / "results"; out.mkdir(exist_ok=True)
    res.to_csv(out / "aqi_weather_alignment_deseasonalized.csv", index=False)
    print("\nWrote results/aqi_weather_alignment_deseasonalized.csv")


if __name__ == "__main__":
    main()