"""Data audit for Kerala city AQI (CPCB daily bulletins via urbanemissions.info, CC BY 4.0 per the Zenodo record).

Run BEFORE any modelling. It answers: do the files exist, what are the columns, how many days are
actually present per city and year, how long are the gaps, and is there enough variation to forecast?

Usage:  python src/audit_aqi.py
Writes: results/aqi_audit.csv  (one row per city); raw files go to data/raw/aqi/ (gitignored).
"""
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "aqi"
RES = ROOT / "results"
URL = "https://urbanemissions.info/wp-content/uploads/ncap/aqibulletins/{city}_AQIBulletins.csv"
CITIES = ["Kochi", "Ernakulam", "Thiruvananthapuram", "Kozhikode", "Thrissur", "Kollam", "Kannur", "Eloor"]


def fetch(city):
    f = RAW / f"{city}.csv"
    if f.exists():
        return f
    RAW.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL.format(city=city), headers={"User-Agent": "Mozilla/5.0 (data audit)"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            f.write_bytes(r.read())
    except Exception as e:                              # report, do not crash: some city files may not exist
        print(f"  !! {city}: download failed ({e})")
        return None
    return f


def find_cols(df):
    """Pick the AQI value column by name, never by position (an earlier version picked 'No. Stations' by mistake)."""
    date = next((c for c in df.columns if "date" in c.lower()), df.columns[0])
    num = [c for c in df.columns if c != date and pd.api.types.is_numeric_dtype(df[c]) and "station" not in c.lower()]
    aqi = next((c for c in num if "index" in c.lower() or "aqi" in c.lower()), None)
    cat = next((c for c in df.columns if "quality" in c.lower() or "categ" in c.lower()), None)
    pol = next((c for c in df.columns if "pollutant" in c.lower()), None)
    return date, aqi, cat, pol


def main():
    rows = []
    for city in CITIES:
        print(f"\n=== {city} ===")
        f = fetch(city)
        if f is None:
            rows.append({"city": city, "status": "download failed"}); continue
        df = pd.read_csv(f)
        print("columns:", list(df.columns))
        print(df.head(3).to_string(index=False))
        dcol, acol, ccol, pcol = find_cols(df)
        if acol is None:
            print("  !! no numeric AQI column found"); rows.append({"city": city, "status": "no AQI column"}); continue
        df[dcol] = pd.to_datetime(df[dcol], errors="coerce", dayfirst=False)
        df = df.dropna(subset=[dcol]).drop_duplicates(subset=[dcol]).sort_values(dcol)
        s = df.set_index(dcol)[acol].astype(float)
        full = pd.date_range(s.index.min(), s.index.max(), freq="D")
        present = s.reindex(full)
        miss = present.isna()
        gaps = (miss != miss.shift()).cumsum()
        longest = int(miss.groupby(gaps).sum().max()) if miss.any() else 0
        cov = present.notna().groupby(present.index.year).mean().round(2)
        print(f"  date col '{dcol}', AQI col '{acol}', category col '{ccol}'")
        print(f"  {s.index.min().date()} -> {s.index.max().date()}  | {len(s)} days present of {len(full)} "
              f"({len(s)/len(full):.0%}) | longest gap {longest} days")
        print("  coverage by year:", cov.to_dict())
        print(f"  AQI mean {s.mean():.0f}, median {s.median():.0f}, sd {s.std():.0f}, max {s.max():.0f}; "
              f"share of days AQI>100: {(s>100).mean():.0%}; lag-1 autocorrelation: {s.reindex(full).autocorr(1):.2f}")
        both = (present.notna() & present.shift(-1).notna()).sum()
        print(f"  usable consecutive-day pairs (today and tomorrow both present): {int(both)}")
        if ccol:
            print("  category share:", (df[ccol].value_counts(normalize=True).round(2)).to_dict())
        if pcol:
            print("  prominent pollutant share:", (df[pcol].value_counts(normalize=True).round(2)).to_dict())
        rows.append({"city": city, "status": "ok", "first": s.index.min().date(), "last": s.index.max().date(),
                     "days_present": len(s), "days_span": len(full), "coverage": round(len(s) / len(full), 3),
                     "longest_gap_days": longest, "usable_day_pairs": int(both), "aqi_mean": round(s.mean(), 1), "aqi_sd": round(s.std(), 1),
                     "share_aqi_gt_100": round((s > 100).mean(), 3), "lag1_autocorr": round(s.reindex(full).autocorr(1), 3)})
    RES.mkdir(exist_ok=True)
    out = pd.DataFrame(rows); out.to_csv(RES / "aqi_audit.csv", index=False)
    print("\n", out.to_string(index=False)); print("\nWrote results/aqi_audit.csv")


if __name__ == "__main__":
    sys.exit(main())