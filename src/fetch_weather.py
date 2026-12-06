"""Fetch hourly ERA5 weather for the 8 Kerala cities from Open-Meteo and aggregate to LOCAL (IST) days.

Source: Open-Meteo Historical Weather API (ERA5 reanalysis, 0.25 deg). Free for non-commercial use;
attribution required (CC BY 4.0). https://open-meteo.com/en/terms
Hourly values are requested in Asia/Kolkata time, so a "day" here is the IST calendar day (00:00-23:59).

Usage:  python src/fetch_weather.py
Writes: data/raw/weather/<City>.json (raw), data/processed/weather_daily_<City>.csv, results/weather_audit.csv
"""
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "weather"
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
START, END = "2017-07-01", "2023-12-31"
# City reference points (approximate city centres). Kochi, Ernakulam and Eloor lie within about 15 km of each other.
CITIES = {"Thiruvananthapuram": (8.52, 76.94), "Kochi": (9.93, 76.27), "Ernakulam": (9.98, 76.28), "Eloor": (10.07, 76.30),
          "Thrissur": (10.53, 76.21), "Kozhikode": (11.25, 75.78), "Kannur": (11.87, 75.37), "Kollam": (8.88, 76.59)}
HOURLY = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m", "wind_direction_10m",
          "surface_pressure", "cloud_cover"]
API = "https://archive-api.open-meteo.com/v1/archive"


def fetch(city, lat, lon):
    f = RAW / f"{city}.json"
    if f.exists():
        return json.loads(f.read_text())
    q = urllib.parse.urlencode({"latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
                                "hourly": ",".join(HOURLY), "timezone": "Asia/Kolkata", "models": "era5"})
    req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": "kerala-aqi-forecast (research)"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                data = json.loads(r.read())
            RAW.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(data))
            return data
        except urllib.error.HTTPError as e:
            print(f"  !! {city}: HTTP {e.code}: {e.read()[:300]!r}")
            if e.code == 429:
                time.sleep(30)
            else:
                return None
        except Exception as e:
            print(f"  !! {city}: {e}"); time.sleep(5)
    return None


def daily(data):
    h = pd.DataFrame(data["hourly"]); h["time"] = pd.to_datetime(h["time"])
    h["date"] = h["time"].dt.normalize()
    rad = np.deg2rad(h["wind_direction_10m"])
    h["u"] = -h["wind_speed_10m"] * np.sin(rad)           # meteorological convention: direction wind comes FROM
    h["v"] = -h["wind_speed_10m"] * np.cos(rad)
    g = h.groupby("date")
    d = pd.DataFrame({"temp_mean": g["temperature_2m"].mean(), "rh_mean": g["relative_humidity_2m"].mean(),
                      "rain_mm": g["precipitation"].sum(min_count=20), "wind_mean": g["wind_speed_10m"].mean(),
                      "wind_max": g["wind_speed_10m"].max(), "u_mean": g["u"].mean(), "v_mean": g["v"].mean(),
                      "pressure_mean": g["surface_pressure"].mean(), "cloud_mean": g["cloud_cover"].mean(),
                      "hours": g["temperature_2m"].count()})
    return d


def main():
    PROC.mkdir(parents=True, exist_ok=True); RES.mkdir(exist_ok=True)
    rows = []
    for city, (lat, lon) in CITIES.items():
        print(f"=== {city} ({lat}, {lon}) ===")
        data = fetch(city, lat, lon)
        if not data or "hourly" not in data:
            rows.append({"city": city, "status": "failed"}); continue
        d = daily(data)
        d.round(3).to_csv(PROC / f"weather_daily_{city}.csv")
        full_days = (d["hours"] == 24).mean()
        annual = d["rain_mm"].groupby(d.index.year).sum().round(0).to_dict()
        print(f"  {d.index.min().date()} -> {d.index.max().date()} | {len(d)} days | complete days {full_days:.1%} "
              f"| grid point used: ({data.get('latitude')}, {data.get('longitude')})")
        print("  annual rain mm:", annual)
        print(f"  temp mean {d.temp_mean.mean():.1f} C, humidity {d.rh_mean.mean():.0f}%, "
              f"days with rain>2.5 mm: {(d.rain_mm > 2.5).mean():.0%}")
        rows.append({"city": city, "status": "ok", "days": len(d), "complete_days": round(full_days, 3),
                     "grid_lat": data.get("latitude"), "grid_lon": data.get("longitude"),
                     "rain_mm_per_year_2018_2022": round(d.rain_mm["2018":"2022"].sum() / 5, 0),
                     "temp_mean": round(d.temp_mean.mean(), 1), "rain_days_gt_2.5mm": round((d.rain_mm > 2.5).mean(), 3)})
        time.sleep(2)
    out = pd.DataFrame(rows); out.to_csv(RES / "weather_audit.csv", index=False)
    print("\n", out.to_string(index=False)); print("\nWrote results/weather_audit.csv")


if __name__ == "__main__":
    sys.exit(main())
