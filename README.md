# Does weather help forecast next-day air quality in Kerala?

**Short answer: no detectable benefit.** Across eight Kerala cities, adding ERA5 weather to an autoregressive model did not reliably improve next-day AQI forecasts. Under the decision rules fixed in advance the weather model helped in 0 of 8 cities (ridge) and in at most 1 of 8 (gradient boosting, published data; 0 of 7 after data-quality masking). In several cities it made forecasts significantly worse.

![Weather effect by city](docs/weather_effect.png)

*MAE gain from adding weather to an autoregression (positive = weather helps). Thrissur has no QC-masked rows because too few test days survived. Bars are 95% block-bootstrap intervals, "full" test scenario. Source: `results/forecast_comparisons*.csv`.*

## What was asked

At the end of day *t*, can weather known on day *t* improve the forecast of day *t+1* AQI beyond (a) persistence, (b) a seasonal climatology and (c) an autoregression on the AQI itself?

## Data

| Source | What | Notes |
|---|---|---|
| CPCB daily city AQI bulletins, redistributed by [Urban Emissions](https://urbanemissions.info) | Daily AQI, 8 Kerala cities | Single series per city, not station-level |
| [Open-Meteo](https://open-meteo.com) historical API (ERA5 reanalysis) | Hourly weather aggregated to IST days | Temperature, humidity, rain, wind (speed, u, v), pressure, cloud |

Raw data is not committed. `src/audit_aqi.py` and `src/fetch_weather.py` download it. Please credit the original sources if you reuse the results; Open-Meteo data is CC BY 4.0 and contains modified Copernicus ERA5 data.

## Method

- **Test:** origins from 2022-01-01 to the end of the data; expanding window, refit every 30 days. Climatologies (month-of-year means) are re-estimated from data before each refit only.
- **Models:** persistence, climatology, AR(1) on anomalies, an autoregression (lags 0-2 plus a 7-day mean), the same plus weather known at day *t*, and an **oracle** that adds day *t+1* weather (an upper bound; it would need a weather forecast).
- **Learners:** ridge (fixed penalty) and gradient boosting (fixed settings). Nothing is tuned.
- **Question and decision rule, written in the script headers before running:** compare *autoregression + weather* with *autoregression*. Weather "helps" in a city only if the 95% moving-block-bootstrap interval of the MAE difference lies entirely above zero in both the full and the spike-free scenario.

## Findings

1. **Weather did not help.** The primary ridge analysis gave 0 of 8 cities, the QC-masked ridge run 0 of 7, and gradient boosting 1 of 8 (published data) and 0 of 7 (QC-masked).
2. **Thiruvananthapuram bounds the effect.** It has the cleanest series (full coverage, no frozen runs). The ridge MAE gain from weather is -0.02 AQI points (95% CI -0.35 to +0.31), against an MAE of about 10.4. If weather helps there at all, it is by a few percent at most. `src/effect_bounds.py` converts every city's interval into the largest benefit the data still allow (`results/effect_bounds.csv`), because a non-significant result is not evidence of no effect. In the four cities least affected by frozen values (Thiruvananthapuram, Kochi, Ernakulam, Kollam) every analysis rules out a gain larger than about 5% of the autoregression's error; a gain of 1-3% cannot be ruled out. Across all cities and analyses the median upper bound is about 0.4-2%.
3. **One nominal hit, not robust.** Gradient boosting shows +0.28 (CI +0.07 to +0.51) in Thiruvananthapuram on published data, which shrinks to +0.18 (CI -0.02 to +0.42) after QC masking. With eight cities, about 0.4 false positives at the 95% level are expected by chance, and no multiple-comparison correction is applied.
4. **Weather sometimes hurt.** Adding weather significantly worsened the forecast in Kozhikode and Kollam (QC-masked ridge run), in Eloor and Thrissur (primary ridge run), and in Kochi, Thrissur and Kollam (gradient boosting, published data), possibly because weak features add noise; this explanation was not tested.
5. **Even a perfect weather forecast did not help.** The oracle with next-day weather never beat the honest model by a meaningful margin.
6. **Data quality matters more than weather.** Several cities contain frozen or repeated values (Eloor 2021-22: roughly half of consecutive days identical, with a 43-day identical run; Kozhikode 2023: 73%; Kannur 2023: 46%; Thrissur 2021-23: 19-29%). In those cities "tomorrow equals today" wins because the series is stale, and their results are not interpretable as air-quality findings. The first reading after a missing day is also noisier (Kochi: median move 19 vs 9; Kollam 16 vs 9).

## What was fixed in advance and what was not

| Analysis | Script | Status |
|---|---|---|
| Lag/alignment diagnostic | `align_check.py` | Exploratory (v1 was flawed by seasonality and replaced) |
| Primary forecast evaluation (ridge) | `forecast_eval.py` | Rules written in the script header before the real-data run |
| Data-quality audit | `stickiness_audit.py` | Run after the primary result |
| QC-masked re-run | `forecast_eval_qc.py` | **Post hoc**, specified after the audit and before running |
| Gradient-boosting check | `forecast_eval_gb.py` | Rules written in the script header before the real-data run |

All three forecast analyses are reported, including the ones that agree.

**Caveat on "fixed in advance":** the rules were written into each script's header and the scripts were not run until after that, but this project was not under version control while the analyses ran, so there is no timestamped commit proving the order. Treat "pre-specified" as the author's account, not an audited pre-registration.

## Limitations

- **Low power.** Test windows are about 180-700 evaluable days per city. "No detectable effect" is not "no effect"; `src/effect_bounds.py` reports how large a benefit each interval still allows.
- **Daily bulletin series.** AQI is a worst-pollutant sub-index, so it mixes mechanisms that respond differently to weather. No pollutant-level modelling was done.
- **Reanalysis weather.** ERA5 is gridded, not station-measured, and real forecasting would use weather forecasts, not observations.
- **Non-independent cities.** Kochi, Ernakulam and Eloor share nearly identical weather inputs.
- **Data quality.** Frozen values, post-gap artifacts and a change in behaviour between the training years and 2022-23 undermine models trained on earlier years in some cities. The QC rules are post hoc and only catch runs of five or more identical days.
- **Model coverage.** One linear and one tree-based learner with fixed settings; no tuning, no exogenous events (e.g. Diwali firework spikes).
- **Spike flag** uses a centered rolling median (future information) for evaluation only, never for features.
- **No multiple-comparison correction** across cities and analyses.
- **Metric.** MAE only; no probabilistic or exceedance-based evaluation.

## Reproduce

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows
pip install -r requirements.txt
python src/audit_aqi.py            # downloads AQI bulletins, writes results/aqi_audit.csv
python src/fetch_weather.py        # downloads ERA5 daily weather
python src/align_check.py
python src/forecast_eval.py
python src/stickiness_audit.py
python -W ignore src/forecast_eval_qc.py
python -W ignore src/forecast_eval_gb.py
python src/effect_bounds.py
python src/make_figure.py
```

## License

MIT.
