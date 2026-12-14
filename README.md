# European Electricity Forecasting

Probabilistic day-ahead forecasts of hourly electricity demand (load) and prices for Germany,
France, Spain and the Netherlands, from public grid and weather data. Each forecast is issued at
10:00 UTC for the next day, using only data that existed at that time, and the whole process is
replayed over a full test year (October 2025 to September 2026).

**Live app: [eu-electricity-forecast.streamlit.app](https://eu-electricity-forecast.streamlit.app/)**
shows tomorrow's forecast, the live track record since 25 October 2026, and a backtest explorer.
The free hosting sleeps when nobody visits, so the first load can take a minute or two.

## Results

Test year, 365 daily forecasts of 24 hours each. Baseline: the same hour last week. Skill: how
much lower the MAE is than the baseline's, with a 95% block-bootstrap interval.

| Series | Baseline MAE | LightGBM MAE | Skill [95% CI] | MAPE | 90% range coverage |
|---|---|---|---|---|---|
| DE load | 2.88 GW | 1.39 GW | 52% [45, 57] | 2.6% | 88.2% |
| FR load | 3.54 GW | 1.14 GW | 68% [62, 73] | 2.2% | 89.7% |
| ES load | 1.34 GW | 0.68 GW | 49% [44, 54] | 2.4% | 88.1% |
| NL load | 0.69 GW | 0.35 GW | 49% [45, 54] | 2.6% | 88.0% |
| DE price | 37.4 €/MWh | 22.1 €/MWh | 41% [35, 45] | | 88.1% |
| FR price | 35.9 €/MWh | 23.6 €/MWh | 34% [28, 40] | | 87.8% |
| ES price | 27.9 €/MWh | 18.0 €/MWh | 36% [29, 43] | | 87.8% |
| NL price | 33.7 €/MWh | 19.4 €/MWh | 42% [37, 47] | | 88.2% |

Coverage is for the ranges the live app publishes: adaptive conformal inference around LightGBM
for load, conformalized quantile regression around quantile LightGBM for price.

![Skill by series](docs/img/skill.png)

![90% range coverage by method](docs/img/coverage.png)

- LightGBM beats the same-hour-last-week, 4-week-mean and MSTL baselines in all 8 series
  (Diebold-Mariano tests on daily MAE, Holm-corrected p < 0.001).
- Using weather forecasts instead of observed weather costs 0.3–6% of MAE, and the gap is
  statistically detectable in only 3 of 8 series. Weather itself is worth much more: adding
  it cuts load error by 16–40%.
- On German public holidays the baseline misses by 10.5 GW on average, LightGBM by 1.4 GW,
  about the same as on a normal day.
- Plain quantile regression covers only 66–75% of hours with its 90% range. Recalibrating on
  recent errors gives 84–87%, and adaptive conformal inference brings it to 88–90% for load and
  87–88% for price: close to 90%, still slightly under. For price, conformalized quantile
  regression has the lowest interval (Winkler) score.

Full tables: [`results/`](results). Details: [docs/03](docs/03-lightgbm-features.md#results-test-year-oct-2025--sep-2026),
[docs/05](docs/05-intervals-significance.md#results-test-year-oct-2025--sep-2026).

## Method

- **Task.** At 10:00 UTC on day D, forecast all 24 hours of day D+1. Every input is cut at
  09:00 UTC.
- **Weather.** Training uses observed weather. The target day only ever gets archived weather
  *forecasts* issued two days ahead (Open-Meteo `previous_day2`), so the backtest never uses
  weather a forecaster wouldn't have had.
- **Model.** One LightGBM per country and target, retrained weekly on history up to the issue
  time (from 2021 for load, from 2023 for price). Features: values 2, 7 and 14 days earlier, the last known value and 24 h mean,
  calendar, national holidays and bridge days, weather. Settings were tuned on January–July
  2025, before the test year.
- **Baselines.** Same hour 2 days ago, same hour last week, 4-week mean, MSTL.
- **Ranges.** Quantile LightGBM, plus conformal methods that recalibrate each hour of the day
  on the last 8 weeks of errors, using only errors known at issue time.
- **Evaluation.** Rolling-origin backtest over the whole test year; MAE, MAPE, pinball loss and
  Winkler score; Diebold-Mariano tests with Holm correction; block-bootstrap intervals on skill.
- **Leakage tests.** One test replaces everything after the issue time with 10¹² and checks that
  no forecast changes. Another checks that a training row equals the forecasting row for the
  same hour.

## Live forecasts

GitHub Actions runs `energy-forecast live` every 3 hours ([workflow](.github/workflows/live.yml)).
It replays the last 120 days with the backtest code and publishes tomorrow's forecast to the
[`live` branch](../../tree/live). A later run replaces the day's earlier one unless it had less
data, and the app flags any forecast made before all data up to 09:00 had arrived. Spanish
prices are used in the backtest but not published: their licence forbids it.

## Limitations

- The 24 h rolling temperature feature includes a few hours of *observed* temperature from the
  morning of the issue day, which in real time would be preliminary at best. Small, but it leans
  optimistic ([docs/03](docs/03-lightgbm-features.md#known-limitations-found-in-a-later-review)).
- The price model ignores the issue day's own prices, which are already public at 10:00.
- 90% ranges cover 87–90% of hours, not quite 90%.
- Energy-Charts and Open-Meteo revise recent data, so a fresh run can differ slightly from the
  committed results. Data is not committed because some sources forbid redistribution.
- Not done yet: a zero-shot foundation model (Chronos) for comparison.

## Relevance to retail demand forecasting

What carries over:
- Replenishment needs quantiles of demand, not a point forecast. The quantile and conformal
  methods here produce them, and the same coverage checks tell you whether a "95%" stock level
  really covers 95% of cases.
- Backtesting with only what was known at each issue time, and testing whether a gain is
  significant before trusting it.
- Recalibrating ranges on recent errors, which keeps coverage when the error distribution drifts.

What I would do differently for SKU-level demand:
- Many SKUs sell nothing most weeks. Croston, SBA or TSB as baselines, and scaled error metrics,
  since MAPE breaks on zeros.
- A zero during a stockout is not zero demand. Those weeks need to be flagged and treated as
  censored, not learned as real zeros.
- Judge forecasts by their effect on replenishment: simulate ordering on them and compare fill
  rate, stock held and cost, not only forecast error.

## Run it

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e '.[dev]'
energy-forecast all          # fetch + build + validate (first run: ~5 min)
energy-forecast tune         # pick LightGBM settings on Jan–Jul 2025 (optional, slow)
energy-forecast backtest     # replay the test year for every model (~20 min)
energy-forecast evaluate     # score them → results/
energy-forecast intervals    # compare interval methods
energy-forecast significance # DM tests and skill error bars
pytest
```

The figures above come from `python scripts/make_figures.py` (needs `pip install -e '.[figures]'`).

## Data

| Source | Data | Licence |
|---|---|---|
| [Energy-Charts](https://api.energy-charts.info) (Fraunhofer ISE) | Load, solar, wind, day-ahead prices | Mostly CC BY 4.0; ES prices private use only |
| [Open-Meteo](https://open-meteo.com) | Observed weather and archived forecasts | CC BY 4.0 |

Running the pipeline downloads your own copy to `data/`, one row per UTC hour per country.

## Docs

- [How the code is organised](docs/00-code-guide.md)
- [01 · Data pipeline](docs/01-data-pipeline.md): spec, design decisions, review
- [02 · Baselines and backtesting](docs/02-baselines-backtesting.md): the forecasting task, the backtest, metrics
- [03 · LightGBM with features](docs/03-lightgbm-features.md): weather, calendar, holidays; honest vs oracle weather
- [05 · Intervals and significance](docs/05-intervals-significance.md): conformal calibration, Diebold-Mariano tests, error bars
- [06 · The app](docs/06-app.md): live daily forecasts, public track record, backtest explorer
