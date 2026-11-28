# Hockey-synergies

Package to model NHL performance taking multiplicative amplification between players into account.

`hsyn` turns NHL shift charts and play-by-play into player ratings and team projections. It covers:
- an xG model;
- a log-link RAPM with smoothed player-season effects;
- unit chemistry (a factorization-machine term, plus a spectral test of whether it is needed);
- shooter finishing net of goaltending;
- power play / penalty kill with a 5v5 prior;
- game-level and standings backtests;
- season simulations.

## Install

```bash
git clone https://github.com/olivierribordy/hockey-synergies
cd hockey-synergies
pip install -e ".[test]"
```

Requires Python ≥ 3.9.

## Data directory

All reads and writes go to one data directory, laid out the same way as the original notebook:

```
raw/{game}_pbp.json.gz, _sh.json.gz, _box.json.gz, _T{H,V}.html.gz   cached API responses
stints_{y}.parquet, shots_{y}.parquet, log_{y}.csv                   pipeline.run_season
stints_x_{y}.parquet, shots_x.parquet                                xg.fit_xg
cache/*.pkl                                                          cache.memo (expensive fits)
```

Point the package at it with `hsyn.set_data_dir("~/hockey/data")`, or set the environment variable `HSYN_DATA`. The data is not versioned (see `.gitignore`).

## Quick start

```python
import hsyn
from hsyn import workflow, project

hsyn.set_data_dir("~/hockey/data")
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
F = workflow.final_model(YEARS, tag="2026-11-27")         # cached after the first run
inp = project.inputs_final(2026, F["mfit"], F["ppfit"], F["finfit"])
proj, pts, model = project.project_current(2026, inp, F["s"])
```

The `notebooks/` folder contains thin drivers:

| Notebook | Content |
|---|---|
| `01_final_model` | Update data, refit xG, final model, leaderboards |
| `02_current_projection` | Projected standings of the current season |
| `03_standings_backtest` | Projections from Nov. 27 against final standings, vs baselines, 2023–2025 |
| `04_game_backtests` | Game-level backtests v1 / v2 |
| `05_projection_variants` | Projection variants (OT-rate shrinkage, in-season refit) and external benchmark |

## Modules (original notebook sections)

| Module | Content | Sections |
|---|---|---|
| `fetch` | API with disk cache, HTML TOI fallback | 1, 3, 3.1 |
| `stints`, `features`, `pipeline` | Stints, shot features, QC, `run_season` | 2, 4–6 |
| `meta` | Names, positions, teams, scores from cached play-by-play | — |
| `xg` | `prep_xg`, `formula`, `cv_xg`, `seq_adjust`, `fit_xg` | 7–9, 19.2 |
| `rows` | `load_ev`, `load_ev2` (carryover), `load_pp`, designs, `diff_matrix`, `penalty` | 10, 11, 15.1, 21 |
| `rapm` | `fit_ps`, `fit_ll`, `forecast_effects`, `player_part`, `residuals_log` | 10–13, 15.2, 16 |
| `fm` | `fit_ll_fm`, `synergy`, `extremes`, `wild_spectra`, `top_directions` | 14, 15, 17 |
| `finishing` | `fit_finishing`, `attach_effects`, `season_tables`, `fit_fin_years` | 20 |
| `special` | `fit_pp` (explicit 5v5 prior), `pp_tables`, `cv_pp` | 21 |
| `penalties` | Penalties drawn / taken: `counts`, `split_half`, `cv`, `fit`, `value_per_penalty`, `season_table` | new |
| `value` | `contributions`, `leaderboard`, `season_board`, `pace_board`, `unexplained_persistence` | 19, 22, 23 |
| `evaluate` | `Harness` (rolling origins), `backtest_games` (v1), `backtest_v2`, `summarize`, `calibration` | 12, 13, 16, 24 |
| `project` | `TeamModel`, `simulate`, `project_current`, `inputs_origin`, `backtest_standings` | step B |
| `cache`, `workflow` | Disk cache of fits; `final_model` loader | — |

## Differences from the notebook

The computations are unchanged. They were checked against the notebook's own functions on a synthetic dataset, where 36 of 40 comparisons are identical to 1e-10. The 4 exceptions involve the chemistry factors, whose eigenvectors have an arbitrary sign: ARPACK uses a random start, and two runs of the old code differ in the same way. In absolute value the factors agree to 1e-9.

What changed:
- **No hidden globals.** Shots, effects and the 5v5 prior are passed as arguments. For example, `special.fit_pp(years, eff5)` replaces the temporary swap of `E5`, and `evaluate.backtest_v2(S, s)` takes the shot table.
- **Generalized xG formula and preparation.** `xg.formula(seasons)` and `prep_xg(df, seasons)` replace `F_SEAS`, `F_SEAS26`, `prep2` and `prep3`, and produce the same strings and columns.
- **`league_stats(y, games)`** can be restricted to the games played before a cutoff, so the standings backtest does not leak.
- **`project.TeamModel`** packages "step B" with:
  - league-centred strengths;
  - the level calibration $c$;
  - tie rates calibrated on the season played.

  In the standings-backtest draft from the chat, "other" goals were added with the home and away indices swapped. That is fixed here: index 0 is home, as in `league_stats`.

## Results

See [`docs/results.md`](docs/results.md) for the validation results, and [`docs/synergy_blog.pdf`](docs/synergy_blog.pdf) for the write-up.

## Tests

```bash
pytest                                   # unit + synthetic end-to-end (about 10 s)
HSYN_DATA=~/hockey/data pytest -m data   # regression on the real data against tests/expected.json (slow)
```
