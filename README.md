# Hockey-synergies

Package to model NHL performance taking multiplicative amplification between players into account.

`hsyn` turns NHL shift charts and play-by-play into player ratings and team projections. It covers:
- an xG model;
- a log-link RAPM with smoothed player-season effects, an age drift and a rookie prior;
- unit chemistry (a factorization-machine term, plus a spectral test of whether it is needed);
- shooter finishing net of goaltending, with separate descriptive and predictive goalie shrinkage;
- power play / penalty kill with a 5v5 prior;
- penalties drawn and taken;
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

All reads and writes go to one data directory:

```
raw/{game}_pbp.json.gz, _sh.json.gz, _box.json.gz, _T{H,V}.html.gz   cached API responses
raw/player_{id}.json.gz                                              birth dates, debuts (meta.player_info)
stints_{y}.parquet, shots_{y}.parquet, log_{y}.csv                   pipeline.run_season
stints_x_{y}.parquet, shots_x.parquet                                xg.fit_xg
cache/*.pkl                                                          cache.memo (expensive fits)
benchmarks/                                                          optional external projections (not versioned)
```

Point the package at it with `hsyn.set_data_dir("~/hockey/data")`, or set the environment variable `HSYN_DATA`. The data is not versioned (see `.gitignore`).

## Quick start

```python
import hsyn
from hsyn import workflow, project

hsyn.set_data_dir("~/hockey/data")
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]
F = workflow.final_model(YEARS, tag="xg-2026-11-26")      # every fit cached after the first run
inp = project.inputs_final(2026, F["mfit"], F["ppfit"], F["finfit_fx"], F["penfit"], F["pos"])
proj, pts, model = project.project_current(2026, inp, F["s"], tau_n0=400)
```

The `tag` labels the data version (date of the last xG refit). Change it only when the data change.

## Notebooks

| Notebook | Content |
|---|---|
| `01_final_model` | Update data, refit xG, final model, leaderboards |
| `02_current_projection` | Projected standings of the current season |
| `03_standings_backtest` | Projections from late November against final standings, vs baselines (and optional external projections), 2023–2025 |
| `04_game_backtests` | Game-level backtests (v1, v2, v2+pen) |
| `05_refinements` | Tests behind the refinements: penalties, age / rookie prior, goalie shrinkage |

## Model

| Component | Model | Tuning |
|---|---|---|
| xG | Logistic GLM, centred splines, season effects on tips / rebounds / rush, flurry adjustment | Game-grouped CV |
| 5v5 | Log-link player-season RAPM, $\lambda_0\|\beta-m\,r\|^2+\lambda_1\|D\beta-A\theta\|^2$ (rookie mean $m$, age drift $a=\theta_0+\theta_1(\text{age}-28)$) | $(\lambda_0,\lambda_1)=(10^4,3\cdot10^5)$; $m,\theta$ estimated jointly |
| Chemistry | Rank-4 factorization machine on offensive units, $\mu_U=0.8\times$ activation threshold | Rolling harness |
| Finishing | $\operatorname{logit}P=\operatorname{logit}p+\varphi_{\text{shooter}}-\gamma_{\text{goalie}}$ | Shooters (10, 100); goalies (100, 30) descriptive, (300, 10⁴) predictive |
| PP / PK | Log link, prior $\kappa\cdot$5v5 effect + PP-specific deviation | (30, 300) |
| Penalties | Poisson rates drawn / taken per player-season, value $v$ = net PP goals per penalty | drawn (3, 100), taken (1, 300) |
| Teams | Recent deployment (15 games), multiplicative scale, PP time from penalty rates | Level $c$ and OT rate calibrated on games played |

## Modules

| Module | Content |
|---|---|
| `fetch` | API with disk cache, HTML TOI fallback |
| `stints`, `features`, `pipeline` | Stints, shot features, QC, `run_season` |
| `meta` | Names, positions, teams, scores; `player_info` (birth dates, NHL debuts) |
| `xg` | `prep_xg`, `formula`, `cv_xg`, `seq_adjust`, `fit_xg` |
| `rows` | `load_ev`, `load_ev2` (carryover), `load_pp`, designs, `diff_matrix`, `penalty` |
| `rapm` | `fit_ps`, `fit_ll` (optional age / rookie prior), `forecast_effects(_prior)`, `player_part`, `residuals_log` |
| `fm` | `fit_ll_fm`, `synergy`, `extremes`, `wild_spectra`, `top_directions` |
| `finishing` | `fit_finishing`, `attach_effects`, `season_tables`, `fit_fin_years`, `cv_goalies`, `cv_goalies_forecast` |
| `special` | `fit_pp` (explicit 5v5 prior), `pp_tables`, `cv_pp` |
| `penalties` | `counts`, `split_half`, `cv`, `fit`, `fit_all`, `value_per_penalty`, `season_table` |
| `value` | `contributions`, `leaderboard`, `season_board`, `pace_board` (iso / ctx / amp), `qoc` (quality of competition / teammates), `unexplained_persistence` |
| `evaluate` | `Harness` (rolling origins), `backtest_games` (v1), `backtest_v2` (+ `v2+pen`), `summarize`, `calibration` |
| `project` | `TeamModel`, `simulate`, `project_current`, `inputs_final` / `_origin` / `_inseason`, `backtest_standings` |
| `deploy` | Deployment model: `Deployment` (lines, pairs, PP / PK units, goalie shares), `from_recent` (coach mode; last-game, usage or imposed lineup), `strengths`, `with_deployment`, `check_coach` (with roster / allocation / combinations decomposition), `redeploy` (dressing to 12F / 6D, rank cascade, replacement-level call-ups, ice-time ceilings), `toi_limits` (ceilings estimated from past team changes), `optimize` (optimal mode: local search over lines, pairs, slot order, PP / PK units), `coaching_gap` |
| `trade` | Counterfactual deployments: `counterfactual`, `impact` (team ratings, standings, playoff odds), `decompose_5v5` (individual / amplification / chemistry); `roster_trade` (any numbers in / out, any positions, coach or optimal redeployment, anchored on factual strengths) |
| `history` | Past in-season moves inferred from game logs (`detect_moves`, `group_events`, `event_table`) and validation of trade predictions (`validate`, `summarize`) |
| `cache`, `workflow` | Disk cache of fits; `final_model` loader |

A game-ID cutoff `upto` is accepted by the loaders and the fits, so that in-season backtests never see games after their cutoff.

## Results

See [`docs/results.md`](docs/results.md) for the validation results, and [`docs/synergy_blog.pdf`](docs/synergy_blog.pdf) for the write-up.

## Tests

```bash
pytest                                   # unit + synthetic end-to-end (about 20 s)
HSYN_DATA=~/hockey/data pytest -m data   # regression on the real data against tests/expected.json (slow)
```

The package started as a refactor of a single research notebook. That refactor was checked against the notebook's own functions on synthetic data: every comparison agreed to $10^{-9}$, up to the arbitrary sign of chemistry eigenvectors.
