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
DATA_VERSION = "xg-2026-11-26"                           # date of the last xG refit
F = workflow.final_model(YEARS, DATA_VERSION)              # every fit cached after the first run
inp = project.inputs_final(2026, F["mfit"], F["ppfit"], F["finfit_fx"], F["penfit"], F["pos"])
proj, pts, model = project.project_current(2026, inp, F["s"], tau_n0=400)
```

`DATA_VERSION` labels the data (date of the last xG refit); change it only when the data change. The data start in `config.FIRST_SEASON` (2015 by default; `config.set_first_season(...)`). Player-season keys are `player * 100 + (season - 2000)` (`config.ps_key`, `key_player`, `key_season`); cache file names carry the key encoding and the first season. Cache keys of fits also carry the prior options (`config.prior_tag()`), so changing `config.USAGE_PRIOR` never reuses fits made with the other setting.

## Notebooks

| Notebook | Content |
|---|---|
| `01_final_model` | Update data, refit xG, final model, leaderboards |
| `02_current_projection` | Projected standings of the current season |
| `03_standings_backtest` | Projections from late November against final standings, vs baselines (and optional external projections), 2023–2025 |
| `04_game_backtests` | Game-level backtests (v1, v2, v2+pen) |
| `05_refinements` | Tests behind the refinements: penalties, age / rookie prior, goalie shrinkage, current-season smoothing, usage prior |
| `06_deployment_trades` | Deployment model, trades as roster changes, optimal deployment and honest gap, validation on past moves |

## Model

| Component | Model | Tuning |
|---|---|---|
| xG | Logistic GLM, centred splines, season effects on tips / rebounds / rush, flurry adjustment | Game-grouped CV |
| 5v5 | Log-link player-season RAPM, $\lambda_0\|\beta-m\,r-g\,u\|^2+\lambda_1\|D\beta-A\theta\|^2$ (rookie mean $m$, usage $u$ = log 5v5 TOI/GP relative to the position-season median, age drift $a=\theta_0+\theta_1(\text{age}-28)$) | $(\lambda_0,\lambda_1)=(10^4,3\cdot10^5)$; $m,g,\theta$ estimated jointly |
| Chemistry | Rank-4 factorization machine on offensive units, $\mu_U=0.8\times$ activation threshold | Rolling harness |
| Finishing | $\operatorname{logit}P=\operatorname{logit}p+\varphi_{\text{shooter}}-\gamma_{\text{goalie}}$ | Shooters (10, 100); goalies (100, 30) descriptive, (300, 10⁴) predictive |
| PP / PK | Log link, prior $\kappa\cdot$5v5 effect + PP-specific deviation | (30, 300) |
| Penalties | Poisson rates drawn / taken per player-season, value $v$ = net PP goals per penalty | drawn (3, 100), taken (1, 300) |
| Teams | Recent deployment (15 games), multiplicative scale, PP time from penalty rates | Level $c$ and OT rate calibrated on games played |
| Deployment | 4 lines × 3 pairs, PP / PK units, goalie shares; coach mode (usage) and optimal mode; trades as roster changes, anchored on factual strengths | Ice-time limits from past team changes; validated on 309 past in-season moves |

## Modules

| Module | Content |
|---|---|
| `fetch` | API with disk cache, HTML TOI fallback |
| `stints`, `features`, `pipeline` | Stints, shot features, QC, `run_season` |
| `meta` | Names, positions, teams, scores; `player_info` (birth dates, NHL debuts) |
| `xg` | `prep_xg`, `formula`, `cv_xg`, `seq_adjust`, `fit_xg` |
| `rows` | `load_ev`, `load_ev2` (carryover), `load_pp`, `fit_games` (game filter for split-sample fits), designs, `diff_matrix`, `penalty` |
| `rapm` | `fit_ps`, `fit_ll` (optional age / rookie / usage prior, `l1_cur`), `usage_covariate`, `forecast_effects(_prior)`, `player_part`, `residuals_log` |
| `fm` | `fit_ll_fm`, `synergy`, `extremes`, `wild_spectra`, `top_directions` |
| `finishing` | `fit_finishing`, `attach_effects`, `season_tables`, `fit_fin_years`, `cv_goalies`, `cv_goalies_forecast` |
| `special` | `fit_pp` (explicit 5v5 prior), `pp_tables`, `cv_pp` |
| `penalties` | `counts`, `split_half`, `cv`, `fit`, `fit_all`, `value_per_penalty`, `season_table` |
| `value` | `contributions`, `leaderboard`, `season_board`, `pace_board` (iso / ctx / amp), `qoc` (quality of competition / teammates), `unexplained_persistence` |
| `evaluate` | `Harness` (rolling origins), `backtest_games` (v1), `backtest_v2` (+ `v2+pen`), `summarize`, `calibration`, `cv_l1_cur`, `cv_usage` (in-season held-out deviance), `optimizer_split` (honest gap of the optimal deployment) |
| `project` | `TeamModel`, `simulate`, `project_current`, `inputs_final` / `_origin` / `_inseason`, `backtest_standings` |
| `deploy` | Deployment model: `Deployment` (lines, pairs, PP / PK units, goalie shares), `from_recent` (coach mode; last-game, usage or imposed lineup), `strengths`, `with_deployment`, `check_coach` (with roster / allocation / combinations decomposition), `redeploy` (dressing to 12F / 6D, rank cascade, replacement-level call-ups, ice-time ceilings), `toi_limits` (ceilings estimated from past team changes), `optimize` (optimal mode: local search over lines, pairs, slot order, PP / PK units), `coaching_gap` |
| `trade` | Counterfactual deployments: `counterfactual`, `impact` (team ratings, standings, playoff odds), `decompose_5v5` (individual / amplification / chemistry); `roster_trade` (any numbers in / out, any positions, coach or optimal redeployment, anchored on factual strengths) |
| `preseason` | Preseason backtest (`opening_rosters`, `preseason_models`, `backtest` with `oracle_blocks`, `summarize`); forecasts with expected absences (`forecast_season`, `forecast_rest`, `block_forecast`, `fetch_rosters`) |
| `history` | Past in-season moves inferred from game logs (`detect_moves`, `group_events`, `event_table`), validation of trade predictions (`validate`, `window`, `summarize`), one event in detail (`explain`) |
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


## Forecasting with absences

Team strengths can vary during the season (`project.BlockModel`): each team's schedule is cut at every return from
absence, so the lineup is exact game by game, and in each segment the team is redeployed (coach mode) with the
players available, anchored on its measured strength. One redeployment per segment: a team with no absence has
one. Expected absences are given as games missed from the start of the forecast:

```python
missed = {"ANA": {"Ryan Getzlaf": 25, "Ryan Kesler": 40},      # names (as in F["names"]) or player IDs
          "EDM": {8478402: 15}}
# a new season from puck drop: last season's teams, the NHL API's current rosters, ratings forecast to S
fc = preseason.forecast_season(S, project.inputs_origin(S, s, pos=pos, info=info), s, pos, names, missed=missed, limits=L)
# the rest of the current season
fc = preseason.forecast_rest(base, pos, names, st0, fut, missed=missed, limits=L)
fc["table"]                                                      # exp_pts, p10, p90, playoff
```

Use the expected number of games (e.g. the midpoint of a reported range). Validation (`backtest(..., oracle_blocks=4)`, real availability): with at least six
seasons of rating history (2021–2025), the predicted effect of offseason changes is close to calibrated; with
one to three seasons (2016–2018) it is not.
