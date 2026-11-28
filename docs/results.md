# Results

Main validation results of the model. Each one uses only data available before the forecast date.

## Game-level backtest (2023-24 to 2025-26, 3,915 games)

`notebooks/04_game_backtests.ipynb`. Every model is fitted on the earlier seasons, and the actual lineups of each game are used (oracle lineups).

| Model | Log-loss | Note |
|---|---|---|
| Coin flip | 0.6931 | |
| Home ice only | 0.6903 | |
| Last season's team goals | 0.6861 | |
| Raw on-ice xG | 0.6820 | |
| Additive RAPM | 0.6770 | |
| Multiplicative RAPM, 5v5 (v1) | 0.6770 | Calibration slope 1.35 ± 0.13 (too compressed) |
| **+ PP/PK, finishing, goalies (v2)** | **0.6727** | Calibration slope 0.89 ± 0.08 |

Paired differences with v1 (positive = better):
- PP: +0.0021 ± 0.0007
- Finishing and goalies: +0.0030 ± 0.0018
- v2: +0.0043 ± 0.0020

## Standings backtest (projection from late November)

`notebooks/03_standings_backtest.ipynb` and `05_projection_variants.ipynb`.

Cutoffs are 2023-11-27, 2024-11-25 and 2025-11-22, after about 21 games. The last two match the dates of Dom Luszczyszyn's published projections (The Athletic).

Variants:
- **A**: ratings fitted on seasons < S.
- **B**: A, with the OT rate shrunk toward the previous season's rate (`tau_n0=400`).
- **C**: B, with the ratings refitted on the season's games up to the cutoff (`inputs_inseason`).

| 96 team-seasons (2023–2025) | RMSE (pts) | Playoff log-loss | Slope |
|---|---|---|---|
| A | 9.67 | **0.459** | 1.04 |
| B | 9.63 | **0.459** | 1.06 |
| C | **9.47** | 0.472 | 1.07 |
| Points pace, regressed | 10.38 | 0.501 | 1.17 |

| 64 team-seasons (2024–2025) | RMSE (pts) | Playoff log-loss | Slope |
|---|---|---|---|
| C | **10.10** | 0.556 | 0.94 |
| A | 10.42 | **0.535** | 0.94 |
| Points pace, regressed | 10.17 | 0.553 | 1.05 |
| Luszczyszyn (The Athletic) | 10.68 | 0.564 | 0.76 |

**Slope**: regression of final points on projected points. A slope of 1 means the projected gaps between teams were calibrated.

**Reading**:
- None of the RMSE differences is significant. The SE on ΔMSE is about 6–10, so only gaps of about 0.3 point of RMSE could be detected.
- Errors are correlated at about 0.9 across methods. Luck over the remaining ~60 games alone gives about 6 points of RMSE.
- The robust difference is calibration of the spread: this model sits at 0.94–1.07, the regressed pace is too timid (1.17), and the published projection is over-dispersed (0.82 in 2024-25, 0.69 in 2025-26).

## Current season

Projections of 2026-27 made on 2026-11-27, with this model and Luszczyszyn's playoff odds for the same day, are frozen locally (`benchmarks/` in the data folder). They will be scored at the end of the season.

A write-up for a general audience is in `docs/synergy_blog.pdf`.
