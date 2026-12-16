# Results

All results use only data available before the forecast date. Section numbers refer to the original research notebook.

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

`notebooks/03_standings_backtest.ipynb`.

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

## Refinements (Nov. 2026)

Each refinement was kept only if an out-of-sample test supported it.

**Penalties drawn / taken** (`penalties`, notebook 05).
- Value of a penalty: $v=0.161$ net PP goals per weighted penalty (minor = 1, major = 2.5).
- Split-half persistence of per-60 rates: drawn 0.53–0.57, taken 0.46–0.55 per half-season, i.e. about 0.70 / 0.66 per season.
- Shrinkage by game-grouped CV: drawn $(3,100)$, taken $(1,300)$. SD over regulars: 0.83 goals per season.
- In player value: McDavid +3.7 goals in 2025-26 (league best), Zadorov −3.2.
- In team forecasts (team PP time from players' rates): neutral at game level, $+0.0001\pm0.0002$. A first version used in-game TOI as exposure; it leaked game-state information and lost $0.0007\pm0.0002$, and pre-game TOI fixed it.

**Rookie prior and age drift** (`rapm.fit_ll(..., info)`).
- Diagnosis: the plain forecast over-rated rookies by $0.106\pm0.046$ xG/60 on ice. It under-rated players aged 22–24 (+0.043) and over-rated players over 34 (−0.055).
- Fix: jointly estimated rookie mean ($m_{\text{off}}\approx-0.035$, $m_{\text{dfn}}\approx-0.015$, log scale) and linear age drift ($\theta_1\approx-0.001$ per year of age per season, zero near 28).
- Rolling harness, gain over the plain log link: xG $+0.0020\pm0.0010$, goals $+0.0071\pm0.0029$. The residual bias by age and status disappears.

**Goalie shrinkage** (`finishing.cv_goalies`, `cv_goalies_forecast`).
- **Descriptive** (in-season CV, current-season value): $(\lambda_0,\lambda_1)=(100,30)$, i.e. strong shrinkage and little carry-over.
- **Predictive** (rolling CV on the next season's shots): $(300,10^4)$, i.e. a heavily shrunk career level. It beats the former shared setting $(10,100)$ by $1.35\times10^{-4}$ log-loss per shot ($z\approx2.5$).
- At game level, every goalie setting is within the noise ($\pm0.0015$).

**OT rate** in projections: shrunk toward the previous season's rate ($n_0=400$ games). This removes a +1.7 point bias on 2025-26 totals.

**Passing (tested, rejected).** A playmaker's "setup" effect, meaning teammates finishing above their own $\varphi$ while he is on ice, has no split-half persistence (correlation 0.01 on average over 2021–25). So there is no passing component to add beyond on-ice xG.

## Checkpoint: standings backtest with every refinement (Nov. 29, 2026)

Same cutoffs as above (2023-11-27, 2024-11-25, 2025-11-22).
- **Before**: variant A of the previous table.
- **Origin**: ratings from seasons < S, with every refinement (age drift, rookie prior, predictive goalie shrinkage, penalties, shrunk OT rate).
- **In-season**: the same, refitted with the season's games up to the cutoff.

| 96 team-seasons (2023–2025) | RMSE (pts) | Playoff log-loss | Slope | ΔMSE vs before |
|---|---|---|---|---|
| Before | 9.67 | 0.459 | 1.04 | — |
| Origin | 9.51 | 0.442 | 1.19 | +3.0 ± 5.1 |
| **In-season** | **9.12** | **0.436** | 1.21 | **+10.2 ± 6.8** |
| Points pace, regressed | 10.38 | 0.501 | 1.17 | −14.4 ± 13.9 |

| 64 team-seasons (2024–2025) | RMSE (pts) | Playoff log-loss | Slope | ΔMSE vs before |
|---|---|---|---|---|
| Before | 10.42 | 0.535 | 0.94 | — |
| Origin | 10.08 | 0.517 | 1.04 | +6.8 ± 5.6 |
| **In-season** | **9.49** | **0.495** | 1.06 | **+18.5 ± 8.1** |
| Points pace, regressed | 10.17 | 0.553 | 1.05 | +5.1 ± 14.3 |
| Luszczyszyn (The Athletic) | 10.68 | 0.564 | 0.76 | −5.5 ± 10.2 |

RMSE per season:

| Season | Before | Origin | In-season | Luszczyszyn | Regressed pace |
|---|---|---|---|---|---|
| 2023-24 | 7.95 | 8.23 | 8.34 | — | 10.79 |
| 2024-25 | 10.82 | 10.88 | 10.03 | 10.33 | 10.01 |
| 2025-26 | 10.00 | 9.22 | 8.91 | 11.01 | 10.33 |

**Reading:**
- The refined in-season model is the best projection on every pooled metric. Its improvement over the pre-refinement model is about $1.5\sigma$ over three seasons and $2.3\sigma$ over the last two.
- On the two seasons with a published benchmark, it beats Luszczyszyn's projection by 1.2 points of RMSE (9.49 vs 10.68) and 0.07 in playoff log-loss. Paired over the 64 team-seasons: ΔMSE $=+24.0\pm9.6$ ($z\approx2.5$), Δlog-loss $=+0.069\pm0.033$ ($z\approx2.1$).
- **Caution:** the pooled calibration slope rose to about 1.2, meaning the projected gaps between teams are now slightly too narrow. This is driven by 2023-24, whose ratings were fitted on only two seasons; the slope is 1.04–1.06 on 2024–2025.

## Chemistry: spectral test with a calibrated null (Nov. 29, 2026)

**Calibration issue.** The original test computed the pair matrix $M$ from residuals of the strongly shrunk rating fit. Those residuals keep the shrunk part of each player's true effect. That part is player-aligned, and it inflates the extremes of $M$, which the wild bootstrap does not reproduce. On synthetic data without chemistry, observed vs null (top eigenvalue) gives 48,087 vs 33,990 at $(10^4, 3\cdot10^5)$, but 27,910 vs 27,687 at $(300, 3000)$. `fm.spectral_test_sides` uses the weak penalty.

**Results, 2021–2026, 5 bootstrap draws:**

| Side | Chemistry offset | Top eigenvalue vs null | $z$ | Bottom vs null | $z$ |
|---|---|---|---|---|---|
| Offence | none | 85,492 vs 62,892 ± 2,776 | **+8.1** | — | — |
| Offence | final FM | 67,392 vs 62,760 ± 2,850 | +1.6 | −78,703 vs −64,323 ± 6,737 | −2.1 (single outlier) |
| Defence | final FM | 66,564 vs 61,812 ± 3,314 | +1.4 | −63,338 vs −61,728 ± 3,547 | −0.5 |

**Reading:**
- Offensive chemistry survives the calibrated null clearly.
- Its leading directions are localized, with $n_{\text{eff}}$ of 9–14 players: Keller–Schmaltz (ARI/UTA), Marner–Matthews (TOR), Svechnikov–Aho (CAR).
- The FM term absorbs it.
- No defensive chemistry is detectable: the directions are diffuse ($n_{\text{eff}}$ 17–25) and grouped by team. The model stays offensive-only.

## Chemistry over time (Nov. 29, 2026)

**Persistence of pair chemistry** (`fm.pair_persistence`). The residuals come from weakly penalized fits without chemistry, fitted separately on each half-season and each season. The test was validated on synthetic data: $\rho\approx1$ when chemistry is planted stable, $\approx0$ when it is renewed every season.

| Season | $r_{\text{in}}$ (even/odd) | Pairs | $R$ | $r_{\text{across}}$ (s → s+1) | Pairs | $\rho$ |
|---|---|---|---|---|---|---|
| 2021-22 | 0.073 | 3,050 | 0.136 | 0.020 | 1,159 | 0.18 |
| 2022-23 | 0.050 | 3,134 | 0.095 | 0.001 | 1,142 | 0.01 |
| 2023-24 | 0.092 | 3,140 | 0.168 | 0.097 | 1,133 | 0.69 |
| 2024-25 | 0.063 | 3,187 | 0.119 | 0.090 | 1,271 | 0.95 |
| 2025-26 | 0.040 | 3,266 | 0.076 | — | — | — |

**Reading:**
- Chemistry is consistently positive within each season, but weakly reliable per pair ($R\approx0.1$). That is why it is modelled through style vectors pooled over all of a player's pairs.
- Pooled persistence is $\rho\approx0.4\pm0.15$: about half of it carries over to the next season.

**Should old chemistry be forgotten?** Rolling harness, with style vectors estimated on the last $n$ training seasons only (individual effects on all of them), compared with all seasons:

| Chemistry from | xG | Goals | Movers |
|---|---|---|---|
| Last 2 seasons | +0.0001 ± 0.0004 | +0.0000 ± 0.0012 | −0.0002 ± 0.0002 |
| Last season | −0.0010 ± 0.0008 | −0.0019 ± 0.0022 | −0.0009 ± 0.0006 |

Restricting to recent seasons does not help, and one season hurts. Chemistry is data-starved, so more data matters more than recency. The model keeps style vectors that are constant across seasons. For trades, this implies that a player's past chemistry with new linemates is an estimate from a few shared stints at best: it should be read with wide uncertainty.

## In-season smoothing of the current season (Dec. 1, 2026)

Does a player's current season deserve a looser link to his trend than past seasons? The transition into the current season gets its own penalty $\lambda_1^{\text{cur}}$ (`fit_ll(..., l1_cur)`). Rolling origin: each of 2023–2025 cut after 25% and 50% of its games; held-out quasi-Poisson deviance of the rest of the season's 5v5 xG, context refitted with the player part as offset (`evaluate.cv_l1_cur`).

| $\lambda_1^{\text{cur}}$ | $10^4$ | $3\cdot10^4$ | $10^5$ | $3\cdot10^5$ ($=\lambda_1$) | $10^6$ | $3\cdot10^6$ |
|---|---|---|---|---|---|---|
| Δ deviance per cell (vs $\lambda_1$) | +30.0 ± 5.1 | +10.6 ± 2.1 | +1.3 ± 0.5 | 0 | +0.26 ± 0.19 | +0.48 ± 0.25 |

The current season gets the same smoothing as past transitions. Over 20–40 games, current-season xG impact is mostly noise around the trend.

## Usage term of the prior (Dec. 2, 2026)

Prior level $\beta_{i,s}\sim m\,r_{i,s}+g\,u_{i,s}$ with $u=\log(\text{5v5 TOI/GP}/\text{median of the position-season})$, clipped to $[-1.5,1]$, estimated jointly with $m$ and $\theta$ (`config.USAGE_PRIOR`, `rapm.usage_covariate`). Same rolling origin at 10, 25 and 50% of 2023–2025 (`evaluate.cv_usage`):

- Held-out deviance, usage − none: $-2.28\pm0.57$ per cell ($z\approx4$); 8 cells of 9 better, the ninth unchanged; largest gains at 10–25% of the season.
- $\hat g_{\text{off}}=0.17$–$0.19$ in every cell; $\hat g_{\text{dfn}}=0.00\pm0.01$. Coaches' ice time is informative on offense only.
- Effect on the final model: corr(old, new) 0.978 in offense, 1.000 in defense. Depth players and call-ups drop (−0.08 to −0.13 on the log scale), heavily used players gain (McDavid +0.016). The rookie mean $m_{\text{off}}$ goes from −0.029 to −0.013 (part of it was usage).
- Standings backtest (same cutoffs as below): in-season RMSE 9.15 (was 9.12), origin 9.57 (was 9.51), within noise; 2024–2025 in-season 9.52 vs Luszczyszyn 10.68 (was 9.49).
- Optimal deployment, honest gap: unchanged (below).

## Deployment model (Dec. 2026)

4 lines × 3 pairs with independent shares ($t_\ell t_k$), PP / PK units, goalie start shares (`deploy`).

**Coach mode** (`from_recent`): last-game lineup, most-used trios / pairs, 4 PP and 4 PK units from the last 15 games, shares from TOI per game played. Against the strengths measured on every shift (`check_coach`), all 32 teams: correlations O5 0.98, D5 0.98, PP 0.97, PK 0.92, finishing 0.97, goalies 1.00. The 5v5 gap telescopes into roster / allocation / combinations (max-entropy raking): lines × pairs instead of the real combinations cost $+0.001$ GD/game; mean total gap $-0.006$.

**Ice-time limits** from 989 team changes 2021–2025 (≥ 10 games on each side; `toi_limits`): $\Delta T$ 90th percentile 3.0 min (F), 4.1 min (D); $T^{\max}$ (99th percentile of TOI/GP) 20.8 (F), 25.2 (D). Largest increases: Broberg (EDM→STL) +10.2, DeAngelo +10.2, MacDonald +9.9.

**Trades as roster changes** (`trade.roster_trade`): any players in / out, any positions. Dressing: arrivals plus all available players (last lineup + press box of the last 3 games, minus `unavailable`) trimmed to 12F / 6D by usage; an extra player at the other position if short; replacement-level call-ups if the roster is exhausted. Rank cascade by usage relative to the player's own team; PP / PK units keep their F / D composition; ceilings $\min(T^{\max}_{\text{pos}}-T^{\text{other}},T^{\text{old}}+\Delta_{\text{pos}})$. Strengths anchored: $s^{\text{obs}}+s^{\text{dep}}(\text{after})-s^{\text{dep}}(\text{before})$, both deployments built by the same rule.

Composition of 5v4 time (last 15 games, 2026-27): 1 D 85%, 2 D 11%, 0 D 4% (VGK 71% five forwards).

## Validation on past in-season moves (Dec. 2, 2026)

Moves from game logs (consecutive games of a player with two teams), grouped into events (overlapping windows; simultaneous events sharing a team merged). For each team: prediction at the cutoff with in-season fits (6 refit points per season), deployment of its last 15 games; observed xG (and goal) differential per game minus the status-quo expectation on the same games; window up to the team's next move (≤ 30 games, ≥ 5). Slope of observed on predicted (WLS, weights = games, HC1) and paired ΔMSE vs "no change" (`history`).

| Sample | Team-events | Mode | Slope (xG) | ΔMSE vs no change |
|---|---|---|---|---|
| 2023–2025 | 230 | coach | 0.97 ± 0.24 | −0.004 ± 0.002 |
| | | coach, finishing / goalies held | 1.07 ± 0.28 | −0.004 ± 0.002 |
| | | optimal (before and after) | 0.97 ± 0.24 | −0.004 ± 0.002 |
| 2023–2025, \|pred\| > 0.05 | 62 | coach | 0.98 ± 0.25 | −0.013 ± 0.008 |
| 2022 (held out) | 79 | coach | 0.23 ± 0.48 | +0.002 ± 0.005 |
| Combined | 309 | coach | 0.82 ± 0.22 | |

Goals as target (2023–2025): slope 1.5 ± 0.7. Caveat: the dressing rules were fixed after inspecting 2023–2025 events (asymmetric absences: a regular back from a one-game absence counted as a gain of the trade; scratching by model value); before the fixes the slope was 0.45 ± 0.32. 2022 played no part.

## Optimal deployment: honest gap (Dec. 2, 2026)

`deploy.optimize`: local search over lines, pairs, slot order and PP / PK units of the dressed players, unit compositions and ice-time ceilings fixed. Split-sample test (`evaluate.optimizer_split`): 5v5 and PP / PK fitted on even and on odd game IDs; optimize with one half, evaluate with the other; 32 teams × 2 halves.

| PP / PK penalty | Gap in-sample | Gap honest |
|---|---|---|
| (10, 100) | 0.150 ± 0.006 | 0.038 ± 0.007 |
| **(30, 300)** | **0.128 ± 0.005** | **0.049 ± 0.005** |
| (100, 1000) | 0.131 ± 0.005 | 0.049 ± 0.006 |
| (30, 300), with usage prior | 0.126 ± 0.005 | 0.049 ± 0.006 |

About 40% of the apparent coaching gap is real: about +0.05 GD/game. In-sample gaps from `coaching_gap` should be multiplied by about 0.4. Most of the apparent gain is on special teams.

## Data from 2010-11 (Dec. 8, 2026)

Seasons 2010-11 to 2026-27 (`config.FIRST_SEASON = 2010`). Over 99% of games pass the checks; xG calibrated within each season (Σp/ΣG 0.99). Prior estimates barely move ($g_{\text{off}}=0.166$, $g_{\text{dfn}}=0.007$); the top of the 2026-27 leaderboard is unchanged (McDavid 9.18, Draisaitl 9.06, Schaefer 7.62 goals above average).

**Standings backtest, 9 seasons** (2015–2018, 2021–2025; projection from late November; RMSE in points):

| Variant | RMSE |
|---|---|
| In-season model | **10.21** |
| Projection from the season start | 10.59 |
| Pace regressed to the mean | 11.30 |
| Luszczyszyn (2024, 2025 only) | 10.68 (model: 9.52 on the same seasons) |

**Arena bias in shot locations.** Spread across arenas of the home-minus-road shot distance: 1.5–2.4 ft per season before 2021 (MSG up to 8.6 ft), 0.75–0.95 ft from 2022 (puck and player tracking). `xg.rink_adjust` (quantile matching per arena-season, opt-in via `config.RINK_ADJUST`) removes it, but changes nothing downstream (preseason RMSE −0.02; trade slope 2015–19 $0.15\to0.19$). Not used by default.

## Preseason projections from opening-night rosters (Dec. 8–11, 2026)

`preseason.backtest`, 9 seasons, 280 team-seasons (expansion teams excluded). Variants: **static** = end-of-season strengths of $S-1$ with ratings forecast to $S$; **roster** = each team's opening-night roster (first 10 games), redeployed in coach mode; **roster_oracle** = the same with every player's actual availability by quarter of the season (validation, not a forecast); **prev_reg** = last season's points regressed halfway; `_cal` = predicted change shrunk by a factor fitted on the other seasons.

| Variant | First version (Dec. 8) | **Final (Dec. 10)** | $\Delta$MSE vs static | $\Delta$ playoff log-loss |
|---|---|---|---|---|
| static | 12.62 | 12.62 | | |
| roster | 13.00 | **12.53** | $+2.3\pm7.2$ | $+0.012\pm0.022$ |
| roster_cal | 12.62 | **12.45** | $+4.2\pm4.0$ | |
| roster_oracle | 12.57 | **12.03** | $+14.5\pm6.6$ | $+0.042\pm0.019$ |
| prev_reg | 13.40 | 13.40 | | |

Factor on the predicted change (per season, leave-one-season-out): first version 0.3 (roster) and 0.5 (oracle); final 0.40–0.69 (roster) and **0.81–1.12 (oracle)**. With availability known, predicted roster changes are on the right scale, so `roster_oracle` needs no calibration (calibrating it costs variance: 12.15). From opening-night rosters, about 57% of the predicted change is realized: in-season injuries and moves erode it, and `roster_cal` is the forecast to use.

**What changed between the two versions: the deployment, not the ratings.**

| Hypothesis for "predicted changes too large" | Test | Verdict |
|---|---|---|
| Goalie start shares, backups promoted | Shares by rating rank; components | No effect (12.48 vs 12.48); goalies ≤ 0.02 GD/game |
| Impact tied to the team (team effect) | Forecast rating vs single-season rating, movers vs stayers (≥ 40 GP both seasons) | Ratio 0.97 (off), 0.98 (dfn), ±0.07–0.09: impact travels |
| Usage term in the prior | Fits with and without, calibration by volume bin | Low-volume slope 0.20 → 0.24 |
| Level penalty too weak | $\lambda_0=(3,4)\cdot10^4$ | Worse (static 12.73, `roster_oracle_cal` 12.66), changes still ×0.5 |
| Low-volume forecasts too dispersed | Volume shrinkage, leave-one-season-out | Held-out MSE 161.5 vs 159.2 for "no change" |
| **Coach-mode deployment** | Same forecast ratings, actual deployment of $S$ | **Slope 0.99 ± 0.21** ($R^2=0.092$) vs 0.30 ± 0.15 ($R^2=0.013$) |

Player-level calibration by games in $S-1$ (slope of the single-season rating on the forecast, $\geq 40$ GP in $S$): 61+ GP 0.74 (off) / 0.63 (dfn); 1–20 GP with a short history 0.14 / 0.18, veterans with 1–20 GP 0.79 / 0.45. The low-volume slopes are partly selection (promoted players), and fixing them did not help at team level.

Decomposition of the coach-mode change $\Delta_{\text{coach}}$ against the actual deployment of the first 10 games ($\Delta_{\text{act10}}$) and of the full season ($\Delta_{\text{act}}$): $\Delta_{\text{act}}=0.53\,(\pm0.04)\,\Delta_{\text{coach}}$, $\Delta_{\text{act10}}=0.69\,\Delta_{\text{coach}}$, $\Delta_{\text{act}}=0.78\,\Delta_{\text{act10}}$. By player category (rating × change in 5v5 minutes, team sums), slope of actual on predicted: arrivals 0.83 / 0.90, departures 0.63 / 0.68, **stayers 0.29 / 0.30**. Arrivals depend only on the after deployment; departures and stayers on the before. The before was rebuilt from the **last game** of $S-1$ (injuries, rest, call-ups at season's end), so a regular absent from it looked like a role change in the fall. Compressing unit shares toward equal shares (`deploy.compress`) did not help: the change happens within slots.

Fixes, both without fitted parameters:
1. `lineup0="usage"`: start from the most-used units of the last 40 games: $\Delta_{\text{act10}}$ slope 0.69 → 0.79, observed 0.30 → 0.42.
2. **League anchoring** (`preseason.ANCHOR = "league"`, default): the team's strength is its coach deployment minus a league-wide offset per component (the structural gap between idealized and real deployments), instead of $s^{\text{obs}}+s(\text{after})-s(\text{before})$: slope 0.91, $R^2=0.87$ against the first 10 games; observed 0.57; centred MSE 155.5 vs 159.2 for "no change".

**Trades keep team anchoring.** In-season, the last game is the current state and the before reconstruction is good. League anchoring there adds each team's own structural gap (sd of predicted changes 0.052 → 0.091) and lowers the slope (0.72 ± 0.23 → 0.48 ± 0.13). `trade.ANCHOR = "team"` stays the default.

**Trades on 2010+ data** (750 team-events with 5+ games after the move, 2015–2025, team anchoring): slope $0.72\pm0.23$; 2015–19 $0.15\pm0.40$, 2021–25 $1.13\pm0.26$. The era gap ($0.99\pm0.48$, split chosen after inspection) is not explained by arena bias or by the deployment fixes; treated as chance unless it recurs.

**Public additive baselines** (same 750 team-events; predicted change = sum over arrivals minus sum over departures of each player's previous-season value, players with fewer than 10 games = 0). Points: goals + primary assists per game, scale fitted leave-one-season-out. xG plus-minus: on-ice 5v5 xG differential per game / 5 (goals per game, no fit).

| Prediction | Slope | Corr. | $\Delta$MSE vs no change |
| --- | --- | --- | --- |
| Model (coach, team anchoring) | $0.72\pm0.23$ | 0.110 | $-0.0012\pm0.0013$ |
| Model, scale fitted LOSO | $0.89\pm0.34$ | 0.095 | $-0.0010\pm0.0009$ |
| Points, scale fitted LOSO | $0.83\pm0.43$ | 0.073 | $-0.0006\pm0.0008$ |
| xG plus-minus / 5 | $0.67\pm0.56$ | 0.043 | $-0.0002\pm0.0005$ |

Paired $\Delta$MSE, model minus baseline: vs xG plus-minus $-0.0011\pm0.0013$ (calibrated: $-0.0012\pm0.0009$); vs points (calibrated) $-0.0005\pm0.0011$. The model is the only predictor whose signal is detected (slope about $3\sigma$ from 0) and ranks first on every metric, but no paired difference is significant: one trade moves a team by a few hundredths of a goal per game against a residual of about 0.3 over 30 games.

## Chemistry and coaches' choices (Dec. 10, 2026)

Pair synergy $s_{ij}=u_i^\top u_j$ (FM, 2010+ model) among forward pairs with at least 20 hours together at 5v5 (555 pairs): mean $+0.0033$, 73% positive; with 50+ hours (78 pairs), 91% positive. Regression on 555 pairs, HC1:

| Term | $s_{ij}$ | $\cos(u_i,u_j)$ |
|---|---|---|
| log hours together | $+0.0032\pm0.0007$ | $+0.31\pm0.05$ |
| log norms $\|u_i\|\|u_j\|$ | $+0.0026\pm0.0003$ | |
| sum of offensive ratings | $-0.008\pm0.004$ | $+0.97\pm0.47$ |
| product of offensive ratings | $+0.20\pm0.09$ | n.s. |

Without the norms, the sum of ratings looked significant ($+0.0147\pm0.0044$): mostly a norm effect (stars have more ice time, so less shrunk vectors). The robust result: **pairs that last have aligned styles**, net of talent and norms. Coaches keep combinations the model sees as complementary; causality is open (an unmodelled line effect would be absorbed the same way). Known pairs net of talent and longevity: Matthews–Marner 94th percentile; Bergeron–Marchand, McDavid–Draisaitl, Kucherov–Point at or below expectation. Pairs that are almost never apart (the Sedins: cos 0.96, short vectors) have non-identifiable synergy, not zero synergy.

## Chemistry out of sample (Dec. 11, 2026)

Synergy $s_{ij}$ from the fit at origin $S$ (seasons $<S$ only), season $S$ outcomes, 9 seasons.

**Coaches' choices** (forward pairs of the same team in $S$, both with 20+ GP; $\log(1+\text{hours together in }S)$ on standardized $s$ or cosine, controls: both players' TOI, vector norms, hours together in $S-1$ and before, team-season fixed effects; clustered by team-season):

| Pairs | $s$ | cosine |
|---|---|---|
| All (24,695) | $+0.029\pm0.005$ | $+0.023\pm0.004$ |
| Never together before $S$ (9,699) | $-0.009\pm0.010$ | $-0.013\pm0.007$ |

**Performance** (Poisson regression of every 5v5 stint's xG in $S$ on the predicted synergy of the attacking pairs, forecast ratings as offset, context and season effects, clustered by game; $\beta=1$: the predicted synergy materializes):

| Attacking pairs | $\beta$ |
|---|---|
| Forward pairs, 5+ h together before $S$ | $1.48\pm0.28$ |
| Forward pairs, under 5 h | $0.34\pm0.75$ |
| Forward pairs never together | $-0.89\pm0.73$ |
| Pairs with a defenceman | $0.32\pm0.16$ |

**Do new pairs have synergy?** Split-half correlation of each forward pair's excess (log xG together, minus each player's excess away from the other; ratings forecast from earlier seasons), even vs odd games of season $S$, 9 seasons:

| Pairs | $n$ | Correlation |
|---|---|---|
| New (0 h before $S$) | 5,345 | $+0.087\pm0.014$ |
| Some history (< 5 h) | 4,584 | $+0.157\pm0.015$ |
| Established (5+ h) | 2,561 | $+0.259\pm0.020$ |

*Superseded (Dec. 15): this excess omits the "neither player" term, so a team-season deviation from the ratings enters every pair's excess and inflates every correlation; see "Pair classes and the 2×2 excess" below. With it removed, new pairs' synergy is marginal.* (Correlations rise with history partly because longer-running pairs are measured more precisely.)

**Does synergy build with time together?** 1,360 forward pairs lasting three consecutive seasons (excess against the final model's ratings, without synergy): mean excess +4.1%, +6.4%, +4.7% in seasons 1–3; within the same pairs, season 2 minus season 1 $+0.002\pm0.008$, season 3 minus season 1 $-0.010\pm0.008$. No build-up: pairs that last already had a large excess in their first season, so coaches select chemistry rather than pairs learning it.

**Which form of the chemistry term forecasts best?** `evaluate.chem_heldout`: fit on 2010 to mid-season $S$, quasi-Poisson deviance of the rest of $S$ (2024 and 2025), paired by game against no chemistry (positive = better):

| Chemistry term | Gain | SE |
|---|---|---|
| Factorization machine, 4 style vectors (the model's term) | +0.44 | 0.6 |
| Rank 1 (one "amplifier" parameter per player) | +0.17 | 0.5 |
| Independent pair effects (5+ h), ridge $10^5$ | +0.72 | 1.8 |
| Independent pair effects, ridge $3\cdot10^4$ | −9.4 | 3.5 |
| Independent pair effects, ridge $10^4$ | −33.4 | 5.4 |

No form improves the in-season forecast; free pair effects overfit unless shrunk almost to zero. The earlier rolling-origin harness (whole held-out seasons, player-level xG) found a small significant gain from the factorization machine; on this test the gain is within noise. Chemistry is real (spectral test, materialization for established pairs, split-half correlation) but too small to matter for forecasts. The model keeps the factorization machine (validated pipeline, no cost); its leaderboard is face-valid (top: Crosby with Guentzel, Kunitz and Rakell; Kreider–Zibanejad; McDavid–Nugent-Hopkins; Matthews–Marner; bottom: Panarin–Zibanejad, Kassian–McDavid, Malkin–Kessel), with a few stars recurring (Crosby, McDavid, Kreider).

**Public traits** (`traits`): forward profiles from the three previous seasons (handedness, centre, 5v5 shot distance and shares of slap shots, tips, backhands, rebounds and rush shots, primary-assist share, shots per 60), interaction $s_{ij}=x_i^\top Wx_j$ fitted on those seasons with the ratings as offset, materialization tested on season $S$ as above. Pooled over 9 origins: new pairs $\beta=0.24\pm0.31$, some history $-0.19\pm0.31$, established $0.23\pm0.29$ ($\beta=1$ rejected in every class; 95% upper bound for new pairs 0.84). In-sample, `shots60*shots60` ($z\approx4$, overstated by overlapping training windows) is the only notable interaction; the shooter–playmaker term is not significant.

**Pairs coaches form** (forward pairs of the same team with 20+ GP each; formed = 5+ h together in $S$; types from the profiles): shooter–shooter formed 1.50 times as often as the average possible pair, playmaker–shooter 1.17, playmaker–playmaker 0.56. The range exists, so the null is not an equilibrium artefact; but these simple types track role and talent (high shot volume = top six; high assist share with few shots = depth), so the shooter–playmaker cliché is neither refuted nor supported.

**Robustness on goals** (same tests, target = actual 5v5 goals, ratings still from xG). Materialization: established $\beta=2.92\pm0.70$ ($z=4.2$ vs 0), new $0.29\pm1.91$, some history $0.63\pm2.07$; established larger than on xG ($1.48$) at $z\approx1.9$, suggesting that part of the chemistry is finishing that xG does not see. Split-half on goals: new $+0.080$ ($z=5.9$), some $+0.049$ ($z=3.3$), established $+0.127$ ($z=6.5$). Every sign matches xG; the chemistry results are not an xG artefact.

**Pair classes and the 2×2 excess (Dec. 15).** All pair-hours recomputed for every skater pair (the cached ones held forward pairs only). *Materialization* of the model's (offensive) synergy, xG: F–F new $-0.93\pm0.73$, some $0.44\pm0.75$, established $1.39\pm0.28$; D–D new $-0.53\pm1.48$, some $0.91\pm1.31$, established $-0.94\pm0.84$; F–D new $0.40\pm0.55$, some $-0.76\pm0.52$, established $0.62\pm0.21$. *Split-half* with the 2×2 interaction $\log\frac{O_{ab}}{E_{ab}}-\log\frac{O_{a\setminus b}}{E_{a\setminus b}}-\log\frac{O_{b\setminus a}}{E_{b\setminus a}}+\log\frac{O_{\neg a\neg b}}{E_{\neg a\neg b}}$ within each team-season (the old three-term excess carried $-\tau$, the team-season deviation, into every pair: correlations of 0.09–0.14 in every class, defence included). Covariance between halves (exposure-free estimate of true variance): the 15 classes other than offensive F–F share a common floor, 0.0020 ± 0.0002 (SD 0.045; $\chi^2=10.6$ on 14 df), attributed to other teammates on ice. Offensive F–F above the floor: established $+0.0109\pm0.0017$ (SD 0.10), some $+0.0067\pm0.0013$ (SD 0.08), new $+0.0023\pm0.0012$ (SD 0.05, $z=1.9$); established minus new $z=4.1$. D–D, F–D, and every defensive class: at the floor, no history gradient. Model F–D leaderboard (50+ h): Crosby–Letang first (0.046), MacKinnon–Makar 32nd of 78, McDavid–Bouchard 42nd. Caveat: established F–F pairs mostly sit on stable lines, so part of their pair chemistry may be a line (three-player) effect.

**Pair or line? Floor with in-season ratings (Dec. 16).** Games split in 4 folds (`game % 4`); excess compared between folds 0/1 and 2/3; each fold's expected rates use player deviations from the preseason forecast fitted on another fold (0←2, 1←3, 2←0, 3←1; ridge $3\cdot10^4$), so in-season form is removed and rating errors stay independent. Floor (15 classes other than offensive F–F): 0.00150 ± 0.00026 with preseason ratings, 0.00125 ± 0.00026 cross-fitted: other players' in-season deviations explain little of it; the leading candidate is within-season variation of team form that coincides with the periods a pair plays together. Offensive F–F above the cross-fitted floor: established $+0.0083\pm0.0018$ ($z=4.5$), some $+0.0041\pm0.0015$, new $+0.0038\pm0.0014$; offensive D–D established and defensive F–F established about $2\sigma$ (18 classes tested). *With vs without the pair's usual third forward* (most time with both): established 0.0102 vs 0.0095 (gap $+0.0007\pm0.0034$; without, above floor $z=3.3$), some 0.0072 vs 0.0047, new 0.0067 vs 0.0023 (gaps not significant; pooled, without ≈ 64% of with). Established forward pairs' chemistry is a pair property, not a line effect counted three times.

**Summary (revised Dec. 15).** Pair chemistry is real but specific: it shows up only on offence and only between forwards, mostly in pairs that coaches keep together, which had it from their first season (no build-up), and it belongs to the pair: established pairs keep it without their usual linemate. It could not be anticipated from players' styles with other partners or from their public traits, and it is too small to improve forecasts.

**Gating rule** (`config.SYNERGY_GATE`: deployment synergy only for pairs already observed together). Preseason screening, paired against no gate: $\Delta$MSE $+0.30\pm0.12$ (gate slightly worse; predictions move by 0.10 point per team). Trades (750 team-events): identical to the third decimal. Not adopted.

## Season-only ratings and award races (Dec. 11, 2026)

`workflow.season_model(S, ..., l0)`: every component fitted on season $S$ alone. The dynamic model's $\lambda_0=10^4$ under-shrinks a single season (prior sd about 0.4 in log rate); within-season split-half CV (`evaluate.season_l0_cv`, fit on even games, deviance of the odd ones and vice versa):

| Prior | 2025-26 | 2026-27 (30 games) |
|---|---|---|
| Ridge with the season's rookie / usage prior | **22353.9** ($\lambda_0=3\cdot10^4$) | **7655.4** ($\lambda_0=10^5$) |
| Ridge, no prior | 22363.7 | 7663.9 |
| Laplace (L1, `rapm.fit_ll_l1`), no prior | 22386.2 | 7672.7 |

The Gaussian ridge beats the Laplace prior (Gramacy et al.'s choice for goals) with xG: talent effects are dense, not sparse. `value.award_boards`: Hart / Norris / Selke / Vezina, and the Calder with the NHL eligibility rule ranked by value above the average rookie (the season's rookie prior: $-0.21$ goals per 60 min at 5v5 against the average player). On Dec. 11, 2026 the top rookies agree with Luszczyszyn's (Fowler, Cole Hutson; Connelly, Hagens, Vilmanis in both top tens); the differences are defensive (T.J. Hughes, Stenberg) and finishing (Kantserov).

## The Larkin trade (Nov. 22, 2026)

In-season fit up to Nov. 22, coach-mode redeployment, simulation of the rest of the season. Montreal: $+0.138$ GD/game (power play $+0.091$, 5v5 $+0.036$, penalties $-0.021$), $+2.4$ expected points, playoff odds 67% → 77%. Luszczyszyn (Net Rating, Larkin $+10.0$ for Dach $-7.2$): $+0.21$ GD/game, $+3.5$ points, 76% → 86%. Same playoff gain; our gain is smaller and mostly on the power play, because Larkin slots on the second line at 5v5. Montembeault (Detroit's fourth goalie) and Larkin's departure (already out of Detroit's lineup) change nothing.

## Final model (fitted Dec. 2, 2026, seasons 2021-22 to 2026-27, with the usage prior)

Estimates:
- Prior: $\theta_{\text{off}}=(-0.0026,-0.0013)$, $m_{\text{off}}=-0.013$, $g_{\text{off}}=0.183$; $\theta_{\text{dfn}}=(-0.0001,-0.0007)$, $m_{\text{dfn}}=-0.019$, $g_{\text{dfn}}=0.000$.
- PP: $\kappa_o=0.797$, $\kappa_d=0.540$.
- Penalties: $v=0.161$.

Top 10 in 2026-27 after 20–27 games: goals above average, cumulative, centred by position, all components (`value.pace_board`, column `ctx5+all_nr`).

| Player | Team | Pos | 5v5 (ctx) | PP | Finishing | Penalties | Total |
|---|---|---|---|---|---|---|---|
| Connor McDavid | EDM | F | 4.54 | 2.43 | 0.59 | 1.25 | 8.35 |
| Leon Draisaitl | EDM | F | 2.74 | 1.52 | 4.42 | 0.04 | 8.08 |
| Matthew Schaefer | NYI | D | 4.27 | 0.85 | 1.43 | 0.83 | 7.30 |
| Nikita Kucherov | TBL | F | 3.08 | 2.22 | 1.78 | 0.32 | 6.82 |
| Adam Fox | NYR | D | 4.33 | 1.90 | 0.16 | 0.20 | 6.67 |
| Quinn Hughes | MIN | D | 3.76 | 1.69 | 0.30 | 0.82 | 6.49 |
| Kirill Kaprizov | MIN | F | 2.94 | 1.42 | 2.34 | 0.40 | 6.45 |
| Lane Hutson | MTL | D | 4.49 | 1.03 | 0.02 | 0.51 | 5.98 |
| Auston Matthews | TOR | F | 4.06 | 1.59 | 0.16 | 0.38 | 5.59 |
| Jason Robertson | DAL | F | 3.05 | 1.52 | 1.37 | 0.21 | 5.58 |

The McDavid–Draisaitl gap (0.27 goal) is well within the uncertainty: for the 5v5 component alone, the SE of their difference is about 4 xG. McDavid leads on creation, PP and penalties; Draisaitl on finishing. Schaefer's total includes 1.43 goals of finishing and 0.83 of penalties drawn, both noisy over 24 games.

## Current season

Projections of 2026-27 made on 2026-11-27, with this model and Luszczyszyn's playoff odds for the same day, are frozen locally (`benchmarks/` in the data folder). They will be scored at the end of the season.

A write-up for a general audience is in `docs/synergy_blog.pdf`.
