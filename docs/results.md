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
