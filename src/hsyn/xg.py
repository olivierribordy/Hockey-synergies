"""Expected-goals model (notebook sections 7-9 and 19.2).

Logistic GLM with centred natural splines on distance / angle, shot type, strength, score state,
previous play, rebound and rush terms, and season effects on the intercept, tips, rebounds and rush.
The flurry adjustment discounts later shots of a rebound sequence: xg_k = p_k * prod_{j<k}(1 - p_j).
"""
import time

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import log_loss, roc_auc_score

from . import config

# strengths kept as their own category (others -> 'other')
STR = {"5v5", "5v4", "4v5", "4v4", "3v3", "6v5", "5v6"}
# previous-play types kept as their own category (others -> 'other')
PREV = {"faceoff", "hit", "giveaway", "takeaway", "blocked-shot", "shot-on-goal", "missed-shot",
        "delayed-penalty"}

# Geometry: centred natural cubic splines (no collinearity with the intercept) + interaction
SPL = "cr(d10, df=6, constraints='center') + cr(a45, df=4, constraints='center') + d10:a45"
# Pooled model (no season effects): benchmark of the cross-validation
F_FULL = ("goal ~ " + SPL + " + C(shot) + C(stg) + C(sc) + C(ptype) + ldt"
          " + rebound + rebound:da + rebound:I(da**2) + rush + rush:d10")


def formula(seasons):
    """Final xG formula with tip x season dummies for every season after the first."""
    tips = " + ".join(f"tip_{s}" for s in sorted(seasons)[1:])
    return ("goal ~ " + SPL + " + C(shot) + C(stg) + C(sc) + C(ptype) + ldt + C(season)"
            " + " + tips +
            " + rebound*C(season) + rebound:da + rebound:I(da**2)"
            " + rush*C(season) + rush:d10")


def load_shots(years):
    """Shots of the given seasons with the score state of their stint (NaN for shots in removed stints)."""
    F = []
    for y in years:
        st = pd.read_parquet(config.path(f"stints_{y}.parquet"))[["game", "stint", "score"]]
        fen = pd.read_parquet(config.path(f"shots_{y}.parquet"))
        F.append(fen.merge(st, on=["game", "stint"], how="left"))
    return pd.concat(F, ignore_index=True)


def prep(df):
    """Base features: drops empty-net shots and shots without coordinates; adds goal, dc, da, stg, ptype,
    ldt, sc (shooter's score diff clipped to [-2, 2]), rush / rebound as 0/1."""
    df = df[~df.empty_net & df.dist.notna() & df.angle.notna()].copy()
    df["goal"] = (df.type == "goal").astype(int)
    df["dc"] = np.minimum(df.dist, 100.0)
    df["da"] = np.minimum(df.dangle, 120.0) / 45
    df["stg"] = df.strength.where(df.strength.isin(STR), "other")
    df["ptype"] = df.prev_ptype.where(df.prev_ptype.isin(PREV), "other")
    df["ldt"] = np.log1p(np.clip(df.dt_prev.fillna(60), 0, 60))     # events out of order (old pbp): dt < 0
    sc = np.where(df.side == "H", df.score, -df.score)
    df["sc"] = np.clip(np.nan_to_num(sc), -2, 2).astype(int)
    df["rush"], df["rebound"] = df.rush.astype(int), df.rebound.astype(int)
    return df


def rink_adjust(df, n_q=201):
    """Arena correction of shot distance (quantile matching, Schuckers & Curro): in season S, a shot at team T's
    arena at distance d gets F_road^{-1}(F_arena(d)), where F_arena is the distance CDF of all shots in games at
    T's arena and F_road that of all shots in T's road games (both teams in each case). Adds dist_raw."""
    from .meta import season_scores
    df = df.copy()
    df["dist_raw"] = df.dist
    home = pd.concat([season_scores(int(y)).home for y in sorted(df.season.unique())])
    df["arena"], q = df.game.map(home), np.linspace(0, 1, n_q)
    away = df.game.map(pd.concat([season_scores(int(y)).away for y in sorted(df.season.unique())]))
    ok = df.dist.notna()
    for (S, T), d in df[ok].groupby(["season", "arena"]):
        road = df.dist[ok & (df.season == S) & (away == T)]
        if len(road) < 500 or len(d) < 500:
            continue
        qa, qr = np.quantile(d.dist, q), np.quantile(road, q)
        qa = np.maximum.accumulate(qa + np.arange(n_q) * 1e-9)            # strictly increasing for interp
        df.loc[d.index, "dist"] = np.interp(d.dist, qa, qr)
    return df.drop(columns="arena")


def prep_xg(df, seasons=None, rink=None):
    """Final preparation: excludes shots after a 'stoppage' (penalty shots / awarded goals), shots in removed
    stints and impossible 5v6 non-EN shots; adds season, d10, a45, tip and tip_{s} for every season after the
    first of `seasons` (default: the seasons present in df)."""
    df = df.assign(season=df.game // 1_000_000)
    if config.RINK_ADJUST if rink is None else rink:
        df = rink_adjust(df)
    df = prep(df[df.prev_ptype.ne("stoppage")])
    df = df[df.score.notna() & df.stg.ne("5v6")]
    df["d10"], df["a45"] = df.dc / 10, df.angle / 45
    df["tip"] = df.shot.isin(["tip-in", "deflected"]).astype(int)
    seasons = sorted(df.season.unique()) if seasons is None else sorted(seasons)
    for s in seasons[1:]:
        df[f"tip_{s}"] = df.tip * (df.season == s)
    num = df[["d10", "a45", "da", "ldt"]].astype(float)
    bad = ~np.isfinite(num).all(1)
    if bad.any():                                              # non-finite features would break the GLM solve
        print(f"prep_xg: {int(bad.sum())} shots with non-finite features dropped "
              f"({df.season[bad].value_counts().sort_index().to_dict()})")
        df = df[~bad]
    return df


def cv_xg(allx, formulas, K=5, seed=0):
    """K-fold CV grouped by game for several formulas {name: formula}.

    Returns (out-of-fold predictions {name: Series}, per-fold log-loss {name: list}); prints AUC per model.
    """
    games = allx.game.unique()
    fold = pd.Series(np.random.default_rng(seed).permutation(len(games)) % K, index=games)
    allx = allx.assign(fold=allx.game.map(fold))
    oof, ll = {}, {}
    for name, f in formulas.items():
        y, X = patsy.dmatrices(f, allx, return_type="dataframe")
        fo = allx.loc[X.index, "fold"].values
        oof[name], ll[name] = pd.Series(index=X.index, dtype=float), []
        for k in range(K):
            t0, m = time.time(), fo != k
            res = sm.GLM(y[m], X[m], family=sm.families.Binomial()).fit()
            p = res.predict(X[~m])
            oof[name].loc[X.index[~m]] = p
            ll[name].append(log_loss(y[~m].values.ravel(), p))
            print(f"{name} fold {k}: {time.time() - t0:.0f}s, LL {ll[name][-1]:.5f}")
        print(name, f"AUC {roc_auc_score(allx.loc[oof[name].index].goal, oof[name]):.4f}")
    return oof, ll


def seq_adjust(df):
    """Flurry-adjusted xG: xg_k = p_k * prod_{j<k} (1 - p_j) within rebound sequences
    (consecutive attempts of the same team and period chained by rebound == 1)."""
    df = df.sort_values(["game", "period", "side", "t"])
    grp = [df.game, df.period, df.side]
    key = grp + [(df.rebound == 0).groupby(grp).cumsum()]
    prev = (1 - df.p).groupby(key).cumprod().groupby(key).shift(fill_value=1.0)
    return df.assign(xg=df.p * prev)


def fit_xg(years, write=True, rink=None):
    """Fit the final xG model on all shots of `years`, add p (raw) and xg (flurry-adjusted).

    With write=True, saves shots_x.parquet and stints_x_{y}.parquet (stints + pH, pA, xgH, xgA) for every
    year, overwriting previous versions. Returns (fitted GLM, shots frame).
    """
    allx = prep_xg(load_shots(years), years, rink=rink)
    m = smf.glm(formula(years), allx, family=sm.families.Binomial()).fit()
    print("converged:", m.converged, " iters:", m.fit_history["iteration"])
    allx = seq_adjust(allx.assign(p=m.predict(allx)))
    if write:
        allx.to_parquet(config.path("shots_x.parquet"))
        agg = (allx.groupby(["game", "stint", "side"])[["p", "xg"]].sum().unstack("side", fill_value=0))
        agg.columns = [f"{v}{s}" for v, s in agg.columns]          # pA, pH, xgA, xgH
        agg = agg.reset_index()
        for y in years:
            st = pd.read_parquet(config.path(f"stints_{y}.parquet")).merge(agg, on=["game", "stint"], how="left")
            st[["pH", "pA", "xgH", "xgA"]] = st[["pH", "pA", "xgH", "xgA"]].fillna(0)
            st.to_parquet(config.path(f"stints_x_{y}.parquet"))
            full = (st.HG.map(len) == 1) & (st.AG.map(len) == 1)
            print(y, f"Σp/ΣG (goalies in) = {(st.pH + st.pA)[full].sum() / (st.GH + st.GA)[full].sum():.3f}")
    return m, allx
