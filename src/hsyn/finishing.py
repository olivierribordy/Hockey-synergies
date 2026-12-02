"""Finishing net of goaltending (notebook section 20).

For shot k by shooter i (season s) against goalie g:  logit P(goal) = logit p_k + phi_{i,s} - gamma_{g,s},
with p_k the raw xG, and the random-walk penalty lam0 I + lam1 D'D on shooters and on goalies.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import expit, logit

from . import config
from .rapm import forecast_vals, solve_pcg
from .rows import diff_matrix, read_stints

L_FIN = (10, 100)            # shooters (lam0, lam1), chosen by CV
L_FIN_G = (100, 30)          # goalies, DESCRIPTIVE (current-season value), in-season CV (cv_goalies)
L_FIN_G_FX = (300, 10000)    # goalies, PREDICTIVE (forecasts / projections), rolling CV (cv_goalies_forecast)


def shots_with_goalies(years):
    """All unblocked shots of shots_x.parquet with the opposing goalie attached (-1 if none / unknown),
    integer shooter IDs; shots without shooter are dropped."""
    shots = pd.read_parquet(config.path("shots_x.parquet"))
    gl = pd.concat([read_stints(y)[["game", "stint", "HG", "AG"]] for y in years])
    s = shots.merge(gl, on=["game", "stint"], how="left")
    opp = np.where(s.side == "H", s.AG, s.HG)
    s["goalie"] = [int(g[0]) if isinstance(g, (list, np.ndarray)) and len(g) == 1 else -1 for g in opp]
    s = s[s.shooter.notna()].reset_index(drop=True)
    s["shooter"] = s.shooter.astype(np.int64)
    return s


def offset(s):
    """Log-odds of the raw xG (the GLM offset)."""
    return logit(np.clip(s.p.values, 1e-6, 1 - 1e-6))


def design_fin(s):
    """Sparse design [shooter-season (+1) | goalie-season (-1)] and the two key arrays."""
    n = len(s)
    ksh = config.ps_key(s.shooter.values, s.season.values)
    ok = s.goalie.values > 0
    kgo = config.ps_key(s.goalie.values.astype(np.int64), s.season.values)
    ks, kg = np.unique(ksh), np.unique(kgo[ok])
    Qs, Qg = len(ks), len(kg)
    Xs = sp.csr_matrix((np.ones(n), (np.arange(n), np.searchsorted(ks, ksh))), shape=(n, Qs + Qg))
    r = np.where(ok)[0]
    Xg = sp.csr_matrix((-np.ones(len(r)), (r, Qs + np.searchsorted(kg, kgo[ok]))), shape=(n, Qs + Qg))
    return (Xs + Xg).tocsr(), ks, kg


def pen_fin(ks, kg, l0, l1, l0g=None, l1g=None):
    """Block-diagonal penalty lam0 I + lam1 D'D for shooters and (l0g, l1g; default: same) for goalies."""
    blk = lambda k, a, b: a * sp.identity(len(k)) + b * (diff_matrix(k).T @ diff_matrix(k))
    return sp.block_diag([blk(ks, l0, l1), blk(kg, l0 if l0g is None else l0g, l1 if l1g is None else l1g)]).tocsr()


def fit_fin(X, y, off, P, beta0=None, n_iter=25):
    """Penalized logistic IRLS with offset: (X'WX + P) beta = X'(W X beta + y - p)."""
    beta = np.zeros(X.shape[1]) if beta0 is None else beta0.copy()
    for _ in range(n_iter):
        pr = expit(off + X @ beta)
        W = pr * (1 - pr)
        new = solve_pcg((X.T @ sp.diags(W) @ X).tocsr() + P, X.T @ (W * (X @ beta) + y - pr), x0=beta)
        done = np.max(np.abs(new - beta)) < 1e-6
        beta = new
        if done:
            break
    return beta


def cv_fin(s, l0s, l1s, K=5):
    """Held-out log-loss per shot over a (lam0, lam1) grid, folds grouped by game."""
    X, ks, kg = design_fin(s)
    y, off = s.goal.values.astype(float), offset(s)
    games = s.game.unique()
    fold = s.game.map(pd.Series(np.random.default_rng(1).permutation(len(games)) % K, index=games)).values
    err = pd.DataFrame(0.0, index=l0s, columns=l1s)
    for k in range(K):
        tr, te = fold != k, fold == k
        b = None
        for l0 in l0s:
            for l1 in l1s:
                b = fit_fin(X[tr], y[tr], off[tr], pen_fin(ks, kg, l0, l1), beta0=b)
                pr = np.clip(expit(off[te] + X[te] @ b), 1e-9, 1 - 1e-9)
                err.loc[l0, l1] -= np.sum(y[te] * np.log(pr) + (1 - y[te]) * np.log(1 - pr))
        print(f"fold {k} done")
    return err / len(s)


def cv_goalies(s, l0gs, l1gs, l0=L_FIN[0], l1=L_FIN[1], K=5):
    """Held-out log-loss per shot over a goalie (lam0, lam1) grid, shooter penalty fixed at (l0, l1)."""
    X, ks, kg = design_fin(s)
    y, off = s.goal.values.astype(float), offset(s)
    games = s.game.unique()
    fold = s.game.map(pd.Series(np.random.default_rng(1).permutation(len(games)) % K, index=games)).values
    err = pd.DataFrame(0.0, index=l0gs, columns=l1gs)
    for k in range(K):
        tr, te = fold != k, fold == k
        b = None
        for a in l0gs:
            for c in l1gs:
                b = fit_fin(X[tr], y[tr], off[tr], pen_fin(ks, kg, l0, l1, a, c), beta0=b)
                pr = np.clip(expit(off[te] + X[te] @ b), 1e-9, 1 - 1e-9)
                err.loc[a, c] -= np.sum(y[te] * np.log(pr) + (1 - y[te]) * np.log(1 - pr))
        print(f"fold {k} done")
    return err / len(s)


def fit_finishing(s, l0=L_FIN[0], l1=L_FIN[1], l0g=L_FIN_G[0], l1g=L_FIN_G[1]):
    """Fit on all shots of s -> dict(phi = DataFrame(key, phi), gam = DataFrame(key, gam), X, ks, kg, P).
    (l0g, l1g): goalie penalty (None: same as shooters)."""
    X, ks, kg = design_fin(s)
    P = pen_fin(ks, kg, l0, l1, l0g, l1g)
    b = fit_fin(X, s.goal.values.astype(float), offset(s), P)
    Qs = len(ks)
    return dict(phi=pd.DataFrame(dict(key=ks, phi=b[:Qs])), gam=pd.DataFrame(dict(key=kg, gam=b[Qs:])),
                X=X, ks=ks, kg=kg, P=P)


def attach_effects(s, phi, gam):
    """Shots with phi (shooter), gam (goalie, 0 if unknown), dG_sh (shooter's goals above xG) and
    dG_go (goals saved by the goalie) per shot."""
    s = s.copy()
    off = offset(s)
    s["phi"] = (config.ps_key(s.shooter.values, s.season.values))
    s["phi"] = s.phi.map(phi.set_index("key").phi)
    s["gam"] = (config.ps_key(s.goalie.values.astype(np.int64), s.season.values))
    s["gam"] = s.gam.map(gam.set_index("key").gam).fillna(0)
    s["dG_sh"] = expit(off + s.phi) - s.p
    s["dG_go"] = s.p - expit(off - s.gam)
    return s


def season_tables(s, names=None):
    """Per shooter-season (fin) and goalie-season (gk) totals from attach_effects output."""
    fin = s.groupby(["shooter", "season"]).agg(shots=("p", "size"), xg=("p", "sum"), G=("goal", "sum"),
                                               dG=("dG_sh", "sum"), phi=("phi", "first")).reset_index()
    gk = s[s.goalie > 0].groupby(["goalie", "season"]).agg(shots=("p", "size"), xga=("p", "sum"), GA=("goal", "sum"),
                                                           saved=("dG_go", "sum"), gam=("gam", "first")).reset_index()
    if names is not None:
        fin["name"], gk["name"] = fin.shooter.map(names), gk.goalie.map(names)
    fin["raw"] = fin.G - fin.xg
    return fin, gk


def split_half_reliability(s, fit, fin, min_shots=100):
    """Even/odd-game split-half correlation of phi (shooters with >= min_shots), and Spearman-Brown reliability."""
    y, off, X, P, ks = s.goal.values.astype(float), offset(s), fit["X"], fit["P"], fit["ks"]
    half = {}
    for h in (0, 1):
        m = (s.game.values % 2) == h
        half[h] = fit_fin(X[m], y[m], off[m], P)[:len(ks)]
    big = fin[fin.shots >= min_shots]
    reg = np.isin(ks, config.ps_key(big.shooter, big.season).values)
    r12 = np.corrcoef(half[0][reg], half[1][reg])[0, 1]
    return r12, 2 * r12 / (1 + r12)


def fit_fin_years(s, years, l0=L_FIN[0], l1=L_FIN[1], l0g=L_FIN_G_FX[0], l1g=L_FIN_G_FX[1]):
    """Finishing/goalie model fitted on `years` only -> (shooter keys, phi, goalie keys, gamma)."""
    ss = s[s.season.isin(years).values].reset_index(drop=True)
    X, ks, kg = design_fin(ss)
    b = fit_fin(X, ss.goal.values.astype(float), offset(ss), pen_fin(ks, kg, l0, l1, l0g, l1g))
    return ks, b[:len(ks)], kg, b[len(ks):]


def forecast_fin(s, season, l0=L_FIN[0], l1=L_FIN[1], l0g=L_FIN_G_FX[0], l1g=L_FIN_G_FX[1]):
    """phi and gamma forecast to `season` from fits on all earlier seasons present in s -> (phi, gam) by player."""
    ks, phv, kg, gav = fit_fin_years(s, list(range(config.FIRST_SEASON, season)), l0, l1, l0g, l1g)
    return forecast_vals(ks, phv, season, l0, l1), forecast_vals(kg, gav, season, l0g, l1g)


def cv_goalies_forecast(s, l0gs, l1gs, origins=(2023, 2024, 2025), l0=L_FIN[0], l1=L_FIN[1]):
    """Rolling-origin CV of the goalie penalty for FORECASTING: for each origin S, fit on seasons < S, forecast
    phi and gamma to S (rho_g of each penalty), and score the log-loss per shot of season S.
    Returns the mean log-loss per shot over all origins (grid l0gs x l1gs)."""
    err, n = pd.DataFrame(0.0, index=l0gs, columns=l1gs), 0
    for S in origins:
        te = s[s.season == S]
        off, y = offset(te), te.goal.values.astype(float)
        for a in l0gs:
            for c in l1gs:
                ks, phv, kg, gav = fit_fin_years(s, list(range(config.FIRST_SEASON, S)), l0, l1, a, c)
                ph = forecast_vals(ks, phv, S, l0, l1).reindex(te.shooter.values).fillna(0).values
                ga = forecast_vals(kg, gav, S, a, c).reindex(te.goalie.values).fillna(0).values
                pr = np.clip(expit(off + ph - ga), 1e-9, 1 - 1e-9)
                err.loc[a, c] -= np.sum(y * np.log(pr) + (1 - y) * np.log(1 - pr))
        n += len(te)
        print(f"origin {S} done")
    return err / n
