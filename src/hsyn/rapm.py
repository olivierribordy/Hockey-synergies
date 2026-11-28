"""RAPM: weighted ridge, smoothed player-season effects, log link (notebook sections 10-11, 13, 15.2, 16).

Player-season effects beta_{i,s} get the penalty lam0 ||beta||^2 + lam1 ||D beta||^2 (Gaussian random walk
across seasons). Forecast to a later season with rho_g = (lam1/g) / (lam0 + lam1/g), g = season gap.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .rows import context, design_ps, diff_matrix, load_ev, load_ev2, penalty, player_block

# Hyperparameters of the pooled 5v5 model (section 11, chosen by CV)
L0, L1 = 1e4, 3e5


def solve_pcg(A, b, x0=None):
    """Solve the SPD system A x = b by conjugate gradient with a Jacobi preconditioner."""
    M = sp.diags(1 / A.diagonal())
    x, info = spla.cg(A, b, x0=x0, M=M, maxiter=5000)
    if info != 0:
        print("CG did not converge:", info)
    return x


def ridge_fit(X, y, w, lam, n_pen):
    """Weighted ridge (dense solve): (X'WX + lam I_pen) beta = X'Wy, only the first n_pen columns penalized."""
    A = (X.T @ sp.diags(w) @ X).toarray()
    b = X.T @ (w * y)
    A[np.arange(n_pen), np.arange(n_pen)] += lam
    return np.linalg.solve(A, b)


def cv_lambda(r, X, n_pen, lams, K=5):
    """K-fold CV over games for the single-season ridge penalty -> held-out weighted MSE per lambda."""
    games = r.game.unique()
    fold = r.game.map(pd.Series(np.random.default_rng(1).permutation(len(games)) % K, index=games)).values
    w, y, err = r.dur.values.astype(float), r.rate.values, dict.fromkeys(lams, 0.0)
    for k in range(K):
        tr, te = fold != k, fold == k
        Xt = X[tr]
        A0 = (Xt.T @ sp.diags(w[tr]) @ Xt).toarray()
        b = Xt.T @ (w[tr] * y[tr])
        for l in lams:
            A = A0.copy()
            A[np.arange(n_pen), np.arange(n_pen)] += l
            err[l] += np.sum(w[te] * (y[te] - X[te] @ np.linalg.solve(A, b)) ** 2)
    return pd.Series(err) / w.sum()


def cv_ps(r, X, keys, nC, lam0s, lam1s, K=5):
    """Held-out weighted MSE of the player-season ridge over a (lam0, lam1) grid, folds grouped by game."""
    Q, D = len(keys), diff_matrix(keys)
    w, y = r.dur.values.astype(float), r.rate.values
    games = r.game.unique()
    fold = r.game.map(pd.Series(np.random.default_rng(1).permutation(len(games)) % K, index=games)).values
    err = pd.DataFrame(0.0, index=lam0s, columns=lam1s)
    for k in range(K):
        tr, te = fold != k, fold == k
        Xt = X[tr]
        A = (Xt.T @ sp.diags(w[tr]) @ Xt).tocsr()
        b = Xt.T @ (w[tr] * y[tr])
        x = None
        for l0 in lam0s:
            for l1 in lam1s:
                x = solve_pcg(A + penalty(Q, nC, D, l0, l1), b, x0=x)          # warm start
                err.loc[l0, l1] += np.sum(w[te] * (y[te] - X[te] @ x) ** 2)
        print(f"fold {k} done")
    return err / w.sum()


def fit_ps(years, target="xg", l0=L0, l1=L1, carry=False):
    """Additive player-season ridge on `years` (carry=True: carryover context of load_ev2).

    Returns DataFrame(key, off, dfn). With one season and l1 = 0 this is the single-season ridge.
    """
    r = (load_ev2 if carry else load_ev)(years, target)
    X, keys, cc = design_ps(r)
    Q, nC = len(keys), len(cc)
    w, y = r.dur.values.astype(float), r.rate.values
    A = (X.T @ sp.diags(w) @ X).tocsr() + penalty(Q, nC, diff_matrix(keys), l0, l1)
    beta = solve_pcg(A, X.T @ (w * y))
    return pd.DataFrame(dict(key=keys, off=beta[:Q], dfn=beta[Q:2 * Q]))


def fit_ll_gen(X, Y, e, P, icpt, beta0=None, n_iter=25):
    """Penalized quasi-Poisson IRLS (log link, exposure e): (X' diag(mu) X + P) beta = X' mu (eta + (Y-mu)/mu)."""
    if beta0 is None:
        beta = np.zeros(X.shape[1])
        beta[icpt] = np.log(Y.sum() / e.sum())
    else:
        beta = beta0.copy()
    for _ in range(n_iter):
        eta = X @ beta
        mu = e * np.exp(eta)
        new = solve_pcg((X.T @ sp.diags(mu) @ X).tocsr() + P, X.T @ (mu * (eta + (Y - mu) / mu)), x0=beta)
        done = np.max(np.abs(new - beta)) < 1e-6
        beta = new
        if done:
            break
    return beta


def fit_ll(years, n_iter=15, l0=L0, l1=L1, upto=None):
    """Log-link RAPM (penalized quasi-Poisson IRLS, penalty (mu0/3600) * P_add, carryover context).

    Effects are on the log scale: rate = mu0 exp(sum o_i - sum d_j + context). Returns DataFrame(key, off, dfn).
    upto: game-ID cutoff (games after it are ignored).
    """
    r = load_ev2(years, "xg", upto=upto)
    X, keys, cc = design_ps(r)
    Q, nC = len(keys), len(cc)
    e, Y, ic = r.dur.values / 3600, r.y.values, 2 * Q
    beta = np.zeros(X.shape[1])
    beta[ic] = np.log(Y.sum() / e.sum())
    Pl = (np.exp(beta[ic]) / 3600) * penalty(Q, nC, diff_matrix(keys), l0, l1)
    for _ in range(n_iter):
        eta = X @ beta
        mu = e * np.exp(eta)
        new = solve_pcg((X.T @ sp.diags(mu) @ X).tocsr() + Pl, X.T @ (mu * (eta + (Y - mu) / mu)), x0=beta)
        done = np.max(np.abs(new - beta)) < 1e-6
        beta = new
        if done:
            break
    return pd.DataFrame(dict(key=keys, off=beta[:Q], dfn=beta[Q:2 * Q]))


def forecast_effects(eff, season, l0=None, l1=None):
    """Forecast (off, dfn) for `season` from each player's last earlier season: rho_g * last value
    (rho = 1 if l1 is None). Returns a frame indexed by player ID."""
    eff = eff.assign(player=eff.key // 10, season=2021 + eff.key % 10)
    last = eff[eff.season < season].sort_values("season").groupby("player").last()
    g = season - last.season
    rho = 1.0 if l1 is None else (l1 / g) / (l0 + l1 / g)
    return pd.DataFrame(dict(off=last.off * rho, dfn=last.dfn * rho))


def forecast_vals(keys, vals, season, l0, l1):
    """Forecast a single player-season effect (keys = player*10 + season-2021) to `season`: rho_g * last value."""
    d = pd.DataFrame(dict(player=keys // 10, season=2021 + keys % 10, v=vals))
    last = d[d.season < season].sort_values("season").groupby("player").last()
    g = season - last.season
    return last.v * (l1 / g) / (l0 + l1 / g)


def player_part(r, fx):
    """Per row: sum_{off} o_i - sum_{dfn} d_j from effects `fx` (index = player ID; missing players -> 0)."""
    players = np.unique(np.concatenate([np.concatenate(r.off.values), np.concatenate(r.dfn.values)]))
    pid = {p: k for k, p in enumerate(players)}
    P = len(players)
    Xp = player_block(r.off, pid, P, 0, 1.0) + player_block(r.dfn, pid, P, P, -1.0)
    v = np.r_[fx.off.reindex(players).fillna(0).values, fx.dfn.reindex(players).fillna(0).values]
    return Xp @ v


def residuals(r, offset):
    """Residuals after refitting the context (weighted LS) with the player part as offset."""
    C, w = context(r).values, r.dur.values.astype(float)
    y = r.rate.values - offset
    th = np.linalg.solve(C.T @ (C * w[:, None]), C.T @ (w * y))
    return y - C @ th


def residuals_log(r, offset):
    """Rate-scale residuals after a Poisson (log-link) refit of the context with the player part as offset.
    rate - residual = fitted rate exp(eta)."""
    C, e = context(r).values, r.dur.values / 3600
    Y = r.rate.values * e
    th = np.zeros(C.shape[1])
    th[0] = np.log(Y.sum() / (e * np.exp(offset)).sum())
    for _ in range(25):
        mu = e * np.exp(offset + C @ th)
        step = np.linalg.solve(C.T @ (C * mu[:, None]), C.T @ (Y - mu))
        th += step
        if np.max(np.abs(step)) < 1e-9:
            break
    return r.rate.values - np.exp(offset + C @ th)


def eff_table(eff):
    """Add player / season columns to a key-indexed effect frame (key, off, dfn)."""
    return eff.assign(player=eff.key // 10, season=2021 + eff.key % 10)
