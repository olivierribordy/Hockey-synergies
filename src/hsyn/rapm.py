"""RAPM: weighted ridge, smoothed player-season effects, log link (notebook sections 10-11, 13, 15.2, 16).

Player-season effects beta_{i,s} get the penalty lam0 ||beta||^2 + lam1 ||D beta||^2 (Gaussian random walk
across seasons). Forecast to a later season with rho_g = (lam1/g) / (lam0 + lam1/g), g = season gap.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from . import config
from .rows import context, design_ps, diff_matrix, load_ev, load_ev2, pair, penalty, player_block, ps_codes

# Hyperparameters of the pooled 5v5 model (section 11, chosen by CV)
L0, L1 = 1e4, 3e5


def l0_5v5(l0=None):
    """Level penalty in use: l0 if given, else config.L0_5V5, else L0 (scalar or (offense, defense) pair)."""
    if l0 is not None:
        return l0
    return L0 if config.L0_5V5 is None else config.L0_5V5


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


AGE_CENTER = 28.0


def prior_design(keys, info, center=AGE_CENTER):
    """Age drift and rookie terms of the prior for player-season keys.

    Returns (A, r): A (rows of diff_matrix x 2) = sqrt(g) [1, age_mid - center] (expected change over g seasons,
    divided by sqrt(g) like D), r (len(keys)) = 1 for a player's NHL debut season.
    info: meta.player_info (birth, debut); players without a birth date get age = center.
    """
    pl, se = config.key_player(keys), config.key_season(keys)
    birth = info.birth.reindex(pl).values
    age = (pd.to_datetime([f"{x + 1}-01-01" for x in se]) - pd.DatetimeIndex(birth)).days.values / 365.25
    age = np.where(np.isnan(age), center, age)
    i = np.where(pl[1:] == pl[:-1])[0]
    g = (se[i + 1] - se[i]).astype(float)
    mid = 0.5 * (age[i] + age[i + 1])
    A = np.sqrt(g)[:, None] * np.c_[np.ones(len(i)), mid - center]
    debut = info.debut.reindex(pl).values
    r = (se == debut).astype(float)
    return A, r


def usage_covariate(r, keys, pos, min_gp=5, lo=-1.5, hi=1.0):
    """Usage of every player-season of `keys` in rows r: u = log(5v5 TOI per game played / median of the
    position-season), median over player-seasons with >= min_gp games, clipped to [lo, hi]. The coach's
    deployment as information on the player (the usage term of the prior level)."""
    c, i = ps_codes(r.off, r.season)
    d = pd.DataFrame(dict(key=c, dur=r.dur.values[i], game=r.game.values[i]))
    t = d.groupby("key").agg(toi=("dur", "sum"), gp=("game", "nunique"))
    t["tpg"] = t.toi / t.gp
    t["grp"] = [f"{pos.get(int(config.key_player(k)), 'F')}{config.key_season(k)}" for k in t.index]
    med = t[t.gp >= min_gp].groupby("grp").tpg.median()
    u = np.log(t.tpg / t.grp.map(med).fillna(t.tpg.median())).clip(lo, hi)
    return u.reindex(keys).fillna(0.0).values


def level_design(rk, u=None):
    """Columns of the prior level beta ~ R m: rookie indicator, and usage if given."""
    return rk[:, None] if u is None else np.c_[rk, u]


def _prior_attrs(x, k, p):
    """theta / m / g of both blocks from the prior coefficients x = [(theta, m[, g])_off, (theta, m[, g])_dfn]."""
    out = {}
    for b, c in enumerate(("off", "dfn")):
        y = x[b * (k + p):(b + 1) * (k + p)]
        out[f"theta_{c}"], out[f"m_{c}"] = y[:k], y[k]
        if p > 1:
            out[f"g_{c}"] = y[k + 1]
    return out


def scaled_transitions(keys, D, A=None, l1=L1, l1_cur=None):
    """Own smoothing for the transitions INTO the last season of `keys` (the current season in-season):
    rows of D (and A) whose later season is the last one are scaled by sqrt(l1_cur / l1), so that the penalty
    is l1_cur ||beta_S - beta_{S-1} - a||^2 there and l1 elsewhere. Returns (D, A) unchanged if l1_cur is None."""
    if l1_cur is None:
        return D, A
    pl, se = config.key_player(keys), config.key_season(keys)
    i = np.where(pl[1:] == pl[:-1])[0]
    w = np.where(se[i + 1] == se.max(), np.sqrt(l1_cur / l1), 1.0)
    return sp.diags(w) @ D, (None if A is None else w[:, None] * A)


def penalty_prior(Q, nC, D, A, r, lam0, lam1):
    """Penalty for [beta_off, beta_dfn, context, (theta, m)_off, (theta, m)_dfn]:
    per block lam0 ||beta - R m||^2 + lam1 ||D beta - A theta||^2, context unpenalized.
    r: rookie indicator (R = r), or a matrix of level covariates (level_design: rookie, usage).
    lam0 / lam1: scalars, or (offense, defense) pairs."""
    R = r[:, None] if r.ndim == 1 else r
    p, k = R.shape[1], A.shape[1]
    blocks = []
    for l0, l1 in zip(pair(lam0), pair(lam1)):
        Bbb = (l0 * sp.identity(Q) + l1 * (D.T @ D)).tocsr()
        Bbx = sp.hstack([-l1 * sp.csr_matrix(D.T @ A), -l0 * sp.csr_matrix(R)]).tocsr()
        eps = 1e-4 * l0                                  # keeps theta / m identified (one season: no changes to fit)
        Bxx = (sp.block_diag([l1 * sp.csr_matrix(A.T @ A), sp.csr_matrix(l0 * (R.T @ R))])
               + eps * sp.identity(k + p)).tocsr()
        blocks.append((Bbb, Bbx, Bxx))
    (Bo, Xo, Co), (Bd, Xd, Cd) = blocks
    Zc = sp.csr_matrix((nC, nC))
    return sp.bmat([[Bo, None, None, Xo, None],
                    [None, Bd, None, None, Xd],
                    [None, None, Zc, None, None],
                    [Xo.T, None, None, Co, None],
                    [None, Xd.T, None, None, Cd]]).tocsr()


def pair_design(r, pairs):
    """Rows x pairs indicator: 1 when both players of a pair are among the row's attacking skaters."""
    pid = {p: k for k, p in enumerate(pairs)}
    I, J = [], []
    for k, sk in enumerate(r.off.values):
        u = sorted(int(i) for i in sk)
        for a in range(len(u)):
            for b in range(a + 1, len(u)):
                j = pid.get((u[a], u[b]))
                if j is not None:
                    I.append(k)
                    J.append(j)
    return sp.csr_matrix((np.ones(len(I)), (I, J)), shape=(len(r), len(pairs)))


def pair_hours_rows(r):
    """Hours together (attacking side) of every skater pair in rows r: Series indexed by sorted ID pairs."""
    from collections import defaultdict
    co = defaultdict(float)
    for sk, d in zip(r.off.values, r.dur.values):
        u = sorted(int(i) for i in sk)
        for a in range(len(u)):
            for b in range(a + 1, len(u)):
                co[(u[a], u[b])] += d
    return pd.Series(co, dtype=float) / 3600


def fit_ll(years, n_iter=15, l0=None, l1=L1, upto=None, info=None, l1_cur=None, usage=None, pair_min_h=None,
           l_pair=None):
    """Log-link RAPM (penalized quasi-Poisson IRLS, penalty (mu0/3600) * P_add, carryover context).

    Effects are on the log scale: rate = mu0 exp(sum o_i - sum d_j + context). Returns DataFrame(key, off, dfn).
    upto: game-ID cutoff (games after it are ignored).
    info: meta.player_info -> prior with age drift and rookie mean (prior_design); the result then has attrs
    "prior" = dict(theta_off, m_off, theta_dfn, m_dfn).
    l1_cur: smoothing of the transition into the last season (scaled_transitions); None = l1.
    usage: the prior level also depends on usage (usage_covariate): beta ~ m r + g u; attrs "prior" gets g_off, g_dfn.
    None = config.USAGE_PRIOR. Only with info.
    pair_min_h, l_pair: unstructured chemistry, one constant effect gamma_ab per attacking pair with at least
    pair_min_h hours together in the fitted rows, ridge penalty l_pair (same units as l0); attrs "pairs" holds
    gamma as a Series indexed by sorted ID pairs.
    """
    if usage is None:
        from .config import USAGE_PRIOR as usage
    l0 = l0_5v5(l0)
    r = load_ev2(years, "xg", upto=upto)
    X, keys, cc = design_ps(r)
    Q, nC = len(keys), len(cc)
    e, Y, ic = r.dur.values / 3600, r.y.values, 2 * Q
    if info is not None:
        A, rk = prior_design(keys, info)
        if usage:
            from .meta import positions
            rk = level_design(rk, usage_covariate(r, keys, positions(years)))
        p = 1 if rk.ndim == 1 else rk.shape[1]
        X = sp.hstack([X, sp.csr_matrix((X.shape[0], 2 * (A.shape[1] + p)))]).tocsr()
    else:
        A = None
    D, A = scaled_transitions(keys, diff_matrix(keys), A, l1, l1_cur)
    pairs = []
    if pair_min_h is not None:
        ph = pair_hours_rows(r)
        pairs = list(ph.index[ph >= pair_min_h])
        X = sp.hstack([X, pair_design(r, pairs)]).tocsr()
    beta = np.zeros(X.shape[1])
    beta[ic] = np.log(Y.sum() / e.sum())
    mu0 = np.exp(beta[ic]) / 3600
    Pl = mu0 * (penalty(Q, nC, D, l0, l1) if info is None else penalty_prior(Q, nC, D, A, rk, l0, l1))
    if pairs:
        Pl = sp.block_diag([Pl, mu0 * l_pair * sp.identity(len(pairs))]).tocsr()
    for _ in range(n_iter):
        eta = X @ beta
        mu = e * np.exp(eta)
        new = solve_pcg((X.T @ sp.diags(mu) @ X).tocsr() + Pl, X.T @ (mu * (eta + (Y - mu) / mu)), x0=beta)
        done = np.max(np.abs(new - beta)) < 1e-6
        beta = new
        if done:
            break
    out = pd.DataFrame(dict(key=keys, off=beta[:Q], dfn=beta[Q:2 * Q]))
    nb = len(beta) - len(pairs)
    if info is not None:
        out.attrs["prior"] = _prior_attrs(beta[2 * Q + nC:nb], A.shape[1], p)
    if pairs:
        out.attrs["pairs"] = pd.Series(beta[nb:], index=pd.MultiIndex.from_tuples(pairs))
    return out


def fit_ll_l1(years, lam, n_lla=8, eps=1e-3, l0_start=None, n_iter=15, upto=None):
    """Log-link RAPM with a Laplace (L1) prior on player effects instead of the Gaussian ridge, for a season-only
    fit (no random walk, no prior design): penalty lam * mu0 * sum |beta| on offense and defense effects, fitted by
    local linear approximation (Gramacy et al. use a Laplace / gamma-lasso prior): each round is the ridge IRLS with
    per-coefficient penalty lam / (|beta_old| + eps). Large, well-measured effects are shrunk less than with a
    ridge, small noisy ones more (toward exactly 0 as eps -> 0). Starts from the ridge fit with l0_start."""
    r = load_ev2(years, "xg", upto=upto)
    X, keys, cc = design_ps(r)
    Q, nC = len(keys), len(cc)
    e, Y, ic = r.dur.values / 3600, r.y.values, 2 * Q
    beta = np.zeros(X.shape[1])
    beta[ic] = np.log(Y.sum() / e.sum())
    mu0 = np.exp(beta[ic]) / 3600
    l0s = l0_5v5(l0_start)
    w = np.r_[np.full(Q, pair(l0s)[0]), np.full(Q, pair(l0s)[1])]
    for rnd in range(n_lla + 1):
        Pl = mu0 * sp.block_diag([sp.diags(w), sp.csr_matrix((nC, nC))]).tocsr()
        for _ in range(n_iter):
            eta = X @ beta
            mu = e * np.exp(eta)
            new = solve_pcg((X.T @ sp.diags(mu) @ X).tocsr() + Pl, X.T @ (mu * (eta + (Y - mu) / mu)), x0=beta)
            done = np.max(np.abs(new - beta)) < 1e-6
            beta = new
            if done:
                break
        w = lam / (np.abs(beta[:2 * Q]) + eps)
    return pd.DataFrame(dict(key=keys, off=beta[:Q], dfn=beta[Q:2 * Q]))


def forecast_effects_prior(eff, season, info, prior, l0=None, l1=L1, center=AGE_CENTER):
    """Forecast with drift: rho_g (beta_last + g a(age_mid)), a = theta_0 + theta_1 (age - center);
    players debuting in `season` (no earlier effect) get the rookie mean m. Indexed by player."""
    l0 = l0_5v5(l0)
    eff = eff.assign(player=config.key_player(eff.key), season=config.key_season(eff.key))
    last = eff[eff.season < season].sort_values("season").groupby("player").last()
    g = (season - last.season).astype(float)
    rhos = {c: (l1_ / g) / (l0_ + l1_ / g) for c, l0_, l1_ in zip(("off", "dfn"), pair(l0), pair(l1))}
    b = info.birth.reindex(last.index)
    age_mid = ((pd.Timestamp(f"{season + 1}-01-01") - b).dt.days / 365.25 - g / 2).fillna(center).values
    out = {}
    for c in ("off", "dfn"):
        th = prior[f"theta_{c}"]
        out[c] = rhos[c] * (last[c] + g * (th[0] + th[1] * (age_mid - center)))
    fx = pd.DataFrame(out)
    rook = info.index[(info.debut == season).values].difference(fx.index)
    return pd.concat([fx, pd.DataFrame(dict(off=prior["m_off"], dfn=prior["m_dfn"]), index=rook)])


def forecast_effects(eff, season, l0=None, l1=None):
    """Forecast (off, dfn) for `season` from each player's last earlier season: rho_g * last value
    (rho = 1 if l1 is None). Returns a frame indexed by player ID."""
    eff = eff.assign(player=config.key_player(eff.key), season=config.key_season(eff.key))
    last = eff[eff.season < season].sort_values("season").groupby("player").last()
    g = season - last.season
    if l1 is None:
        return pd.DataFrame(dict(off=last.off, dfn=last.dfn))
    (l0o, l0d), (l1o, l1d) = pair(l0), pair(l1)
    return pd.DataFrame(dict(off=last.off * (l1o / g) / (l0o + l1o / g), dfn=last.dfn * (l1d / g) / (l0d + l1d / g)))


def forecast_vals(keys, vals, season, l0, l1):
    """Forecast a single player-season effect (keys = config.ps_key) to `season`: rho_g * last value."""
    d = pd.DataFrame(dict(player=config.key_player(keys), season=config.key_season(keys), v=vals))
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
    return eff.assign(player=config.key_player(eff.key), season=config.key_season(eff.key))
