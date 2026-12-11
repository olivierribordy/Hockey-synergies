"""Unit chemistry: factorization-machine term and spectral test (notebook sections 14, 15, 17).

Offensive pair term f_r = sum_{i<j in off(r)} u_i' Lam u_j = 1/2 [ s_r' Lam s_r - sum_i u_i' Lam u_i ],
s_r = sum of the attackers' style vectors. Near U = 0 the loss is driven by the pair-excess matrix
M_ij = sum over rows where i, j attack together of the residual; directions activate when an
eigenvalue of M / 3600 exceeds mu_U (activation threshold).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .rapm import (L0, L1, _prior_attrs, level_design, penalty_prior, prior_design, scaled_transitions,
                   solve_pcg, usage_covariate)
from .rows import design_ps, diff_matrix, incidence, load_ev2, pair_MB, penalty, player_block


def synergy(r, U, lam):
    """Offensive synergy term f_r for rows r, from style vectors U (DataFrame: player -> k columns).

    lam : diagonal of Lambda (length k). Players absent from U get u = 0.
    """
    players = np.unique(np.concatenate(r.off.values))
    pid = {p: j for j, p in enumerate(players)}
    P = len(players)
    Bo = player_block(r.off, pid, P, 0, 1.0)[:, :P]
    Ur = U.reindex(players).fillna(0).values
    s, q = Bo @ Ur, Bo @ ((Ur ** 2) * lam).sum(1)
    return 0.5 * ((s ** 2) * lam).sum(1) - 0.5 * q


def gated_synergy(units, U, known):
    """Synergy of units (tuples of attacking skaters) counting only pairs in `known` (set of sorted ID pairs
    already observed together): sum over known pairs {i, j} in the unit of u_i . u_j (Lambda = I). A new pair adds
    nothing beyond the multiplicative model (out-of-sample test: predicted synergy of new pairs does not
    materialize; that of established pairs does)."""
    Ud = {}
    out = np.zeros(len(units))
    for k, u in enumerate(units):
        u = sorted(int(i) for i in u)
        for a in range(len(u)):
            for b in range(a + 1, len(u)):
                if (u[a], u[b]) in known:
                    for x in (u[a], u[b]):
                        if x not in Ud:
                            Ud[x] = U.loc[x].values if x in U.index else None
                    if Ud[u[a]] is not None and Ud[u[b]] is not None:
                        out[k] += float(Ud[u[a]] @ Ud[u[b]])
    return out


def rows_pairs(off_lists):
    """Set of sorted ID pairs that appear together in attacking skater lists."""
    out = set()
    for sk in off_lists:
        u = sorted(int(i) for i in sk)
        out.update((u[a], u[b]) for a in range(len(u)) for b in range(a + 1, len(u)))
    return out


def season_pairs(y):
    """Pairs of skaters observed together at 5v5 (attacking side) in season y."""
    from .rows import load_ev2
    return rows_pairs(load_ev2([y], "xg").off.values)


_KNOWN = {}


def known_pairs(base):
    """Pairs observed together before `base`'s data ends: every season from config.FIRST_SEASON to base.S - 1
    (cached) plus the rows of base itself."""
    from . import cache, config
    S = int(base.S)
    if S not in _KNOWN:
        hist = set()
        for y in range(config.FIRST_SEASON, S):
            hist |= cache.memo(f"season_pairs_{y}", season_pairs, y)
        _KNOWN[S] = hist
    return _KNOWN[S] | rows_pairs(base.r.off.values)


def extremes(M, k=5):
    """k largest and k smallest eigenvalues of a sparse symmetric matrix."""
    top = np.sort(spla.eigsh(M, k=k, which="LA", return_eigenvectors=False))[::-1]
    bot = np.sort(spla.eigsh(M, k=k, which="SA", return_eigenvectors=False))
    return top, bot


def wild_spectra(X, A, beta, w, y, B, n_boot=3, seed=4, k=5):
    """Spectral null of the additive model: wild (Rademacher) bootstrap around X beta, refitted with the same
    ridge system A, then extremes of the pair-excess matrix. Returns a list of (top, bottom) per draw."""
    z = y - X @ beta
    rng, out = np.random.default_rng(seed), []
    for _ in range(n_boot):
        ys = X @ beta + rng.choice([-1.0, 1.0], len(z)) * z
        zs = ys - X @ solve_pcg(A, X.T @ (w * ys), x0=beta)
        out.append(extremes(pair_MB(B, w * zs), k))
    return out


def top_directions(M, players, k=6, names=None, teams=None, n_show=8):
    """Top-k eigenvectors of M: eigenvalue, effective number of players 1/IPR, and the main players."""
    vals, vecs = spla.eigsh(M, k=k, which="LA")
    o = np.argsort(vals)[::-1]
    vals, vecs = vals[o], vecs[:, o]
    names, teams, rows = names or {}, teams if teams is not None else {}, []
    for c in range(k):
        v = vecs[:, c]
        idx = np.argsort(-np.abs(v))[:n_show]
        rows.append(dict(lam=vals[c], n_eff=1 / np.sum(v ** 4),
                         players=[(names.get(players[j], players[j]), teams.get(players[j], "?"), round(v[j], 2))
                                  for j in idx]))
    return pd.DataFrame(rows)


def fit_ll_fm(years, mu_u=None, k=4, n_outer=30, verbose=False, mu_rel=None, l0=None, l1=L1, upto=None, info=None,
              l1_cur=None, usage=None):
    """Log-link RAPM + offensive low-rank synergy (Lambda = I) with spectral initialization.

    Objective: sum(mu - Y*eta) + 1/2 beta' Pl beta + mu_u/2 ||U||^2,  eta = X beta + f(U).
    mu_rel: if given, mu_u = mu_rel x (k-th activation threshold) of this fit.
    Returns dict(eff = log-scale player-season effects (key, off, dfn), U = player -> k style vectors,
                 lam_over = top-k eigenvalues of M / 3600, i.e. the activation thresholds).
    upto: game-ID cutoff (games after it are ignored).
    info: meta.player_info -> age drift and rookie prior (as rapm.fit_ll); eff.attrs["prior"] holds the estimates.
    l1_cur: smoothing of the transition into the last season (rapm.scaled_transitions); None = l1.
    usage: usage term in the prior level (rapm.fit_ll); None = config.USAGE_PRIOR.
    """
    if usage is None:
        from .config import USAGE_PRIOR as usage
    from .rapm import l0_5v5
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
    beta = np.zeros(X.shape[1])
    beta[ic] = np.log(Y.sum() / e.sum())
    Pl = (np.exp(beta[ic]) / 3600) * (penalty(Q, nC, D, l0, l1) if info is None
                                      else penalty_prior(Q, nC, D, A, rk, l0, l1))
    B, players = incidence(r)
    BT = B.T.tocsr()
    P = len(players)

    def beta_step(beta, f, iters):
        for _ in range(iters):
            xb = X @ beta
            mu = e * np.exp(xb + f)
            beta = solve_pcg((X.T @ sp.diags(mu) @ X).tocsr() + Pl, X.T @ (mu * (xb + (Y - mu) / mu)), x0=beta)
        return beta

    beta = beta_step(beta, 0.0, 8)                                       # plain log-link fit
    vals, vecs = spla.eigsh(pair_MB(B, 3600 * (Y - e * np.exp(X @ beta))), k=k, which="LA")
    o = np.argsort(vals)[::-1]
    vals, U = vals[o], 0.5 * vecs[:, o]                                  # spectral initialization
    if mu_rel is not None:
        mu_u = mu_rel * vals[-1] / 3600
    s, q = B @ U, B @ (U ** 2).sum(1)
    for it in range(n_outer):
        f = 0.5 * ((s ** 2).sum(1) - q)
        beta = beta_step(beta, f, 2)
        xb = X @ beta
        for i in range(P):                                               # Newton step per player
            R = BT.indices[BT.indptr[i]:BT.indptr[i + 1]]
            ui, g = U[i], s[R] - U[i]
            muR = e[R] * np.exp(xb[R] + 0.5 * ((s[R] ** 2).sum(1) - q[R]))
            H = (g * muR[:, None]).T @ g + mu_u * np.eye(k)
            new = ui + np.linalg.solve(H, g.T @ (Y[R] - muR) - mu_u * ui)
            s[R] += new - ui
            q[R] += (new ** 2).sum() - (ui ** 2).sum()
            U[i] = new
        if verbose:
            f = 0.5 * ((s ** 2).sum(1) - q)
            eta = xb + f
            mu = e * np.exp(eta)
            O = np.sum(mu - Y * eta) + 0.5 * beta @ (Pl @ beta) + 0.5 * mu_u * np.sum(U ** 2)
            print(f"it {it}: O {O:.2f}  sd(f) {f.std():.4f}  norms {np.linalg.norm(U, axis=0).round(3)}")
    eff = pd.DataFrame(dict(key=keys, off=beta[:Q], dfn=beta[Q:2 * Q]))
    if info is not None:
        eff.attrs["prior"] = _prior_attrs(beta[2 * Q + nC:], A.shape[1], p)
    return dict(eff=eff, U=pd.DataFrame(U, index=players), lam_over=vals / 3600)


def _irls_offset(X, Y, e, P, f, beta0, n_iter=12, tol=1e-6):
    """Penalized quasi-Poisson IRLS with a fixed offset f (log scale)."""
    beta = beta0.copy()
    for _ in range(n_iter):
        xb = X @ beta
        mu = e * np.exp(xb + f)
        new = solve_pcg((X.T @ sp.diags(mu) @ X).tocsr() + P, X.T @ (mu * (xb + (Y - mu) / mu)), x0=beta)
        done = np.max(np.abs(new - beta)) < tol
        beta = new
        if done:
            break
    return beta


def spectral_test_sides(years, mfit, info=None, n_boot=5, k=6, seed=0, l0=300.0, l1=3000.0, verbose=True):
    """Spectral test of pair chemistry on DEFENCE (and, as a control, on offence) after the final model.

    The log-link model is refitted with the offensive chemistry of mfit as a fixed offset (and the age / rookie
    prior if info is given). Pair-excess matrices of the residuals: M_ij = sum over rows where i, j are both
    on the attacking (offence) or defending (defence) side of 3600 (Y - mu). Defensive chemistry (pairs that
    concede less than predicted) shows up as NEGATIVE eigenvalues of the defensive matrix; units that concede
    more, as positive ones. Null: wild (Rademacher) bootstrap of the residuals, refitted with the same system.

    Calibration: with the strong penalty of the rating model (L0, L1), residuals keep the part of every player's
    true effect removed by shrinkage; that bias is player-aligned, inflates the pair spectrum, and the bootstrap
    (whose "truth" is already shrunk) does not reproduce it, so the test becomes anti-conservative. On synthetic
    data without chemistry, observed extremes exceed the null by ~20-40% at (L0, L1) and match it at weak
    penalties, hence the default (l0, l1) = (300, 3000): an almost unshrunk additive fit for the test only.

    Returns dict(obs = {side: (top, bottom)}, null = {side: [(top, bottom), ...]}, M = {side: matrix},
    players = {side: ids}).
    """
    r = load_ev2(years, "xg")
    X, keys, cc = design_ps(r)
    Q, nC = len(keys), len(cc)
    e, Y, ic = r.dur.values / 3600, r.y.values, 2 * Q
    if info is not None:
        A, rk = prior_design(keys, info)
        X = sp.hstack([X, sp.csr_matrix((X.shape[0], 2 * (A.shape[1] + 1)))]).tocsr()
    mu0 = Y.sum() / e.sum()
    P = (mu0 / 3600) * (penalty(Q, nC, diff_matrix(keys), l0, l1) if info is None
                        else penalty_prior(Q, nC, diff_matrix(keys), A, rk, l0, l1))
    kk = mfit["U"].shape[1]
    f = synergy(r, mfit["U"], np.ones(kk))
    beta0 = np.zeros(X.shape[1])
    beta0[ic] = np.log(mu0)
    beta = _irls_offset(X, Y, e, P, f, beta0, n_iter=20)
    mu = e * np.exp(X @ beta + f)

    inc = {}
    for side, col in (("off", "off"), ("def", "dfn")):
        players = np.unique(np.concatenate(r[col].values))
        pid = {p: j for j, p in enumerate(players)}
        inc[side] = (player_block(r[col], pid, len(players), 0, 1.0)[:, :len(players)].tocsr(), players)

    def spectra(res):
        out, Ms = {}, {}
        for side, (B, _) in inc.items():
            Ms[side] = pair_MB(B, 3600 * res)
            out[side] = extremes(Ms[side], k)
        return out, Ms

    obs, M = spectra(Y - mu)
    if verbose:
        for side in obs:
            print(f"observed {side}: top {np.round(obs[side][0], 1)}  bottom {np.round(obs[side][1], 1)}")
    rng, null = np.random.default_rng(seed), {s_: [] for s_ in inc}
    for b in range(n_boot):
        Ys = mu + rng.choice([-1.0, 1.0], len(Y)) * (Y - mu)
        bs = _irls_offset(X, Ys, e, P, f, beta)
        sp_b, _ = spectra(Ys - e * np.exp(X @ bs + f))
        for side in sp_b:
            null[side].append(sp_b[side])
        if verbose:
            print(f"null draw {b}: " + "  ".join(f"{s_} top {sp_b[s_][0][0]:.1f} bottom {sp_b[s_][1][0]:.1f}" for s_ in sp_b))
    return dict(obs=obs, null=null, M=M, players={s_: v[1] for s_, v in inc.items()})


def _wcorr(x, y, w):
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    return np.average((x - mx) * (y - my), weights=w) / np.sqrt(np.average((x - mx) ** 2, weights=w)
                                                                 * np.average((y - my) ** 2, weights=w))


def _weak_residuals(r, l0, l1):
    """Residuals Y - mu of a weakly penalized log-link fit (player-season effects, no chemistry) on rows r."""
    X, keys, cc = design_ps(r)
    Q, nC = len(keys), len(cc)
    e, Y, ic = r.dur.values / 3600, r.y.values, 2 * Q
    mu0 = Y.sum() / e.sum()
    P = (mu0 / 3600) * penalty(Q, nC, diff_matrix(keys), l0, l1)
    beta0 = np.zeros(X.shape[1])
    beta0[ic] = np.log(mu0)
    beta = _irls_offset(X, Y, e, P, 0.0, beta0, n_iter=20)
    return Y - e * np.exp(X @ beta)


def pair_persistence(years, l0=300.0, l1=3000.0, min_half=60.0, min_season=150.0):
    """Persistence of offensive pair chemistry within and across seasons.

    Residuals of weakly penalized log-link fits WITHOUT chemistry, fitted separately on each set being compared
    (each half-season, each season), so that the player effects of one side cannot absorb the other side.
    For each pair of attackers, x_ij = (sum of residual xG over shared stints) / (shared hours).
    Correlations across pairs (weighted by the harmonic mean of shared TOI):
      r_in[s]       even vs odd games of season s (pairs with >= min_half shared minutes in each half),
      r_across[s]   season s vs s+1 (pairs with >= min_season shared minutes in each),
    and rho = r_across / sqrt(R_s R_s+1) with R = 2 r_in / (1 + r_in): persistence of the pair effect itself
    from one season to the next (1: stable, 0: fully fading).
    """
    r_all = load_ev2(years, "xg")
    players = np.unique(np.concatenate(r_all.off.values))
    pid = {p: j for j, p in enumerate(players)}

    def pairs(r):
        res = _weak_residuals(r.reset_index(drop=True), l0, l1)
        B = player_block(r.off, pid, len(players), 0, 1.0)[:, :len(players)].tocsr()
        E, T = pair_MB(B, res).tocoo(), pair_MB(B, r.dur.values / 3600).tocsr()
        k = E.row < E.col
        i, j = E.row[k], E.col[k]
        t = np.asarray(T[i, j]).ravel()
        return pd.DataFrame(dict(i=i, j=j, x=E.data[k] / np.maximum(t, 1e-9), t=t)).set_index(["i", "j"])

    rows, full = [], {}
    for s in sorted(r_all.season.unique()):
        rs = r_all[r_all.season == s]
        a, b = pairs(rs[rs.game % 2 == 0]), pairs(rs[rs.game % 2 == 1])
        j = a.join(b, lsuffix="0", rsuffix="1", how="inner")
        j = j[(j.t0 >= min_half / 60) & (j.t1 >= min_half / 60)]
        w = 2 / (1 / j.t0 + 1 / j.t1)
        rows.append(dict(season=s, r_in=_wcorr(j.x0.values, j.x1.values, w.values) if len(j) > 10 else np.nan,
                         n_in=len(j)))
        full[s] = pairs(rs)
    out = pd.DataFrame(rows).set_index("season")
    out["R"] = 2 * out.r_in / (1 + out.r_in)
    for s in out.index[:-1]:
        j = full[s].join(full[s + 1], lsuffix="0", rsuffix="1", how="inner")
        j = j[(j.t0 >= min_season / 60) & (j.t1 >= min_season / 60)]
        w = 2 / (1 / j.t0 + 1 / j.t1)
        out.loc[s, "r_across"] = _wcorr(j.x0.values, j.x1.values, w.values) if len(j) > 10 else np.nan
        out.loc[s, "n_across"] = len(j)
        RR = out.loc[s, "R"] * out.loc[s + 1, "R"]
        out.loc[s, "rho"] = out.loc[s, "r_across"] / np.sqrt(RR) if RR > 0 else np.nan
    return out
