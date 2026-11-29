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

from .rapm import L0, L1, penalty_prior, prior_design, solve_pcg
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


def fit_ll_fm(years, mu_u=None, k=4, n_outer=30, verbose=False, mu_rel=None, l0=L0, l1=L1, upto=None, info=None):
    """Log-link RAPM + offensive low-rank synergy (Lambda = I) with spectral initialization.

    Objective: sum(mu - Y*eta) + 1/2 beta' Pl beta + mu_u/2 ||U||^2,  eta = X beta + f(U).
    mu_rel: if given, mu_u = mu_rel x (k-th activation threshold) of this fit.
    Returns dict(eff = log-scale player-season effects (key, off, dfn), U = player -> k style vectors,
                 lam_over = top-k eigenvalues of M / 3600, i.e. the activation thresholds).
    upto: game-ID cutoff (games after it are ignored).
    info: meta.player_info -> age drift and rookie prior (as rapm.fit_ll); eff.attrs["prior"] holds the estimates.
    """
    r = load_ev2(years, "xg", upto=upto)
    X, keys, cc = design_ps(r)
    Q, nC = len(keys), len(cc)
    e, Y, ic = r.dur.values / 3600, r.y.values, 2 * Q
    if info is not None:
        A, rk = prior_design(keys, info)
        X = sp.hstack([X, sp.csr_matrix((X.shape[0], 2 * (A.shape[1] + 1)))]).tocsr()
    beta = np.zeros(X.shape[1])
    beta[ic] = np.log(Y.sum() / e.sum())
    Pl = (np.exp(beta[ic]) / 3600) * (penalty(Q, nC, diff_matrix(keys), l0, l1) if info is None
                                      else penalty_prior(Q, nC, diff_matrix(keys), A, rk, l0, l1))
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
        x, kk = beta[2 * Q + nC:], A.shape[1]
        eff.attrs["prior"] = dict(theta_off=x[:kk], m_off=x[kk], theta_dfn=x[kk + 1:2 * kk + 1], m_dfn=x[2 * kk + 1])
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
