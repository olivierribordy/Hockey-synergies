"""Power play and penalty kill with the 5v5 effects as an informative prior (notebook section 21).

PP rows (load_pp): log rate = context + strength + kappa_o * sum_PP o_i^{5v5} - kappa_d * sum_PK d_j^{5v5}
                              + sum_PP delta_i - sum_PK delta_j,
with PP-specific deviations delta penalized by lam0 I + lam1 D'D. Total PP effect = kappa * 5v5 effect + delta.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config
from .rapm import fit_ll_gen
from .rows import context, diff_matrix, load_pp, ps_codes

L_PP = (30, 300)             # (lam0, lam1) chosen by CV


def _e5(eff5):
    """5v5 effects indexed by key (accepts a key column or a key index)."""
    return eff5.set_index("key") if "key" in eff5.columns else eff5


def row_sum5(lists, seasons, col, E5):
    """Per row: sum of the players' 5v5 effect `col` ('off' or 'dfn') for that season (0 if unknown)."""
    codes, rows = ps_codes(lists, seasons)
    out = np.zeros(len(lists))
    np.add.at(out, rows, E5[col].reindex(codes).fillna(0).values)
    return out


def design_pp(r, E5):
    """X = [PP player-seasons (+1) | PK player-seasons (-1) | context + strength + 5v5 prior covariates].

    E5: 5v5 log-scale effects indexed by key. Returns (X, keys_pp, keys_pk, context column names).
    """
    oc, orow = ps_codes(r.off, r.season)
    dc, drow = ps_codes(r.dfn, r.season)
    ko, kd = np.unique(oc), np.unique(dc)
    Qo, Qd, n = len(ko), len(kd), len(r)
    Xo = sp.csr_matrix((np.ones(len(oc)), (orow, np.searchsorted(ko, oc))), shape=(n, Qo + Qd))
    Xd = sp.csr_matrix((-np.ones(len(dc)), (drow, Qo + np.searchsorted(kd, dc))), shape=(n, Qo + Qd))
    C = context(r)
    for g in ("5v3", "4v3"):
        C[f"s{g}"] = (r.stg == g).astype(float).values
    C["prior_off"] = row_sum5(r.off, r.season, "off", E5)         # coefficient kappa_o
    C["prior_def"] = -row_sum5(r.dfn, r.season, "dfn", E5)        # coefficient kappa_d
    return sp.hstack([Xo + Xd, sp.csr_matrix(C.values)]).tocsr(), ko, kd, list(C.columns)


def pen_pp(ko, kd, nC, l0, l1):
    """lam0 I + lam1 D'D on PP and on PK deviations; context and prior coefficients unpenalized."""
    blk = lambda k: l0 * sp.identity(len(k)) + l1 * (diff_matrix(k).T @ diff_matrix(k))
    return sp.block_diag([blk(ko), blk(kd), sp.csr_matrix((nC, nC))]).tocsr()


def pdev(Y, mu):
    """Poisson deviance (sum)."""
    t = np.where(Y > 0, Y * np.log(np.where(Y > 0, Y, 1) / mu), 0.0)
    return 2 * np.sum(t - (Y - mu))


def prepare_pp(years, eff5, upto=None):
    """Rows and design of the PP model -> dict(r, X, ko, kd, cc, Y, e, ic) (upto: game-ID cutoff)."""
    r = load_pp(years, upto=upto)
    X, ko, kd, cc = design_pp(r, _e5(eff5))
    return dict(r=r, X=X, ko=ko, kd=kd, cc=cc, Y=r.y.values, e=r.dur.values / 3600, ic=len(ko) + len(kd))


def cv_pp(d, l0s, l1s, K=5):
    """Held-out Poisson deviance per PP hour over a (lam0, lam1) grid, folds grouped by game (d = prepare_pp)."""
    r, X, Y, e = d["r"], d["X"], d["Y"], d["e"]
    games = r.game.unique()
    fold = r.game.map(pd.Series(np.random.default_rng(1).permutation(len(games)) % K, index=games)).values
    err = pd.DataFrame(0.0, index=l0s, columns=l1s)
    for k in range(K):
        tr, te = fold != k, fold == k
        b = None
        for l0 in l0s:
            for l1 in l1s:
                b = fit_ll_gen(X[tr], Y[tr], e[tr], pen_pp(d["ko"], d["kd"], len(d["cc"]), l0, l1), d["ic"], beta0=b)
                err.loc[l0, l1] += pdev(Y[te], e[te] * np.exp(X[te] @ b))
        print(f"fold {k} done")
    return err / e.sum()


def fit_pp(years, eff5, l0=L_PP[0], l1=L_PP[1], upto=None):
    """PP/PK model on `years` with eff5 (5v5 effects, key/off/dfn) as prior covariates.

    Pass the 5v5 effects of the same origin when backtesting, so that no future season leaks into the prior.
    Returns dict(ko, dev_o, kd, dev_d, k_o, k_d, b, coef, rate, d) with rate the fitted PP xG/60.
    """
    d = prepare_pp(years, eff5, upto)
    Qo, ic, cc = len(d["ko"]), d["ic"], d["cc"]
    b = fit_ll_gen(d["X"], d["Y"], d["e"], pen_pp(d["ko"], d["kd"], len(cc), l0, l1), ic)
    mu = d["e"] * np.exp(d["X"] @ b)
    return dict(ko=d["ko"], dev_o=b[:Qo], kd=d["kd"], dev_d=b[Qo:ic],
                k_o=b[ic + cc.index("prior_off")], k_d=b[ic + cc.index("prior_def")],
                b=b, coef=dict(zip(cc, b[ic:])), rate=mu.sum() / d["e"].sum(), d=d, lams=(l0, l1))


def pp_tables(fit, eff5, names=None):
    """Per player-season PP offence (ppo) and PK defence (pkd): dev, tot = kappa * 5v5 + dev, toi (min),
    xg60 (xG/60 above an average PP / PK skater at the fitted PP rate)."""
    E5, d = _e5(eff5), fit["d"]
    Qo, ic, X, r = len(d["ko"]), d["ic"], d["X"], d["r"]
    ppo = pd.DataFrame(dict(key=fit["ko"], dev=fit["dev_o"]))
    ppo["tot"] = fit["k_o"] * E5.off.reindex(ppo.key).fillna(0).values + ppo.dev
    pkd = pd.DataFrame(dict(key=fit["kd"], dev=fit["dev_d"]))
    pkd["tot"] = fit["k_d"] * E5.dfn.reindex(pkd.key).fillna(0).values + pkd.dev
    for df_, X_ in ((ppo, X[:, :Qo]), (pkd, X[:, Qo:ic])):
        df_["toi"] = np.abs(np.asarray(X_.T @ r.dur.values)).ravel() / 60
        df_["player"], df_["season"] = config.key_player(df_.key), config.key_season(df_.key)
        if names is not None:
            df_["name"] = df_.player.map(names)
    ppo["xg60"] = fit["rate"] * np.expm1(ppo.tot)
    pkd["xg60"] = -fit["rate"] * np.expm1(-pkd.tot)
    return ppo, pkd


def split_half_reliability(fit, eff5, min_toi=60, deviation_only=False):
    """Even/odd-game split-half correlation of PP offence (total, or the PP-specific deviation only) for
    player-seasons with >= min_toi PP minutes, and the Spearman-Brown reliability."""
    E5, d = _e5(eff5), fit["d"]
    Qo, ic, cc = len(d["ko"]), d["ic"], d["cc"]
    l0, l1 = fit["lams"]
    half = {}
    for h in (0, 1):
        m = (d["r"].game.values % 2) == h
        bh = fit_ll_gen(d["X"][m], d["Y"][m], d["e"][m], pen_pp(d["ko"], d["kd"], len(cc), l0, l1), ic)
        prior = 0.0 if deviation_only else bh[cc.index("prior_off") + ic] * E5.off.reindex(d["ko"]).fillna(0).values
        half[h] = prior + bh[:Qo]
    toi = np.abs(np.asarray(d["X"][:, :Qo].T @ d["r"].dur.values)).ravel() / 60
    reg = toi >= min_toi
    r12 = np.corrcoef(half[0][reg], half[1][reg])[0, 1]
    return r12, 2 * r12 / (1 + r12)
