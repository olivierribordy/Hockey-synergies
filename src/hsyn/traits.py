"""Chemistry from observable traits: s_ij = x_i' W x_j for forward pairs, x = a player's public profile.

Style vectors learned from results with other partners do not predict new pairs (evaluate.chem_heldout and the
out-of-sample materialization test). Here the interaction is built from what is known about each player himself:
handedness, position, shot profile and creation profile, so it applies to a pair that has never played together.

Workflow (one origin S): profiles from seasons S-k..S-1 -> W fitted on the 5v5 xG of those seasons (Poisson,
player part as offset) -> predicted synergy of every forward pair -> test on season S by pair history
(materialization coefficient beta, as for the style vectors).
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import cache, config
from .fetch import cget, iter_pbp
from .rows import context, load_ev2

FEATURES = ["right", "center", "dist", "slap", "tip", "backhand", "rebound", "rush", "playmaker", "shots60"]


def handedness(ids):
    """1 if the player shoots right, 0 if left, NaN if unknown (player landing pages, cached on disk)."""
    import requests
    from .meta import PLAYER
    sess, out = requests.Session(), {}
    for p in ids:
        j = cget(PLAYER.format(p=int(p)), config.raw_dir() / f"player_{int(p)}.json.gz", sess)
        s = (j or {}).get("shootsCatches")
        out[int(p)] = 1.0 if s == "R" else (0.0 if s == "L" else np.nan)
    return pd.Series(out, dtype=float)


def season_points(y):
    """Goals and primary assists by player in season y (all situations)."""
    g, a1 = {}, {}
    for _, j in iter_pbp(y):
        for pl in j.get("plays", []):
            if pl.get("typeDescKey") != "goal":
                continue
            d = pl.get("details", {})
            for key, dd in (("scoringPlayerId", g), ("assist1PlayerId", a1)):
                if d.get(key):
                    dd[d[key]] = dd.get(d[key], 0) + 1
    return pd.DataFrame(dict(g=pd.Series(g, dtype=float), a1=pd.Series(a1, dtype=float))).fillna(0.0)


def season_toi5(y):
    """5v5 time on ice (hours) by skater in season y (attacking side of the 5v5 rows = all 5v5 time)."""
    r = load_ev2([y], "xg")
    t = {}
    for sk, d in zip(r.off.values, r.dur.values):
        for i in sk:
            t[int(i)] = t.get(int(i), 0.0) + d
    return pd.Series(t, dtype=float) / 3600


def profiles(years, info, pseudo=50.0):
    """Standardized forward profiles from seasons `years`: handedness, centre, and (5v5 unblocked shots, shrunk
    toward the forward mean with `pseudo` shots) mean distance, shares of slap shots, tips / deflections,
    backhands, rebounds, rush shots; playmaker index A1 / (G + A1) (shrunk with 10 points); 5v5 shots per 60.
    -> DataFrame indexed by player, columns FEATURES (mean 0, sd 1 over forwards)."""
    from .finishing import shots_with_goalies
    sh = shots_with_goalies(years)
    sh = sh[sh.season.isin(years)].copy()
    stg = sh["stg"] if "stg" in sh else sh.get("strength", pd.Series("5v5", index=sh.index))
    sh = sh[stg == "5v5"]
    shot = sh["shot"] if "shot" in sh else pd.Series("wrist", index=sh.index)
    sh["slap"] = (shot == "slap").astype(float)
    sh["tip"] = shot.isin(["tip-in", "deflected"]).astype(float)
    sh["backhand"] = (shot == "backhand").astype(float)
    for c in ("rebound", "rush"):
        sh[c] = sh[c].astype(float) if c in sh else 0.0
    if "dist" not in sh:
        sh["dist"] = 30.0
    fwd = set(info.index[info.pos.isin(["C", "L", "R"])])
    sh = sh[sh.shooter.isin(fwd)]
    agg = sh.groupby("shooter").agg(n=("dist", "size"), dist=("dist", "mean"), slap=("slap", "mean"),
                                    tip=("tip", "mean"), backhand=("backhand", "mean"),
                                    rebound=("rebound", "mean"), rush=("rush", "mean"))
    mu = {c: np.average(agg[c], weights=agg.n) for c in ["dist", "slap", "tip", "backhand", "rebound", "rush"]}
    for c, m in mu.items():
        agg[c] = (agg[c] * agg.n + m * pseudo) / (agg.n + pseudo)
    pts, toi = pd.DataFrame(columns=["g", "a1"], dtype=float), pd.Series(dtype=float)
    for y in years:
        pts = pts.add(cache.memo(f"season_points_{y}", season_points, y), fill_value=0.0)
        toi = toi.add(cache.memo(f"season_toi5_{y}", season_toi5, y), fill_value=0.0)
    ids = sorted(set(agg.index) | (set(toi.index) & fwd))
    X = pd.DataFrame(index=pd.Index(ids, name="player"))
    X = X.join(agg.drop(columns="n"))
    for c, m in mu.items():
        X[c] = X[c].fillna(m)
    p = pts.reindex(ids).fillna(0.0)
    X["playmaker"] = (p.a1 + 5.0) / (p.g + p.a1 + 10.0)
    X["shots60"] = agg.n.reindex(ids).fillna(0.0) / toi.reindex(ids).clip(lower=1.0).fillna(1.0)
    X["center"] = (info.pos.reindex(ids) == "C").astype(float)
    X["right"] = cache.memo(f"handedness_{min(years)}_{max(years)}", handedness, ids).reindex(ids)
    X["right"] = X.right.fillna(X.right.mean())
    X = X[FEATURES]
    return (X - X.mean()) / X.std().replace(0, 1)


def _pair_terms(p):
    """Index pairs (a <= b) of the upper triangle of a p x p symmetric matrix."""
    return [(a, b) for a in range(p) for b in range(a, p)]


def pair_features(r, X):
    """For each row, sum over attacking forward pairs {i, j} of the symmetrized outer products x_i x_j' (upper
    triangle, off-diagonal terms doubled): s_row = sum_pairs x_i' W x_j = Z_row . w. Forwards without a profile
    count as the average forward (x = 0)."""
    pid = {int(p): k for k, p in enumerate(X.index)}
    V = X.values
    p = V.shape[1]
    I, J = [], []
    for k, sk in enumerate(r.off.values):
        for i in sk:
            j = pid.get(int(i))
            if j is not None:
                I.append(k)
                J.append(j)
    B = sp.csr_matrix((np.ones(len(I)), (I, J)), shape=(len(r), len(V)))
    S = B @ V                                                   # sum of profiles in the unit
    Q = B @ np.einsum("ia,ib->iab", V, V).reshape(len(V), p * p)  # sum of own outer products
    T = 0.5 * (np.einsum("ra,rb->rab", S, S).reshape(len(r), p * p) - Q)   # sum over pairs x_i x_j'
    T = T.reshape(len(r), p, p)
    cols = [T[:, a, b] * (1.0 if a == b else 2.0) for a, b in _pair_terms(p)]
    return np.column_stack(cols)


def W_from(w, p):
    M = np.zeros((p, p))
    for (a, b), v in zip(_pair_terms(p), w):
        M[a, b] = M[b, a] = v
    return M


def _fit_offset(Zs, C, Y, e, off, ridge):
    """Quasi-Poisson IRLS: log mu = log e + off + C a + Zs w, ridge on w only."""
    X = sp.hstack([sp.csr_matrix(C), sp.csr_matrix(Zs)]).tocsr()
    nC = C.shape[1]
    P = sp.diags(np.r_[np.full(nC, 1e-8), np.full(X.shape[1] - nC, ridge)]).tocsr()
    b = np.zeros(X.shape[1])
    b[0] = np.log(Y.sum() / np.exp(off).dot(e))
    for _ in range(25):
        eta = X @ b + off
        mu = e * np.exp(eta)
        H = (X.T @ sp.diags(mu) @ X).tocsr() + P
        g = X.T @ (Y - mu) - P @ b
        step = sp.linalg.spsolve(H.tocsc(), g)
        b = b + step
        if np.max(np.abs(step)) < 1e-7:
            break
    H = (X.T @ sp.diags(e * np.exp(X @ b + off)) @ X).tocsr() + P
    cov = np.linalg.inv(H.toarray())
    return b, cov, nC


def fit_W(years, X, offsets, ridge=1.0):
    """Fit W on the 5v5 xG of `years`, with each season's player part as offset (offsets[y] = DataFrame of off /
    dfn effects by player). Returns dict(W, w, se_w): w on the upper triangle (FEATURES pairs)."""
    from .rapm import player_part
    Z, C, Y, E, O = [], [], [], [], []
    for y in years:
        r = load_ev2([y], "xg")
        r = r[r.dur > 0].reset_index(drop=True)
        Z.append(pair_features(r, X))
        C.append(context(r).astype(float).assign(**{f"season_{y}": 1.0}))
        e = r.dur.values / 3600
        Y.append(r.rate.values * e)
        E.append(e)
        O.append(player_part(r, offsets[y]))
    C = pd.concat(C, ignore_index=True).fillna(0.0)
    C = C.drop(columns=[c for c in C.columns if c == f"season_{years[0]}"]).values
    b, cov, nC = _fit_offset(np.vstack(Z), C, np.concatenate(Y), np.concatenate(E), np.concatenate(O), ridge)
    w, se = b[nC:], np.sqrt(np.diag(cov)[nC:])
    p = X.shape[1]
    return dict(w=pd.Series(w, index=[f"{X.columns[a]}*{X.columns[b]}" for a, b in _pair_terms(p)]),
                se_w=se, W=pd.DataFrame(W_from(w, p), index=X.columns, columns=X.columns))


def pair_synergy(W, X, pairs):
    """Predicted s_ij = x_i' W x_j for sorted ID pairs (players without a profile: x = 0)."""
    Xd = {int(i): v for i, v in zip(X.index, X.values)}
    Wm = W.values
    z = np.zeros(Wm.shape[0])
    return pd.Series([float(Xd.get(a, z) @ Wm @ Xd.get(b, z)) for a, b in pairs],
                     index=pd.MultiIndex.from_tuples(pairs), dtype=float)


def materialization(S, W, X, fx, prev_hours, pos, thresholds=(0.0, 5.0)):
    """Season S: Poisson regression of 5v5 xG on the trait-predicted synergy of the attacking forward pairs, split
    by their hours together before S (new = 0, some < 5 h, established >= 5 h), forecast ratings fx as offset,
    context refitted. beta = 1: the predicted synergy materializes; 0: it does not."""
    from .rapm import player_part
    r = load_ev2([S], "xg")
    r = r[r.dur > 0].reset_index(drop=True)
    Xd = {int(i): v for i, v in zip(X.index, X.values)}
    Wm = W.values
    f = np.zeros((len(r), 3))
    for k, sk in enumerate(r.off.values):
        u = sorted(int(i) for i in sk if pos.get(int(i)) == "F")
        for a in range(len(u)):
            xa = Xd.get(u[a])
            if xa is None:
                continue
            for b in range(a + 1, len(u)):
                xb = Xd.get(u[b])
                if xb is None:
                    continue
                h = prev_hours.get((u[a], u[b]), 0.0)
                f[k, 0 if h <= thresholds[0] else (1 if h < thresholds[1] else 2)] += float(xa @ Wm @ xb)
    e = r.dur.values / 3600
    C = context(r).values.astype(float)
    b, cov, nC = _fit_offset(f, C, r.rate.values * e, e, player_part(r, fx), 1e-8)
    return dict(beta=pd.Series(b[nC:], index=["new", "some", "established"]),
                se=pd.Series(np.sqrt(np.diag(cov)[nC:]), index=["new", "some", "established"]),
                sd_f=pd.Series(f.std(0), index=["new", "some", "established"]), rows=len(r))
