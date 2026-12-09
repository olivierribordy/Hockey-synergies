"""Regression rows and sparse designs (notebook sections 10, 11, 15.1, 21).

Each 5v5 stint gives two rows, one per attacking team: off / dfn are arrays of skater IDs,
y the attacking team's xG (or goals), dur the duration (s), rate = 3600 y / dur.
Player-season columns are indexed by keys config.ps_key(player, season) = player * 100 + (season - 2000).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config
from .stints import FLIP



def read_stints(y):
    """stints_x_{y}.parquet (stints with xG columns)."""
    return pd.read_parquet(config.path(f"stints_x_{y}.parquet"))


def _ev_mask(st):
    """5v5, both goalies in net, positive duration."""
    return (st.nH == 5) & (st.nA == 5) & (st.HG.map(len) == 1) & (st.AG.map(len) == 1) & (st.dur > 0)


def load_ev(years, target="xg", upto=None):
    """Rows for 5v5 stints with both goalies in net (target 'xg', 'p' or 'G' -> columns {target}H / {target}A).

    Columns: off, dfn, y, dur, home, zs (attacking team's view, 'F' = on the fly), sc (clipped score diff,
    attacking view), season, game, rate.
    """
    S = []
    for y in years:
        st = read_stints(y).assign(season=y)
        S.append(st[_ev_mask(st)])
    st = pd.concat(S, ignore_index=True)
    if upto is not None:
        st = st[st.game <= upto].reset_index(drop=True)     # games after the cutoff are dropped
    zs = st.zs.fillna("F")
    common = dict(dur=st.dur, season=st.season, game=st.game)
    rh = pd.DataFrame(dict(off=st.H, dfn=st.A, y=st[f"{target}H"], home=1, zs=zs,
                           sc=st.score.clip(-2, 2), **common))
    ra = pd.DataFrame(dict(off=st.A, dfn=st.H, y=st[f"{target}A"], home=0, zs=zs.map({**FLIP, "F": "F"}),
                           sc=(-st.score).clip(-2, 2), **common))
    r = pd.concat([rh, ra], ignore_index=True)
    r["rate"] = 3600 * r.y / r.dur
    return r


def pp_carry(st, window=20, min_len=10):
    """Flags ppH / ppA: the home / away team had a real man advantage (both goalies in, contiguous run of
    advantage stints lasting >= min_len s) that ended <= window s before the stint start."""
    st = st.sort_values(["game", "start"]).reset_index(drop=True)
    for side in ("H", "A"):
        full = (st.HG.map(len) == 1) & (st.AG.map(len) == 1)
        c = (((st.nH > st.nA) if side == "H" else (st.nA > st.nH)) & full).values
        g, s0, e0 = st.game.values, st.start.values, st.end.values
        cont = np.r_[False, (g[1:] == g[:-1]) & (s0[1:] == e0[:-1])]
        run = np.cumsum(c & ~(np.r_[False, c[:-1]] & cont))
        runs = (pd.DataFrame(dict(game=g, run=run, end=e0, dur=st.dur.values))[c]
                .groupby(["game", "run"]).agg(end=("end", "max"), dur=("dur", "sum")).reset_index())
        ends = (runs.loc[runs.dur >= min_len, ["game", "end"]]
                .rename(columns={"end": f"pp{side}_end"}).sort_values(f"pp{side}_end"))
        st = pd.merge_asof(st.sort_values("start"), ends, left_on="start", right_on=f"pp{side}_end",
                           by="game", direction="backward")
        st[f"pp{side}"] = (st.start - st[f"pp{side}_end"]) <= window
        st = st.sort_values(["game", "start"]).reset_index(drop=True)
    return st


_GAME_FILTER = None


class fit_games:
    """Context manager: while active, load_ev2 / load_pp keep only the games g with keep(g) True
    (e.g. keep = lambda g: g % 2 == 0 for split-sample fits). Deployment code should be run outside it."""
    def __init__(self, keep):
        self.keep = keep

    def __enter__(self):
        global _GAME_FILTER
        self.prev, _GAME_FILTER = _GAME_FILTER, self.keep
        return self

    def __exit__(self, *a):
        global _GAME_FILTER
        _GAME_FILTER = self.prev


def _filter_games(st):
    if _GAME_FILTER is None:
        return st
    return st[np.asarray(_GAME_FILTER(st.game.values), bool)].reset_index(drop=True)


def load_ev2(years, target="xg", window=20, upto=None):
    """load_ev rows plus post_pp / post_pk carryover flags (attacking team's view).

    Rows are NOT in the same order as load_ev (pp_carry re-sorts the stints).
    upto: keep only games with ID <= upto (IDs are chronological, so this cuts a season at a date).
    """
    S = []
    for y in years:
        st = pp_carry(read_stints(y).assign(season=y), window)
        S.append(st[_ev_mask(st)])
    st = pd.concat(S, ignore_index=True)
    if upto is not None:
        st = st[st.game <= upto].reset_index(drop=True)     # games after the cutoff are dropped
    st = _filter_games(st)
    zs = st.zs.fillna("F")
    common = dict(dur=st.dur, season=st.season, game=st.game)
    rh = pd.DataFrame(dict(off=st.H, dfn=st.A, y=st[f"{target}H"], home=1, zs=zs, sc=st.score.clip(-2, 2),
                           post_pp=st.ppH, post_pk=st.ppA, **common))
    ra = pd.DataFrame(dict(off=st.A, dfn=st.H, y=st[f"{target}A"], home=0, zs=zs.map({**FLIP, "F": "F"}),
                           sc=(-st.score).clip(-2, 2), post_pp=st.ppA, post_pk=st.ppH, **common))
    r = pd.concat([rh, ra], ignore_index=True)
    r["rate"] = 3600 * r.y / r.dur
    return r


def load_pp(years, target="xg", upto=None):
    """Rows for man-advantage stints (both goalies in), from the power-play team's view.

    off = PP skaters, dfn = short-handed skaters, y = xG of the PP team, stg = '5v4' / '5v3' / '4v3'.
    """
    S = []
    for y in years:
        st = read_stints(y).assign(season=y)
        m = ((st.HG.map(len) == 1) & (st.AG.map(len) == 1) & (st.nH != st.nA)
             & (np.minimum(st.nH, st.nA) >= 3) & (st.dur > 0))
        S.append(st[m])
    st = pd.concat(S, ignore_index=True)
    if upto is not None:
        st = st[st.game <= upto].reset_index(drop=True)     # games after the cutoff are dropped
    st = _filter_games(st)
    h = (st.nH > st.nA).values                                # home team on the power play
    zs = st.zs.fillna("F")
    r = pd.DataFrame(dict(
        off=[a if hh else b for hh, a, b in zip(h, st.H, st.A)],
        dfn=[b if hh else a for hh, a, b in zip(h, st.H, st.A)],
        y=np.where(h, st[f"{target}H"], st[f"{target}A"]), home=h.astype(int),
        zs=np.where(h, zs, zs.map({**FLIP, "F": "F"})), sc=np.where(h, st.score, -st.score).clip(-2, 2),
        stg=[f"{max(a, b)}v{min(a, b)}" for a, b in zip(st.nH, st.nA)],
        dur=st.dur, season=st.season, game=st.game))
    r["rate"] = 3600 * r.y / r.dur
    return r


def context(r):
    """Dense context matrix (unpenalized): intercept, home, zone start (ref. on the fly), score (ref. tied),
    season (ref. first season of r), plus post_pp / post_pk when the rows carry them (load_ev2)."""
    C = pd.DataFrame({"icpt": 1.0, "home": r.home.astype(float)})
    for z in ("O", "D", "N"):
        C[f"zs_{z}"] = (r.zs == z).astype(float)
    for s in (-2, -1, 1, 2):
        C[f"sc_{s}"] = (r.sc == s).astype(float)
    for y in sorted(r.season.unique())[1:]:
        C[f"season_{y}"] = (r.season == y).astype(float)
    for c in ("post_pp", "post_pk"):
        if c in r:
            C[c] = r[c].astype(float).values
    return C


def player_block(lists, pid, P, offset, val):
    """Sparse indicator block (n x 2P): row r gets `val` in column offset + pid[i] for each player i in lists[r]."""
    n = len(lists)
    lens = np.fromiter((len(l) for l in lists), int, n)
    rows = np.repeat(np.arange(n), lens)
    cols = np.fromiter((pid[p] for l in lists for p in l), int, lens.sum()) + offset
    return sp.csr_matrix((np.full(len(rows), val), (rows, cols)), shape=(n, 2 * P))


def design(r):
    """Single-season design X = [offense (+1) | defense (-1) | context] -> (X, player IDs, context names)."""
    players = np.unique(np.concatenate(r.off.values))
    pid = {p: k for k, p in enumerate(players)}
    P = len(players)
    Xp = player_block(r.off, pid, P, 0, 1.0) + player_block(r.dfn, pid, P, P, -1.0)
    C = context(r)
    return sp.hstack([Xp, sp.csr_matrix(C.values)]).tocsr(), players, list(C.columns)


def ps_codes(lists, seasons):
    """Flatten player lists into keys config.ps_key(player, season), with their row indices."""
    lens = np.fromiter((len(l) for l in lists), int, len(lists))
    pl = np.concatenate(lists.values).astype(np.int64)
    se = np.repeat(seasons.values, lens)
    return config.ps_key(pl, se), np.repeat(np.arange(len(lists)), lens)


def design_ps(r):
    """Player-SEASON design [offense (+1) | defense (-1) | context] -> (X, sorted keys, context names)."""
    off_c, off_r = ps_codes(r.off, r.season)
    dfn_c, dfn_r = ps_codes(r.dfn, r.season)
    keys = np.unique(off_c)
    Q, n = len(keys), len(r)
    Xo = sp.csr_matrix((np.ones(len(off_c)), (off_r, np.searchsorted(keys, off_c))), shape=(n, 2 * Q))
    Xd = sp.csr_matrix((-np.ones(len(dfn_c)), (dfn_r, Q + np.searchsorted(keys, dfn_c))), shape=(n, 2 * Q))
    C = context(r)
    return sp.hstack([Xo + Xd, sp.csr_matrix(C.values)]).tocsr(), keys, list(C.columns)


def diff_matrix(keys):
    """Season-difference operator D: one row per consecutive pair of seasons of a player,
    (beta_{i,s'} - beta_{i,s}) / sqrt(s' - s)."""
    pl, se = config.key_player(keys), config.key_season(keys)
    i = np.where(pl[1:] == pl[:-1])[0]
    wgt = 1 / np.sqrt(se[i + 1] - se[i])
    m = len(i)
    return sp.csr_matrix((np.r_[-wgt, wgt], (np.r_[np.arange(m), np.arange(m)], np.r_[i, i + 1])),
                         shape=(m, len(keys)))


def pair(x):
    """(offense, defense) values of a penalty given as a scalar (same for both) or a pair."""
    return (x, x) if np.ndim(x) == 0 else (x[0], x[1])


def penalty(Q, nC, D, lam0, lam1):
    """Block-diagonal penalty: (lam0 I + lam1 D'D) for offense and for defense, 0 for the context.
    lam0 / lam1: scalars, or (offense, defense) pairs."""
    B = [l0 * sp.identity(Q) + l1 * (D.T @ D) for l0, l1 in zip(pair(lam0), pair(lam1))]
    return sp.block_diag([B[0], B[1], sp.csr_matrix((nC, nC))]).tocsr()


def incidence(r):
    """Sparse rows x players incidence of the attacking skaters, and the player IDs in column order."""
    players = np.unique(np.concatenate(r.off.values))
    P = len(players)
    pid = {p: j for j, p in enumerate(players)}
    return player_block(r.off, pid, P, 0, 1.0)[:, :P].tocsr(), players


def pair_MB(B, v):
    """M_ij = sum over rows where i, j both attack (i != j) of v_r, for incidence matrix B."""
    M = (B.T @ sp.diags(v) @ B).tocsr()
    M = (M - sp.diags(M.diagonal())).tocsr()            # zero the diagonal without changing the sparsity pattern
    M.eliminate_zeros()
    return M


def has(lists, pid):
    """Boolean mask of rows whose player list contains pid."""
    return np.fromiter((pid in a for a in lists), bool, len(lists))
