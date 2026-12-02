"""Penalties drawn and taken (individual attribution from the play-by-play).

For player-season (i, s) and kind k in {drawn, taken}, counts per game follow
    N_{i,g} ~ Poisson( t_{i,g} exp(c_g + delta_{i,s}) ),
with t = time on ice (h), c = context (intercept, defenseman, season) and delta penalized by
lam0 ||delta||^2 + lam1 ||D delta||^2 (random walk across seasons), as for the other player effects.
Value: v = net power-play goals per penalty, so a player is worth v x (excess drawn - excess taken),
excess = (e^delta - 1) x (expected count of an average player at his position, same TOI).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import config
from .fetch import iter_pbp
from .rapm import fit_ll_gen
from .rows import diff_matrix, read_stints

L_PEN = {"drawn": (3.0, 100.0), "taken": (1.0, 300.0)}    # (lam0, lam1) chosen by CV (2021-2026)
PP_TYPES = {"MIN", "MAJ"}            # penalties that can create a power play (misconducts / penalty shots excluded)


def load_penalties(years, games=None):
    """Penalty events of the cached games: game, season, type, desc, duration, weight, taken (player), drawn (player).

    weight = duration / 2 (minor = 1, double minor = 2, major = 2.5) for minors / majors, 0 otherwise;
    fighting majors get weight 0 (almost always coincidental). games: restrict to these game IDs.
    """
    rows = []
    keep = None if games is None else set(games)
    for y in years:
        for g, j in iter_pbp(y):
            if keep is not None and g not in keep:
                continue
            for p in j["plays"]:
                if p.get("typeDescKey") != "penalty":
                    continue
                d = p.get("details", {})
                tc, desc, dur = d.get("typeCode"), d.get("descKey", ""), d.get("duration", 0) or 0
                w = dur / 2 if (tc in PP_TYPES and "fighting" not in desc) else 0.0
                rows.append(dict(game=g, season=y, type=tc, desc=desc, duration=dur, weight=w,
                                 taken=d.get("committedByPlayerId"), drawn=d.get("drawnByPlayerId")))
    return pd.DataFrame(rows)


def player_games(years, upto=None):
    """Time on ice (all strengths, hours) of every player in every kept game -> DataFrame(player, game, season, toi).
    upto: keep only games with ID <= upto."""
    out = []
    for y in years:
        st = read_stints(y)
        if upto is not None:
            st = st[st.game <= upto]
        e = pd.concat([st[["game", c, "dur"]].rename(columns={c: "player"}) for c in ("H", "A")]).explode("player")
        e = e.dropna(subset=["player"]).astype({"player": np.int64})
        out.append(e.groupby(["player", "game"]).dur.sum().div(3600).rename("toi").reset_index().assign(season=y))
    return pd.concat(out, ignore_index=True)


def counts(years, pen=None, pg=None, upto=None):
    """Rows (player, game) with toi and weighted counts drawn / taken (only games kept by the pipeline)."""
    pg = player_games(years, upto) if pg is None else pg
    pen = load_penalties(years, pg.game.unique()) if pen is None else pen
    pen = pen[pen.weight > 0]
    for k in ("drawn", "taken"):
        c = pen.dropna(subset=[k]).astype({k: np.int64}).groupby([k, "game"]).weight.sum()
        c.index = c.index.set_names(["player", "game"])
        pg = pg.merge(c.rename(k).reset_index(), on=["player", "game"], how="left")
    return pg.fillna({"drawn": 0.0, "taken": 0.0})


def value_per_penalty(years, pen=None):
    """Net power-play goals (PP team minus short-handed team, both goalies in) per weighted penalty."""
    net, games = 0.0, set()
    for y in years:
        st = read_stints(y)
        full = (st.HG.map(len) == 1) & (st.AG.map(len) == 1)
        net += ((st.GH - st.GA)[full & (st.nH > st.nA)].sum() + (st.GA - st.GH)[full & (st.nA > st.nH)].sum())
        games |= set(st.game.unique())
    pen = load_penalties(years, games) if pen is None else pen
    return net / pen.weight.sum()


def split_half(c, pos, kind, min_toi=5.0):
    """Even/odd-game correlation of a player's raw rate per 60 (players with >= min_toi hours in each half)."""
    out = {}
    c = c.assign(half=c.game % 2)
    for y, d in c.groupby("season"):
        a = d.groupby(["player", "half"])[[kind, "toi"]].sum().unstack("half")
        a = a[(a.toi[0] >= min_toi) & (a.toi[1] >= min_toi)]
        r0, r1 = a[kind][0] / a.toi[0], a[kind][1] / a.toi[1]
        out[y] = (np.corrcoef(r0, r1)[0, 1], len(a))
    return pd.DataFrame(out, index=["corr", "n"]).T


def design(c, pos):
    """[player-season indicators | intercept, defenseman, season dummies] for count rows c."""
    key = config.ps_key(c.player.values, c.season.values)
    keys = np.unique(key)
    n, Q = len(c), len(keys)
    Xp = sp.csr_matrix((np.ones(n), (np.arange(n), np.searchsorted(keys, key))), shape=(n, Q))
    C = pd.DataFrame({"icpt": 1.0, "isD": (c.player.map(pos) == "D").astype(float).values})
    for s in sorted(c.season.unique())[1:]:
        C[f"season_{s}"] = (c.season == s).astype(float).values
    return sp.hstack([Xp, sp.csr_matrix(C.values)]).tocsr(), keys, list(C.columns)


def _pen(keys, nC, l0, l1):
    return sp.block_diag([l0 * sp.identity(len(keys)) + l1 * (diff_matrix(keys).T @ diff_matrix(keys)),
                          sp.csr_matrix((nC, nC))]).tocsr()


def fit(c, pos, kind, l0, l1):
    """Smoothed Poisson rates -> dict(eff = DataFrame(key, delta), coef = context coefficients, X, keys, cc)."""
    c = c[c.player.map(pos).isin(["F", "D"])]
    X, keys, cc = design(c, pos)
    b = fit_ll_gen(X, c[kind].values, c.toi.values, _pen(keys, len(cc), l0, l1), len(keys))
    return dict(eff=pd.DataFrame(dict(key=keys, delta=b[:len(keys)])), coef=dict(zip(cc, b[len(keys):])),
                X=X, keys=keys, cc=cc, b=b, rows=c)


def cv(c, pos, kind, l0s, l1s, K=5):
    """Held-out Poisson deviance per player-game over a (lam0, lam1) grid, folds grouped by game."""
    from .special import pdev
    c = c[c.player.map(pos).isin(["F", "D"])].reset_index(drop=True)
    X, keys, cc = design(c, pos)
    Y, e = c[kind].values, c.toi.values
    games = c.game.unique()
    fold = c.game.map(pd.Series(np.random.default_rng(1).permutation(len(games)) % K, index=games)).values
    err = pd.DataFrame(0.0, index=l0s, columns=l1s)
    for k in range(K):
        tr, te = fold != k, fold == k
        b = None
        for l0 in l0s:
            for l1 in l1s:
                b = fit_ll_gen(X[tr], Y[tr], e[tr], _pen(keys, len(cc), l0, l1), len(keys), beta0=b)
                err.loc[l0, l1] += pdev(Y[te], e[te] * np.exp(X[te] @ b))
        print(f"{kind}: fold {k} done")
    return err / len(c)


def season_table(fits, v, names=None):
    """Per player-season: TOI, raw and fitted rates per 60, excess drawn / taken vs an average player at his
    position with the same TOI, and the value in goals: pen = v x (excess drawn - excess taken)."""
    out = None
    for kind, f in fits.items():
        r = f["rows"].assign(key=lambda d: config.ps_key(d.player, d.season))
        X, b, Q = f["X"], f["b"], len(f["keys"])
        base = np.exp(X[:, Q:] @ b[Q:]) * r.toi.values                  # expected count of an average player
        delta = f["eff"].set_index("key").delta.reindex(r.key).values
        t = (r.assign(base=base, exc=base * np.expm1(delta))
             .groupby("key").agg(toi=("toi", "sum"), n=(kind, "sum"), base=("base", "sum"), exc=("exc", "sum")))
        t = t.rename(columns={"n": kind, "base": f"{kind}_avg", "exc": f"{kind}_exc"})
        t[f"{kind}60"] = t[kind] / t.toi
        out = t if out is None else out.join(t.drop(columns="toi"))
    out = out.reset_index()
    out["player"], out["season"] = config.key_player(out.key), config.key_season(out.key)
    out["pen"] = v * (out.drawn_exc - out.taken_exc)
    if names is not None:
        out["name"] = out.player.map(names)
    return out


def fit_all(years, pos, names=None, lams=L_PEN):
    """Counts, value per penalty, both fits and the season table -> dict(c, v, fits, table)."""
    c = counts(years)
    v = value_per_penalty(years)
    fits = {k: fit(c, pos, k, *lams[k]) for k in ("drawn", "taken")}
    return dict(c=c, v=v, fits=fits, table=season_table(fits, v, names))


def rate_inputs(fits, S, mode, lams=L_PEN):
    """Per kind: (delta by player for season S, context constants) for team projections.

    mode 'current': season-S effects of a fit that includes S (players without S data: forecast).
    mode 'forecast': effects forecast to S from a fit on seasons < S.
    Context constants: icpt + season term (S's own if fitted, else the last fitted season), isD.
    """
    from .rapm import forecast_vals
    out = {}
    for kind, f in fits.items():
        keys, d = f["keys"], f["eff"].delta.values
        fx = forecast_vals(keys, d, S, *lams[kind])
        if mode == "current":
            m = config.key_season(keys) == S
            fx = pd.Series(d[m], index=config.key_player(keys[m])).combine_first(fx)
        co = f["coef"]
        seas = [k for k in co if k.startswith("season_")]
        st = co.get(f"season_{S}", co[max(seas)] if seas else 0.0)
        out[kind] = dict(delta=fx, c0=co["icpt"] + st, cD=co["isD"])
    return out
