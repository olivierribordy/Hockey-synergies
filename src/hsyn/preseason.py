"""Preseason projections from opening-night rosters.

At puck drop of season S:
  ratings      forecast to S from seasons < S only (project.inputs_origin(S));
  before       each team's coach deployment at the end of S-1 (last 15 games), with those ratings, anchored on the
               strengths measured on its shifts -- the 'nothing changed' state ('static');
  after        the regular roster: skaters who play for the team in its first 10 games (trimmed to 12F / 6D by
               usage); goalies whose first team of S is this one (within its first 20 games), with start shares
               proportional to their previous season's starts + 5; redeployed in coach mode and anchored:
               s_obs + s(after) - s(before).
Then Monte Carlo seasons from 0 points, scored against the final standings (backtest).
"""
import numpy as np
import pandas as pd

from . import deploy
from .meta import season_scores
from .project import TeamModel, playoff_probs, simulate
from .rows import read_stints

RELOCATED = {"UTA": "ARI"}           # new team code -> predecessor (previous season's data)


def starts(S):
    """Games started by each goalie in season S (starter = goalie with the most TOI in the game, per side)."""
    st = read_stints(S)
    out = {}
    for col in ("HG", "AG"):
        e = st[["game", col, "dur"]].explode(col).dropna()
        e = e.groupby(["game", col]).dur.sum().reset_index()
        top = e.loc[e.groupby("game").dur.idxmax()]
        for p in top[col].astype(np.int64):
            out[int(p)] = out.get(int(p), 0) + 1
    return out


def _first_games(S):
    """Per team, its games of season S in order (game IDs)."""
    sc = season_scores(S).sort_index()
    out = {}
    for g, h, a in zip(sc.index, sc.home, sc.away):
        out.setdefault(h, []).append(g)
        out.setdefault(a, []).append(g)
    return out


def opening_rosters(S, n_games=10, g_games=20):
    """Skaters who play for each team in its first n_games games of S (the regular roster: a star missing only
    opening night is included), and goalies whose first team of S is this one, first appearing within its first
    g_games games. Returns dict team -> dict(skaters=set, goalies=list)."""
    st = read_stints(S)
    sc = season_scores(S)
    first = _first_games(S)
    sk, gp = {}, {}
    for col, side in (("H", "home"), ("A", "away")):
        e = st[["game", col]].explode(col).dropna().drop_duplicates()
        e["team"] = sc[side].reindex(e.game).values
        for T, d in e.groupby("team"):
            keep = set(first.get(T, [])[:n_games])
            for i in d[col][d.game.isin(keep)].astype(np.int64):
                sk.setdefault(T, set()).add(int(i))
                gp.setdefault(T, {})[int(i)] = gp.setdefault(T, {}).get(int(i), 0) + 1
    g_first = {}
    for col, side in (("HG", "home"), ("AG", "away")):
        e = st[["game", col]].explode(col).dropna().sort_values("game")
        e["team"] = sc[side].reindex(e.game).values
        for p, g, T in zip(e[col].astype(np.int64), e.game, e.team):
            if p not in g_first or g < g_first[p][0]:
                g_first[p] = (g, T)
    gl = {}
    for p, (g, T) in g_first.items():
        if g in set(first.get(T, [])[:g_games]):
            gl.setdefault(T, []).append(int(p))
    return {T: dict(skaters=sk.get(T, set()), goalies=gl.get(T, []), gp=gp.get(T, {})) for T in set(sk) | set(gl)}


def preseason_models(S, inp, s, pos, limits=None, n_games=10, n_recent=40, verbose=False):
    """Models of season S at puck drop: 'static' (end of S-1, ratings of S) and 'roster' (opening-night rosters,
    coach redeployment, anchored). Returns dict(static, roster, moves = {team: dict(out, in)}, deployments)."""
    ren = {o: n for n, o in RELOCATED.items()}
    played = season_scores(S - 1)
    if set(RELOCATED) & set(season_scores(S).home):              # relocated team: its predecessor's games
        played = played.assign(home=played.home.replace(ren), away=played.away.replace(ren))
    base = TeamModel(S - 1, inp, played, s, n_recent)
    use = deploy.usage(base, pos)
    br = deploy.with_replacement(base, use)
    ros = opening_rosters(S, n_games)
    gs = starts(S - 1)
    m, moves, deps = base, {}, {}
    for T in sorted(ros):
        if T not in base.teams:
            continue
        coach0 = deploy.from_recent(base, T, pos)
        before = deploy.redeploy(base, T, pos, use=use, before=coach0, limits=limits)
        prev = set(use.index[use.team == T])
        gpT = ros[T].get("gp", {})                               # regulars: most games in the first n_games
        dressed = set()
        for P_, n_ in (("F", 12), ("D", 6)):
            c = sorted((i for i in ros[T]["skaters"] if pos.get(i) == P_),
                       key=lambda i: (-gpT.get(i, 0), -use["all"].get(i, 0.0)))
            dressed |= set(c[:n_])
        g_now, g_before = set(ros[T]["goalies"]), set(before.goalies)
        out = sorted((prev - dressed) | (g_before - g_now))
        inc = sorted((dressed - prev) | (g_now - g_before))
        after = deploy.redeploy(base, T, pos, out=out, inc=inc, dressed=dressed, use=use, before=coach0,
                                limits=limits)
        if g_now:                                                # goalie shares from last season's starts + 5
            wg = {g_: gs.get(g_, 0) + 5.0 for g_ in g_now}
            tot = sum(wg.values())
            after.goalies = {g_: v / tot for g_, v in wg.items()}
        st = deploy.anchored(base, br, after, before, team=T)
        m = deploy.with_deployment(m, None, st, team=T)
        moves[T] = dict(out=out, **{"in": inc})
        deps[T] = (before, after)
        if verbose:
            print(f"{T}: {len(out)} out, {len(inc)} in")
    return dict(static=base, roster=m, moves=moves, deployments=deps)


def _zero_standings(final):
    return final[["div", "conf"]].assign(pts=0, gp=0, otl=0, gf=0, ga=0)


def backtest(S, inp, s, pos, final, sched, tau, limits=None, n_games=10, NS=10_000, seed=0, prev=None,
             n0_prev=0.5, n_recent=40):
    """Preseason projection of season S scored against the final standings.

    final: final standings of S (pts, div, conf, clinch), sched: S's schedule (home, away), tau: OT rate (e.g. the
    previous season's), prev: previous season's final standings (pts, gp) for the naive baseline 'prev_reg'
    (points per game regressed halfway to the mean: weight n0_prev on the league mean).
    Returns dict(table, metrics, models) with variants static / roster / prev_reg."""
    mods = preseason_models(S, inp, s, pos, limits, n_games, n_recent=n_recent)
    st0 = _zero_standings(final)
    n_g = sched.home.value_counts().add(sched.away.value_counts(), fill_value=0).reindex(st0.index)
    cands = {k: simulate(st0, sched, mods[k], NS, seed, tau=tau) for k in ("static", "roster")}
    if prev is not None:
        ren = {o: n for n, o in RELOCATED.items() if n in st0.index and o not in st0.index}
        pp = prev.rename(index=ren).reindex(st0.index)
        rate = (pp.pts / pp.gp).values
        mbar = np.nanmean(rate)
        pace = (1 - n0_prev) * rate + n0_prev * mbar
        sd = np.sqrt(n_g.values * 0.85)                                   # per-game points variance ~ 0.85
        cands["prev_reg"] = pace * n_g.values + np.random.default_rng(seed + 1).standard_normal(
            (NS, len(st0))) * sd
    y = final.pts.reindex(st0.index).values
    made = final.clinch.reindex(st0.index).isin(["x", "y", "z", "p"]).values.astype(float)
    tab = pd.DataFrame(dict(final=y, made=made), index=st0.index)
    tab["expansion"] = ~tab.index.isin(mods["static"].teams)       # no previous season: league average, not scored
    met = {}
    for k, v in cands.items():
        bad = ~np.isfinite(v.mean(0))
        if bad.any():
            print(f"{S} {k}: non-finite projection for {list(st0.index[bad])}")
            v = np.where(np.isfinite(v), v, np.nan)
        p = playoff_probs(np.nan_to_num(v, nan=0.0), st0).clip(1e-3, 1 - 1e-3)
        mu = np.nanmean(v, 0)
        tab[k], tab["po_" + k] = mu, p
        ok = np.isfinite(mu) & np.isfinite(y)
        se = (mu - y) ** 2
        ll = -(made * np.log(p) + (1 - made) * np.log(1 - p))
        met[k] = dict(rmse=np.sqrt(np.nanmean(se)), po_ll=ll.mean(),
                      slope=np.polyfit(mu[ok], y[ok], 1)[0] if ok.sum() > 2 else np.nan)
    tab["season"] = S
    return dict(table=tab, metrics=pd.DataFrame(met).T, models=mods)


def summarize(tables, ref="static"):
    """Pool backtest tables over seasons: RMSE, playoff log-loss, slope and paired differences vs `ref`
    (> 0: the variant is better than ref)."""
    X = pd.concat(tables)
    if "expansion" in X:
        X = X[~X.expansion.astype(bool)].drop(columns="expansion")
    X = X[np.isfinite(X.drop(columns=["season"]).astype(float)).all(1)]
    variants = [c for c in X.columns if c not in ("final", "made", "season", "expansion") and not c.startswith("po_")]
    out = {}
    for v in variants:
        se, sr = (X[v] - X.final) ** 2, (X[ref] - X.final) ** 2
        p, pr = X["po_" + v], X["po_" + ref]
        ll = -(X.made * np.log(p) + (1 - X.made) * np.log(1 - p))
        lr = -(X.made * np.log(pr) + (1 - X.made) * np.log(1 - pr))
        d, dl = sr - se, lr - ll
        out[v] = dict(n=len(X), rmse=np.sqrt(se.mean()), po_ll=ll.mean(), slope=np.polyfit(X[v], X.final, 1)[0],
                      dMSE=d.mean(), dMSE_se=d.std(ddof=1) / np.sqrt(len(d)),
                      dLL=dl.mean(), dLL_se=dl.std(ddof=1) / np.sqrt(len(dl)))
    return pd.DataFrame(out).T


def shrink_loso(tables, var="roster", ref="static"):
    """Leave-one-season-out calibration of the predicted roster effect: for each season, b = slope of
    (final - ref) on (var - ref) fitted on the OTHER seasons; projection ref + b (var - ref). Adds column
    var + '_cal' (and po_ copied from var). Returns the tables and the b per season."""
    X = pd.concat(tables)
    if "expansion" in X:
        X = X[~X.expansion.astype(bool)]
    out, bs = [], {}
    for S, d in X.groupby("season"):
        o = X[X.season != S].dropna(subset=[var, ref, "final"])
        b = np.polyfit(o[var] - o[ref], o.final - o[ref], 1)[0]
        bs[S] = b
        d = d.copy()
        d[var + "_cal"] = d[ref] + b * (d[var] - d[ref])
        d["po_" + var + "_cal"] = d["po_" + var]
        out.append(d)
    return out, pd.Series(bs)


def add_external(table, ext, name="external"):
    """Add a published projection (DataFrame indexed by team with columns pts, po) to a backtest table as variant
    `name` (and po_<name>); teams it lacks get NaN and drop out of summarize. Playoff odds in [0, 1] or %."""
    t = table.copy()
    e = ext.reindex(t.index)
    po = e.po.astype(float)
    po = po / 100 if po.max() > 1 else po
    t[name], t["po_" + name] = e.pts.astype(float).values, po.clip(1e-3, 1 - 1e-3).values
    return t
