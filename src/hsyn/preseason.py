"""Preseason projections from opening-night rosters.

At puck drop of season S:
  ratings      forecast to S from seasons < S only (project.inputs_origin(S));
  before       each team's coach deployment at the end of S-1 (last 15 games), with those ratings, anchored on the
               strengths measured on its shifts -- the 'nothing changed' state ('static');
  after        the regular roster: skaters who play for the team in its first 10 games (trimmed to 12F / 6D by
               usage); goalies whose first team of S is this one (within its first 20 games), with start shares
               from _goalie_shares (GOALIE_SHARES: last season's starts + 5, or rank by rating); redeployed in coach
               mode and anchored:
               s_obs + s(after) - s(before).
Then Monte Carlo seasons from 0 points, scored against the final standings (backtest).
"""
import numpy as np
import pandas as pd

from . import deploy
from .meta import season_scores
from .project import BlockModel, TeamModel, playoff_probs, simulate, team_blocks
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


def preseason_models(S, inp, s, pos, limits=None, n_games=10, n_recent=40, lineup0="usage", verbose=False):
    """Models of season S at puck drop: 'static' (end of S-1, ratings of S) and 'roster' (opening-night rosters,
    coach redeployment, anchored). lineup0: lineup of the end-of-season deployment the redeployment starts from
    (deploy.from_recent: 'usage' = the most-used units of the last n_recent games, default; 'last' = last game
    of S-1, unrepresentative at season's end: it exaggerated predicted changes, preseason backtests).
    Returns dict(static, roster, moves = {team: dict(out, in)}, deployments)."""
    ren = {o: n for n, o in RELOCATED.items()}
    played = season_scores(S - 1)
    if set(RELOCATED) & set(season_scores(S).home):              # relocated team: its predecessor's games
        played = played.assign(home=played.home.replace(ren), away=played.away.replace(ren))
    base = TeamModel(S - 1, inp, played, s, n_recent)
    use = deploy.usage(base, pos)
    br = deploy.with_replacement(base, use)
    ros = opening_rosters(S, n_games)
    gs = starts(S - 1)
    m, moves, deps, ctx, sts = base, {}, {}, {}, {}
    for T in sorted(ros):
        if T not in base.teams:
            continue
        coach0 = deploy.from_recent(base, T, pos, lineup=lineup0)
        before = deploy.redeploy(base, T, pos, use=use, before=coach0, limits=limits)
        prev = set(use.index[use.team == T])
        dressed = _regulars(ros[T]["skaters"], pos, use, ros[T].get("gp", {}))   # most games in the first n_games
        st, after, out, inc = _after(base, br, use, pos, T, coach0, before, prev, dressed, ros[T]["goalies"], gs,
                                     limits)
        sts[T] = st
        moves[T] = dict(out=out, **{"in": inc})
        deps[T] = (before, after)
        ctx[T] = dict(coach0=coach0, before=before, prev=prev)
        if verbose:
            print(f"{T}: {len(out)} out, {len(inc)} in")
    off = league_offsets(base, sts) if ANCHOR == "league" else {}
    for T, st in sts.items():
        m = deploy.with_deployment(m, None, apply_offsets(st, off), team=T)
    return dict(static=base, roster=m, moves=moves, deployments=deps, ctx=ctx, use=use, br=br, gs=gs, offsets=off)


ANCHOR = "team"    # "team": s_obs + s(after) - s(before) per team; "league": s(after) minus a league-wide offset
DEPLOY_LAM, DEPLOY_ALPHA = 1.0, 0.0  # deploy.compress of the before / after coach deployments (1, 0: unchanged)
GOALIE_SHARES = "starts"           # "starts": last season's starts + 5 (any team); "rank": RANK_SPLIT by model rating
RANK_SPLIT = (0.62, 0.30, 0.08)    # starter / backup / third goalie


def _goalie_shares(goalies, gs, gam, mode=None):
    """Start shares of a team's goalies. 'starts': proportional to last season's starts (any team) + 5.
    'rank': the coach starts his best-rated goalie (ratings from seasons < S), shares RANK_SPLIT by rank."""
    mode = mode or GOALIE_SHARES
    g = list(goalies)
    if mode == "rank":
        g = sorted(g, key=lambda x: -float(gam.get(x, 0.0)))
        w = dict(zip(g, RANK_SPLIT[:len(g)] + (0.0,) * max(0, len(g) - len(RANK_SPLIT))))
    else:
        w = {x: gs.get(x, 0) + 5.0 for x in g}
    tot = sum(w.values())
    return {x: v / tot for x, v in w.items() if v > 0}


def _after(base, br, use, pos, T, coach0, before, prev, dressed, goalies, gs, limits):
    """Anchored strengths of team T with skaters `dressed` and goalies `goalies` (start shares: _goalie_shares),
    redeployed in coach mode from its end-of-season deployment. -> (strengths, deployment, out, in)."""
    g_now, g_before = set(goalies), set(before.goalies)
    out = sorted((prev - set(dressed)) | (g_before - g_now))
    inc = sorted((set(dressed) - prev) | (g_now - g_before))
    after = deploy.redeploy(base, T, pos, out=out, inc=inc, dressed=set(dressed), use=use, before=coach0,
                            limits=limits)
    if g_now:
        after.goalies = _goalie_shares(g_now, gs, base.inp["gam"])
    if ANCHOR == "league":
        sa = deploy.strengths(br, deploy.compress(after, DEPLOY_LAM, DEPLOY_ALPHA))
        st = {k: v for k, v in sa.items() if getattr(base, k, None) is not None and np.isfinite(v)}
    else:
        st = deploy.anchored(base, br, deploy.compress(after, DEPLOY_LAM, DEPLOY_ALPHA),
                             deploy.compress(before, DEPLOY_LAM, DEPLOY_ALPHA), team=T)
    return st, after, out, inc


_ADD = ("O5", "D5", "OP", "DP")                  # log-scale strengths (the others are ratios)


def league_offsets(base, sts):
    """ANCHOR = 'league': mean gap, over teams, between the unanchored coach strengths `sts` = {team: strengths}
    and the measured ones of `base` (difference for O5 / D5 / OP / DP, log ratio for F / G / PD / PT). The coach
    deployment's structural biases (idealized lines, PP / PK coverage) are league-wide: removed by these offsets."""
    off = {}
    for k in COMPONENTS:
        obs = getattr(base, k, None)
        d = [(v[k] - obs[T]) if k in _ADD else np.log(v[k] / obs[T]) for T, v in sts.items()
             if obs is not None and k in v and T in obs.index and np.isfinite(v[k]) and (k in _ADD or v[k] > 0)]
        if d:
            off[k] = float(np.mean(d))
    return off


def apply_offsets(st, off):
    return {k: (v - off[k] if k in _ADD else v * np.exp(-off[k])) if k in off else v for k, v in st.items()}


COMPONENTS = ("O5", "D5", "OP", "DP", "F", "G", "PD", "PT")


def components(mods, teams=None, lam=None, alpha=0.0, anchor=True):
    """Predicted change of expected GD per game (vs the league-average team, neutral ice) from 'static' to
    'roster', one strength component at a time (the others at their static value), and the total.
    lam given: the roster strengths are recomputed from mods' (before, after) deployments compressed by
    deploy.compress(lam, alpha) (fast screening of the compression, no new models).
    anchor=False: roster strengths = the after deployment's own strengths, s(after), instead of
    s_obs + s(after) - s(before) (no coach reconstruction of the end-of-season deployment).
    -> DataFrame team x (d_O5, ..., d_PT, d_tot)."""
    from .deploy import _gd
    base, ros = mods["static"], mods["roster"]
    rows = {}
    for T in (teams or sorted(mods["moves"])):
        st0 = {k: getattr(base, k)[T] for k in COMPONENTS if getattr(base, k, None) is not None}
        if not anchor:
            after = mods["deployments"][T][1]
            sa = deploy.strengths(mods["br"], deploy.compress(after, 1.0 if lam is None else lam, alpha))
            st1 = {**st0, **{k: v for k, v in sa.items() if k in st0 and np.isfinite(v)}}
        elif lam is not None:
            before, after = mods["deployments"][T]
            st1 = {**st0, **deploy.anchored(base, mods["br"], deploy.compress(after, lam, alpha),
                                             deploy.compress(before, lam, alpha), team=T)}
        else:
            st1 = {k: getattr(ros, k)[T] for k in COMPONENTS if getattr(ros, k, None) is not None}
        g0 = _gd(base, st0, T)
        r = {f"d_{k}": _gd(base, {**st0, k: st1[k]}, T) - g0 for k in st1}
        r["d_tot"] = _gd(base, st1, T) - g0
        rows[T] = r
    return pd.DataFrame(rows).T


def recent_games(S, k=3):
    """Games dressed over seasons S-k .. S-1 (volume behind the forecast for S): Series by player ID."""
    from .meta import games_played
    out = pd.Series(dtype=float)
    for y in range(S - k, S):
        out = out.add(games_played(y), fill_value=0)
    return out


def volume_shrink(eff, n, n0, pos, low=40):
    """Shrink forecast ratings by volume: f' = c + n / (n + n0) (f - c), n = games behind the forecast
    (recent_games), c = mean forecast of low-volume players (n < low) of the same position (F / D) and side.
    n0 = 0: unchanged. Players without games get n = 0 (rookies keep the prior mean's spread shrunk to c)."""
    if n0 <= 0:
        return eff
    out = eff.copy()
    nn = n.reindex(eff.index).fillna(0.0)
    kap = nn / (nn + n0)
    P = pd.Series([pos.get(int(i), "F") for i in eff.index], index=eff.index)
    for side in ("off", "dfn"):
        for p_ in ("F", "D"):
            m = (P == p_)
            lowm = m & (nn < low)
            c = eff.loc[lowm, side].mean() if lowm.any() else 0.0
            out.loc[m, side] = c + kap[m] * (eff.loc[m, side] - c)
    return out


def _regulars(cands, pos, use, games=None, nF=12, nD=6):
    """12 F / 6 D among `cands`: most games (if given), then most usage."""
    games = games or {}
    out = set()
    for P_, n_ in (("F", nF), ("D", nD)):
        c = sorted((i for i in cands if pos.get(i) == P_), key=lambda i: (-games.get(i, 0), -use["all"].get(i, 0.0)))
        out |= set(c[:n_])
    return out


def oracle_block_rosters(S, fut, n_blocks=4):
    """Real availability by block: for each team and block of its games of S, the skaters (with their games in the
    block) and goalies who played for it, among players whose first team of S is this one (mid-season arrivals by
    trade excluded). -> {team: [dict(skaters={id: games}, goalies=set), ...]}."""
    blocks = team_blocks(fut, n_blocks)
    st, sc = read_stints(S), season_scores(S)
    first_team = {}
    rows = []
    for col, side, g_ in (("H", "home", False), ("A", "away", False), ("HG", "home", True), ("AG", "away", True)):
        e = st[["game", col]].explode(col).dropna().drop_duplicates()
        e["team"] = sc[side].reindex(e.game).values
        e["goalie"] = g_
        rows.append(e.rename(columns={col: "p"}))
    e = pd.concat(rows).astype({"p": np.int64}).sort_values("game")
    for p, g, T in zip(e.p, e.game, e.team):
        first_team.setdefault(int(p), T)
    e = e[[first_team[int(p)] == T for p, T in zip(e.p, e.team)]]
    out = {}
    for T, d in e.groupby("team"):
        bl = blocks.get(T, {})
        res = [dict(skaters={}, goalies=set()) for _ in range(n_blocks)]
        for p, g, gl in zip(d.p, d.game, d.goalie):
            b = bl.get(g)
            if b is None:
                continue
            if gl:
                res[b]["goalies"].add(int(p))
            else:
                res[b]["skaters"][int(p)] = res[b]["skaters"].get(int(p), 0) + 1
        out[T] = res
    return out


def missed_block_rosters(rosters, missed, n_games=82, n_blocks=4):
    """Block rosters for a forecast: `rosters` = {team: dict(skaters=set, goalies=list)} (e.g. the active roster),
    `missed` = {team: {player: expected games missed from the start of the season}}. A player is absent from a
    block if he misses more than half of it. -> same structure as oracle_block_rosters."""
    L_ = n_games / n_blocks
    out = {}
    for T, r in rosters.items():
        mT = (missed or {}).get(T, {})
        res = []
        for b in range(n_blocks):
            mid = (b + 0.5) * L_
            ok = lambda i: mT.get(i, 0) <= mid
            res.append(dict(skaters={i: 1 for i in r["skaters"] if ok(i)},
                            goalies={g_ for g_ in r["goalies"] if ok(g_)}))
        out[T] = res
    return out


def block_model(mods, block_rosters, fut, pos, limits=None, n_blocks=4):
    """BlockModel from preseason_models' output and block rosters: per team and block, the regulars (12F / 6D by
    games in the block, then usage) and goalies redeployed and anchored like 'roster'."""
    base, use, br, gs = mods["static"], mods["use"], mods["br"], mods["gs"]
    blocks = team_blocks(fut, n_blocks)
    gb, bst = {}, {}
    for T, c in mods["ctx"].items():
        if T not in block_rosters:
            continue
        sts = []
        for r in block_rosters[T]:
            dressed = _regulars(r["skaters"], pos, use, r["skaters"])
            goalies = r["goalies"] or set(c["before"].goalies)
            sts.append(apply_offsets(_after(base, br, use, pos, T, c["coach0"], c["before"], c["prev"], dressed,
                                            goalies, gs, limits)[0], mods.get("offsets", {})))
        gb[T], bst[T] = blocks.get(T, {}), sts
    return BlockModel(base, gb, bst)


def _zero_standings(final):
    return final[["div", "conf"]].assign(pts=0, gp=0, otl=0, gf=0, ga=0)


def backtest(S, inp, s, pos, final, sched, tau, limits=None, n_games=10, NS=10_000, seed=0, prev=None,
             n0_prev=0.5, n_recent=40, oracle_blocks=None):
    """Preseason projection of season S scored against the final standings.

    final: final standings of S (pts, div, conf, clinch), sched: S's schedule (home, away), tau: OT rate (e.g. the
    previous season's), prev: previous season's final standings (pts, gp) for the naive baseline 'prev_reg'
    (points per game regressed halfway to the mean: weight n0_prev on the league mean).
    oracle_blocks: also 'roster_oracle', with the real availability of every player by block of the season
    (validation of the valuation of roster changes, given who actually played; not a forecast).
    Returns dict(table, metrics, models) with variants static / roster / prev_reg (/ roster_oracle)."""
    mods = preseason_models(S, inp, s, pos, limits, n_games, n_recent=n_recent)
    st0 = _zero_standings(final)
    n_g = sched.home.value_counts().add(sched.away.value_counts(), fill_value=0).reindex(st0.index)
    cands = {k: simulate(st0, sched, mods[k], NS, seed, tau=tau) for k in ("static", "roster")}
    if oracle_blocks:                                            # real availability by block (validation only)
        bm = block_model(mods, oracle_block_rosters(S, sched, oracle_blocks), sched, pos, limits, oracle_blocks)
        cands["roster_oracle"] = simulate(st0, sched, bm, NS, seed, tau=tau)
        mods["roster_oracle"] = bm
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
        has = np.isfinite(v).any(0)                               # expansion team in prev_reg: all NaN
        mu = np.full(v.shape[1], np.nan)
        mu[has] = np.nanmean(v[:, has], 0)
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


# ----------------------------------------------------------------------------- forecasts with expected absences

def fetch_rosters(teams, season=None):
    """Rosters from the NHL API (/roster/{team}/current, or /roster/{team}/{season}{season+1}):
    {team: dict(skaters=set of IDs, goalies=list of IDs)}. The active roster: signed players assigned to the team."""
    import requests
    from .project import API
    out = {}
    for T in teams:
        tag = "current" if season is None else f"{season}{season + 1}"
        js = requests.get(f"{API}/roster/{T}/{tag}", timeout=20).json()
        sk = {int(p["id"]) for grp in ("forwards", "defensemen") for p in js.get(grp, [])}
        out[T] = dict(skaters=sk, goalies=[int(p["id"]) for p in js.get("goalies", [])])
    return out


def resolve_missed(missed, names):
    """{team: {player name or ID: games}} -> {team: {ID: games}} (names matched case-insensitively to `names`)."""
    low = {}
    for i, n in names.items():
        low.setdefault(str(n).lower(), []).append(int(i))
    out = {}
    for T, d in (missed or {}).items():
        for p, g in d.items():
            if isinstance(p, str):
                ids = low.get(p.lower(), [])
                if len(ids) != 1:
                    raise ValueError(f"{p!r}: {'unknown' if not ids else 'ambiguous'} name -- give the player ID")
                p = ids[0]
            out.setdefault(T, {})[int(p)] = float(g)
    return out


def absence_segments(fut, T, missed_T):
    """Exact segments of team T's games in `fut` (by date if given, else by game ID): cut at each return from
    absence. Player i (missed_T[i] = games missed from the first game of fut) is absent from the team's games
    0 .. missed_T[i]-1. -> ({game: segment}, [set of absent players per segment])."""
    f = fut.sort_values("date") if "date" in fut else fut.sort_index()
    gs = list(f.index[(f.home == T) | (f.away == T)])
    cuts = sorted({int(round(v)) for v in missed_T.values() if 0 < round(v) < len(gs)})
    bounds = [0] + cuts
    seg = {g: max(j for j, c in enumerate(bounds) if k >= c) for k, g in enumerate(gs)}
    absent = [{i for i, v in missed_T.items() if round(v) > c} for c in bounds]
    return seg, absent


def block_forecast(base, pos, fut, st0, rosters, missed=None, limits=None, NS=10_000, seed=0, tau=None, gs=None,
                   use=None, lineup0="last"):
    """Projection with strengths that change at each return from absence, exactly per game: for each team, its
    games of `fut` are cut where an absent player returns (absence_segments); in each segment the players of
    `rosters` not absent are dressed 12F / 6D by usage, redeployed in coach mode from the team's recent deployment
    in `base` and anchored on its measured strength. One redeployment per segment: a team with no absence has one.
    lineup0: starting lineup of the recent deployment ('last' in season, 'usage' from the previous season's end).
    -> dict(table (exp_pts, p10, p90, playoff), pts, model)."""
    use = deploy.usage(base, pos) if use is None else use
    br = deploy.with_replacement(base, use)
    gs = {} if gs is None else gs
    missed = missed or {}
    gb, bst = {}, {}
    for T, r in rosters.items():
        if T not in base.teams:
            continue
        coach0 = deploy.from_recent(base, T, pos, lineup=lineup0)
        before = deploy.redeploy(base, T, pos, use=use, before=coach0, limits=limits)
        prev = set(use.index[use.team == T])
        seg, absent = absence_segments(fut, T, missed.get(T, {}))
        sts = []
        for ab in absent:
            dressed = _regulars(set(r["skaters"]) - ab, pos, use)
            goalies = (set(r["goalies"]) - ab) or set(before.goalies)
            sts.append(_after(base, br, use, pos, T, coach0, before, prev, dressed, goalies, gs, limits)[0])
        gb[T], bst[T] = seg, sts
    if ANCHOR == "league":                                       # offsets from each team's first segment
        off = league_offsets(base, {T: v[0] for T, v in bst.items() if v})
        bst = {T: [apply_offsets(x, off) for x in v] for T, v in bst.items()}
    bm = BlockModel(base, gb, bst)
    pts = simulate(st0, fut, bm, NS, seed, tau=tau)
    tab = st0[[c for c in ("pts", "gp", "div", "conf") if c in st0]].assign(
        exp_pts=pts.mean(0), p10=np.percentile(pts, 10, axis=0), p90=np.percentile(pts, 90, axis=0),
        playoff=playoff_probs(pts, st0))
    return dict(table=tab.sort_values("exp_pts", ascending=False), pts=pts, model=bm)


def forecast_season(S, inp, s, pos, names, rosters=None, missed=None, limits=None, NS=10_000, seed=0,
                    n_recent=40, sched=None, st0=None, tau=None):
    """Forecast of season S from puck drop: last season's teams (end of S-1, ratings forecast to S = inp, e.g.
    project.inputs_origin(S)), the rosters of S (default: fetch_rosters, the NHL API's current rosters) and expected
    absences `missed` = {team: {player name or ID: games missed from the start}}.
    sched: S's schedule (default project.schedule(S)); st0: zero standings with div / conf (default: from the
    previous season's final standings); tau: OT rate (default: the previous season's)."""
    from .project import ot_rate, schedule, standings
    ren = {o: n for n, o in RELOCATED.items()}
    sched = schedule(S)[["home", "away", "date"]] if sched is None else sched
    played = season_scores(S - 1)
    if set(RELOCATED) & set(sched.home):
        played = played.assign(home=played.home.replace(ren), away=played.away.replace(ren))
    base = TeamModel(S - 1, inp, played, s, n_recent)
    if st0 is None or tau is None:
        prev = standings(schedule(S - 1).date.max()).rename(index=ren)
        st0 = _zero_standings(prev) if st0 is None else st0
        tau = ot_rate(prev) if tau is None else tau
    rosters = fetch_rosters(sorted(set(sched.home))) if rosters is None else rosters
    return block_forecast(base, pos, sched, st0, rosters, resolve_missed(missed, names), limits, NS, seed,
                          tau, gs=starts(S - 1), lineup0="usage")


def forecast_rest(base, pos, names, st0, fut, missed=None, limits=None, NS=10_000, seed=0, tau=None,
                  gs=None):
    """Rest of the current season with expected absences: base = the current TeamModel (e.g. from
    project.inputs_final / inputs_inseason and the games played), st0 = current standings, fut = remaining games
    (indexed by game), missed = {team: {player name or ID: games missed from now}}. Rosters = each team's available
    players (recent lineup and press box)."""
    use = deploy.usage(base, pos)
    rosters = {}
    for T in base.teams:
        pool = set(use.index[use.team == T]) & deploy.recent_skaters(base, T, 5)
        rosters[T] = dict(skaters=pool | set(deploy.from_recent(base, T, pos).skaters()),
                          goalies=list(base.starts.loc[T].index) if T in base.starts.index.get_level_values(0) else [])
    return block_forecast(base, pos, fut, st0, rosters, resolve_missed(missed, names), limits, NS, seed,
                          tau, gs=gs, use=use)
