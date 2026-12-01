"""Past in-season roster moves and the validation of trade predictions.

Moves are inferred from the data (no transactions feed): for every player, consecutive entries of HIS OWN game
log (skaters and goalies) with different teams in the same season. The move happened in the window
(last game with the old team, first game with the new one]. Moves between the same two teams whose windows
overlap are grouped into one trade; a move with no counterpart (waiver claim, three-team trade, ...) is a
one-way event.

Validation: for each event and team, at the cutoff c = (first game of a moved player with his new team) - 1,
  status quo   model with the inputs fitted up to c (refits on a grid of cutoffs, latest one <= c is used) and
               the team's deployment of its last 15 games <= c;
  coach        trade.roster_trade(mode='coach'),  optimal   trade.roster_trade(mode='optimal').
On the team's next n_post games, predicted change of its expected GD per game (trade model - status quo, same
opponents and venues) vs observed residual (observed goal / xG differential - status-quo expectation).
"""
import time

import numpy as np
import pandas as pd

from . import deploy, trade
from .config import FIRST_SEASON
from .meta import season_scores
from .rows import read_stints


# ----------------------------------------------------------------------------- moves

def _game_log(years):
    """(player, game, team, season, goalie) for every skater and goalie of every game."""
    out = []
    for y in years:
        st = read_stints(y)
        sc = season_scores(y)
        for col, k, g in (("H", 0, False), ("A", 1, False), ("HG", 0, True), ("AG", 1, True)):
            e = st[["game", col]].rename(columns={col: "player"}).explode("player").dropna().drop_duplicates()
            e = e[e.game.isin(sc.index)].astype({"player": np.int64})
            e["team"] = (sc.home if k == 0 else sc.away).reindex(e.game).values
            out.append(e.assign(season=y, goalie=g))
    return pd.concat(out, ignore_index=True).drop_duplicates(["player", "game"]).sort_values(["player", "game"])


def detect_moves(years, pos=None):
    """In-season team changes: player, season, frm, to, last_frm (his last game with frm), first_to (first with
    to), n_frm / n_to (his games with each team that season), pos."""
    a = _game_log(years)
    rows = []
    for (p_, S), d in a.groupby(["player", "season"]):
        t, g = d.team.values, d.game.values
        ch = np.where(t[1:] != t[:-1])[0]
        for i in ch:
            rows.append(dict(player=p_, season=S, frm=t[i], to=t[i + 1], last_frm=g[i], first_to=g[i + 1],
                             n_frm=int((t == t[i]).sum()), n_to=int((t == t[i + 1]).sum()),
                             pos=("G" if d.goalie.values[i] else (pos or {}).get(int(p_)))))
    return pd.DataFrame(rows)


def group_events(moves):
    """Group moves into events: same season, same (unordered) team pair, overlapping windows (last_frm, first_to].
    Returns one row per event: season, teams, moves {team: dict(out, in)}, cutoff c = min(first_to) - 1 (a game
    ID: every game <= c precedes all the moves)."""
    ev = []
    for (S, pair), d in moves.assign(pair=[tuple(sorted((a, b))) for a, b in zip(moves.frm, moves.to)]) \
            .groupby(["season", "pair"]):
        d = d.sort_values("first_to")
        groups, cur, lo, hi = [], [], -np.inf, np.inf
        for _, m in d.iterrows():                         # join while the window intersection is non-empty
            nlo, nhi = max(lo, m.last_frm), min(hi, m.first_to)
            if cur and nlo >= nhi:
                groups.append(cur)
                cur, nlo, nhi = [], m.last_frm, m.first_to
            cur.append(m)
            lo, hi = nlo, nhi
        groups.append(cur)
        for gr in groups:
            mv = {}
            for m in gr:
                mv.setdefault(m.frm, dict(out=[], **{"in": []}))["out"].append(int(m.player))
                mv.setdefault(m.to, dict(out=[], **{"in": []}))["in"].append(int(m.player))
            ev.append(dict(season=S, teams=pair, moves=mv, cutoff=int(min(m.first_to for m in gr)) - 1,
                           n_players=len(gr), two_way=len({m.frm for m in gr}) == 2))
    return pd.DataFrame(ev).sort_values(["season", "cutoff"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- validation

def _fit_grid(S, n=6):
    """Cutoffs (game IDs) of the refits: quantiles 1/(n+1) ... n/(n+1) of season S's games."""
    g = np.sort(season_scores(S).index.values)
    return [int(g[int(len(g) * q) - 1]) for q in np.arange(1, n + 1) / (n + 1)]


def _xg_diff(S):
    """All-situation xG of every game: Series of (home xG - away xG) by game."""
    st = read_stints(S)
    x = st.groupby("game")[["xgH", "xgA"]].sum()
    return x.xgH - x.xgA


def validate(seasons, pos, s, info=None, limits=None, chemistry=False, n_post=30, n_min=10, modes=("coach",),
             n_grid=6, n_restarts=1, events=None, cache_tag=None, verbose=True, min_played=15):
    """Predicted vs observed effect of past in-season moves on each involved team.

    Returns one row per (event, team): season, team, cutoff, the players out / in, n_post games used, pred_<mode>
    (predicted change of expected GD per game), obs_g / obs_x (observed goal / xG differential per game minus the
    status-quo expectation on the same games), exp0 (status-quo expected GD per game on those games)."""
    from .cache import memo
    from .project import TeamModel, inputs_inseason
    out = []
    for S in seasons:
        ev = group_events(detect_moves([S], pos)) if events is None else events[events.season == S]
        grid = _fit_grid(S, n_grid)
        sc = season_scores(S).sort_index()
        xg = _xg_diff(S)
        years = list(range(FIRST_SEASON, S + 1))
        for _, e in ev.iterrows():
            c = e.cutoff
            fits = [u for u in grid if u <= c]
            if not fits:
                continue
            u = fits[-1]
            t0 = time.time()
            fn = lambda: inputs_inseason(S, s, u, chemistry=chemistry, pos=pos, info=info)
            inp = fn() if cache_tag is None else memo(f"hist_inp_{cache_tag}_{S}_{u}_{int(chemistry)}", fn)
            played = sc[sc.index <= c]
            if min(((played.home == t) | (played.away == t)).sum() for t in e.moves) < min_played:
                continue
            base = TeamModel(S, inp, played, s)
            use = deploy.usage(base, pos)
            models = {}
            for mode in modes:
                try:
                    models[mode] = trade.roster_trade(base, e.moves, pos, use=use, limits=limits, mode=mode,
                                                      n_restarts=n_restarts)["model"]
                except Exception as err:                       # unusual roster (e.g. goalie-only, no data)
                    if verbose:
                        print(f"  skip {S} {e.teams} {mode}: {err}")
            if not models:
                continue
            for T, mv in e.moves.items():
                post = sc[(sc.index > c) & ((sc.home == T) | (sc.away == T))].head(n_post)
                if len(post) < n_min:
                    continue
                sgn = np.where(post.home == T, 1.0, -1.0)
                def gd(m):
                    lam = np.array([m.lam(h, a) for h, a in zip(post.home, post.away)])
                    return sgn * (lam[:, 0] - lam[:, 1])
                g0 = gd(base)
                obs_g = sgn * (post.hs - post.as_).values
                obs_x = sgn * xg.reindex(post.index).values
                row = dict(season=S, team=T, cutoff=c, fit_cutoff=u, out=mv["out"], **{"in": mv["in"]},
                           n_post=len(post), post_end=int(post.index.max()), exp0=g0.mean(), obs_g=np.mean(obs_g - g0), obs_x=np.nanmean(obs_x - g0))
                for mode, m in models.items():
                    row["pred_" + mode] = float(np.mean(gd(m) - g0))
                out.append(row)
            if verbose:
                print(f"{S} {'/'.join(e.teams)} c={c}: {e.n_players} players ({time.time() - t0:.0f}s)", flush=True)
    v = pd.DataFrame(out)
    if len(v):                                                # another move of the same team inside the window
        v = v.sort_values(["season", "team", "cutoff"]).reset_index(drop=True)
        nxt = v.groupby(["season", "team"]).cutoff.shift(-1)
        prv_end = v.groupby(["season", "team"]).post_end.shift(1)
        v["overlap"] = (nxt <= v.post_end).fillna(False) | (prv_end > v.cutoff).fillna(False)
    return v


def event_table(ev, names):
    """Readable list of events: season, cutoff, teams, who went where."""
    nm = lambda ids: ", ".join(names.get(int(i), str(i)) for i in ids)
    rows = []
    for _, e in ev.iterrows():
        for T, mv in e.moves.items():
            rows.append(dict(season=e.season, cutoff=e.cutoff, teams="/".join(e.teams), team=T,
                             out=nm(mv["out"]), **{"in": nm(mv["in"])}, two_way=e.two_way))
    return pd.DataFrame(rows)


def summarize(v, target="obs_x", modes=("coach",), drop_overlap=True):
    """Slope of the observed residual on each predicted change (OLS through the means, weights n_post) and the
    weighted mean squared error of each prediction vs status quo (pred = 0), with paired standard errors."""
    import statsmodels.api as sm
    if drop_overlap and "overlap" in v:
        v = v[~v.overlap]
    w = v.n_post.values.astype(float)
    y = v[target].values - np.average(v[target].values, weights=w)       # level residual (intercept) removed
    res = {}
    for mode in modes:
        x = v["pred_" + mode].values
        fit = sm.WLS(v[target].values, sm.add_constant(x), weights=w).fit(cov_type="HC1")
        l0, l1 = (y - 0.0) ** 2, (y - x) ** 2
        d = l1 - l0
        res[mode] = dict(slope=fit.params[1], slope_se=fit.bse[1], sd_pred=np.sqrt(np.cov(x, aweights=w)),
                         d_mse=np.average(d, weights=w), d_mse_se=np.sqrt(np.cov(d, aweights=w) / len(d)), n=len(v))
    return pd.DataFrame(res).T
