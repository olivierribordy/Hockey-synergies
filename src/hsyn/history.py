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
from . import config
from .config import prior_tag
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
    ev = pd.DataFrame(ev).sort_values(["season", "cutoff"]).reset_index(drop=True)
    return _merge_simultaneous(ev)


def _merge_simultaneous(ev):
    """Events of the same season and cutoff sharing a team are one roster change (e.g. a three-team trade):
    merge them (union of the moves; a player passing through a team in between cancels out there)."""
    out = []
    for (S, c), d in ev.groupby(["season", "cutoff"], sort=False):
        groups = []                                           # connected components over shared teams
        for _, e in d.iterrows():
            T = set(e.moves)
            hit = [g for g in groups if g["T"] & T]
            new = dict(T=T, rows=[e])
            for g in hit:
                new["T"] |= g["T"]; new["rows"] += g["rows"]; groups.remove(g)
            groups.append(new)
        for g in groups:
            mv = {}
            for e in g["rows"]:
                for T, m in e.moves.items():
                    x = mv.setdefault(T, dict(out=[], **{"in": []}))
                    x["out"] += m["out"]; x["in"] += m["in"]
            for T, x in mv.items():
                both = set(x["out"]) & set(x["in"])
                x["out"] = [i for i in x["out"] if i not in both]; x["in"] = [i for i in x["in"] if i not in both]
            rows = g["rows"]
            out.append(dict(season=S, teams=tuple(sorted(mv)), moves=mv, cutoff=c,
                            n_players=sum(r.n_players for r in rows),
                            two_way=all(r.two_way for r in rows) and len(rows) == 1 or
                            all(len(x["out"]) and len(x["in"]) for x in mv.values())))
    return pd.DataFrame(out).sort_values(["season", "cutoff"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- validation

LOGIC = 3          # version of the redeployment logic, part of the per-event cache key

def _fit_grid(S, n=6):
    """Cutoffs (game IDs) of the refits: quantiles 1/(n+1) ... n/(n+1) of season S's games."""
    g = np.sort(season_scores(S).index.values)
    return [int(g[int(len(g) * q) - 1]) for q in np.arange(1, n + 1) / (n + 1)]


def _xg_diff(S):
    """All-situation xG of every game: Series of (home xG - away xG) by game."""
    st = read_stints(S)
    x = st.groupby("game")[["xgH", "xgA"]].sum()
    return x.xgH - x.xgA


def validate(seasons, pos, s, info=None, limits=None, chemistry=False, n_post=30, n_min=5, modes=("coach",),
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
        years = list(range(config.FIRST_SEASON, S + 1))
        for _, e in ev.iterrows():
            c = e.cutoff
            fits = [u for u in grid if u <= c]
            if not fits:
                continue
            u = fits[-1]
            t0 = time.time()

            def one_event(e=e, u=u, c=c):
                fn = lambda: inputs_inseason(S, s, u, chemistry=chemistry, pos=pos, info=info)
                inp = fn() if cache_tag is None else memo(f"hist_inp{prior_tag()}_{cache_tag}_{S}_{u}_{int(chemistry)}", fn)
                played = sc[sc.index <= c]
                if min(((played.home == t) | (played.away == t)).sum() for t in e.moves) < min_played:
                    return []
                base = TeamModel(S, inp, played, s)
                use = deploy.usage(base, pos)
                models = {}
                for mode in {m_.replace("_xg", "") for m_ in modes}:
                    try:
                        models[mode] = trade.roster_trade(base, e.moves, pos, use=use, limits=limits, mode=mode,
                                                          n_restarts=n_restarts)["model"]
                    except Exception as err:                   # unusual roster (e.g. no data for a player)
                        if verbose:
                            print(f"  skip {S} {e.teams} {mode}: {err}")
                for mode in [m_ for m_ in modes if m_.endswith("_xg") and m_[:-3] in models]:
                    m = models[mode[:-3]]                      # finishing and goaltending kept at status quo:
                    for T in e.moves:                          # the part of the change that xG can see
                        m = deploy.with_deployment(m, None, {"F": base.F[T], "G": base.G[T]}, team=T)
                    models[mode] = m
                models = {k: m for k, m in models.items() if k in modes}
                rows = []
                for T, mv in e.moves.items():
                    post = sc[(sc.index > c) & ((sc.home == T) | (sc.away == T))].head(n_post)
                    if len(post) < 1 or not models:
                        continue
                    sgn = np.where(post.home == T, 1.0, -1.0)

                    def gd(m):
                        lam = np.array([m.lam(h, a) for h, a in zip(post.home, post.away)])
                        return sgn * (lam[:, 0] - lam[:, 1])
                    row = dict(season=S, team=T, cutoff=c, fit_cutoff=u, out=mv["out"], **{"in": mv["in"]},
                               games=post.index.values, g0=gd(base), og=sgn * (post.hs - post.as_).values,
                               ox=sgn * xg.reindex(post.index).values)
                    for mode, m in models.items():
                        row["p_" + mode] = gd(m)
                    rows.append(row)
                return rows

            key = f"hist_ev{LOGIC}{'' if trade.ANCHOR == 'team' else '_' + trade.ANCHOR}{'_gate' if config.SYNERGY_GATE else ''}{prior_tag()}_{cache_tag}_{S}_{c}_{'_'.join(e.teams)}_{'_'.join(modes)}_{n_post}_{int(chemistry)}"
            out += one_event() if cache_tag is None else memo(key, one_event)
            if verbose:
                print(f"{S} {'/'.join(e.teams)} c={c}: {e.n_players} players ({time.time() - t0:.0f}s)", flush=True)
    return window(pd.DataFrame(out), n_min=n_min, modes=modes)


def window(v, n_min=5, modes=("coach",), truncate=True):
    """Per-row means over the observation window. With truncate, a team's window stops before its next move
    (cutoff of its next event), so the next move's effect is not observed; rows with < n_min games are dropped.
    Columns: n_post, exp0 (status-quo expected GD / game), obs_g / obs_x (observed - status quo), pred_<mode>."""
    if not len(v):
        return v
    v = v.sort_values(["season", "team", "cutoff"]).reset_index(drop=True)
    nxt = v.groupby(["season", "team"]).cutoff.shift(-1)
    keep = [np.ones(len(g), bool) if not truncate or np.isnan(n) else (g <= n) for g, n in zip(v.games, nxt)]
    v["n_post"] = [int(k.sum()) for k in keep]
    v["exp0"] = [g0[k].mean() if k.any() else np.nan for g0, k in zip(v.g0, keep)]
    v["obs_g"] = [(o - g0)[k].mean() if k.any() else np.nan for o, g0, k in zip(v.og, v.g0, keep)]
    v["obs_x"] = [np.nanmean((o - g0)[k]) if k.any() else np.nan for o, g0, k in zip(v.ox, v.g0, keep)]
    for mode in modes:
        if "p_" + mode in v:
            v["pred_" + mode] = [(p - g0)[k].mean() if k.any() else np.nan for p, g0, k in zip(v["p_" + mode], v.g0, keep)]
    return v[v.n_post >= n_min].reset_index(drop=True)


def event_table(ev, names):
    """Readable list of events: season, cutoff, teams, who went where."""
    nm = lambda ids: ", ".join(names.get(int(i), str(i)) for i in ids)
    rows = []
    for _, e in ev.iterrows():
        for T, mv in e.moves.items():
            rows.append(dict(season=e.season, cutoff=e.cutoff, teams="/".join(e.teams), team=T,
                             out=nm(mv["out"]), **{"in": nm(mv["in"])}, two_way=e.two_way))
    return pd.DataFrame(rows)


def summarize(v, target="obs_x", modes=("coach",)):
    """Slope of the observed residual on each predicted change (OLS through the means, weights n_post) and the
    weighted mean squared error of each prediction vs status quo (pred = 0), with paired standard errors."""
    import statsmodels.api as sm
    cols = [target] + ["pred_" + m for m in modes]
    bad = ~np.isfinite(v[cols].astype(float)).all(1)
    if bad.any():
        print(f"summarize: {int(bad.sum())} rows with non-finite predictions dropped "
              f"({', '.join(sorted(set(v.loc[bad, 'team'])))})")
        v = v[~bad]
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


def explain(ev_row, pos, s, names, info=None, limits=None, chemistry=False, cache_tag=None, n_grid=6, mode="coach"):
    """Rebuild one event at its cutoff and show where the predicted change comes from: per team the change of each
    strength component, who is dressed / scratched before and after, and the deployments (describe tables)."""
    from .cache import memo
    from .project import TeamModel, inputs_inseason
    S, c = ev_row.season, ev_row.cutoff
    u = [x for x in _fit_grid(S, n_grid) if x <= c][-1]
    fn = lambda: inputs_inseason(S, s, u, chemistry=chemistry, pos=pos, info=info)
    inp = fn() if cache_tag is None else memo(f"hist_inp{prior_tag()}_{cache_tag}_{S}_{u}_{int(chemistry)}", fn)
    sc = season_scores(S)
    base = TeamModel(S, inp, sc[sc.index <= c], s)
    use = deploy.usage(base, pos)
    res = trade.roster_trade(base, ev_row.moves, pos, use=use, limits=limits, mode=mode)
    nm = lambda ids: sorted(names.get(int(i), str(i)) for i in ids)
    out = {}
    for T, (b, a) in res["deployments"].items():
        sb, sa = set(b.skaters()), set(a.skaters())
        out[T] = dict(scratched=nm(sb - sa - set(ev_row.moves[T]["out"])),
                      dressed_from_press_box=nm(sa - sb - set(ev_row.moves[T]["in"])),
                      before=b.describe(names), after=a.describe(names))
    return res["teams"], out
