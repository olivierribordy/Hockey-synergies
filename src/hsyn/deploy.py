"""Deployment model: from a team's lineup to its strengths.

A deployment is a set of units with ice-time shares:
  5v5   4 forward lines (trios) x 3 defence pairs; unit (l, k) plays a share t_l t_k of 5v5 time
        (lines and pairs change independently),
  PP    power-play units (usually 2) with shares,  PK  penalty-kill units with shares,
  G     goalies with shares of starts.
Team strengths are computed with the same formulas as TeamModel, but over these units instead of the
observed stints, and placed on the league scale of a factual TeamModel `base` (same centring and calibration):
  O5 = log sum_{l,k} t_l t_k exp(sum_{i in (l,k)} o_i + f_{lk}),   D5 = -log sum t_l t_k exp(-sum d_i),
  OP / DP likewise over PP / PK units with the total PP / PK effects, F = mean e^phi weighted by 5v5 TOI x shot
  rate, G = mean e^-gamma over starts, penalties = sum over players of TOI x rate.
"""
import copy
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .fm import gated_synergy, synergy
from .rapm import player_part
from .rows import read_stints
from . import meta


@dataclass
class Deployment:
    team: str
    lines: list                 # 4 tuples of 3 forwards
    line_share: np.ndarray      # shares of 5v5 time, sum 1 (2 lines on ice at once is impossible: one per stint)
    pairs: list                 # 3 tuples of 2 defensemen
    pair_share: np.ndarray
    pp: list = field(default_factory=list)          # PP units (tuples of 4-5 skaters)
    pp_share: np.ndarray = None
    pk: list = field(default_factory=list)          # PK units (tuples of 3-4 skaters)
    pk_share: np.ndarray = None
    goalies: dict = field(default_factory=dict)     # goalie -> share of starts
    coverage: dict = field(default_factory=dict)    # coach mode: share of the observed time the units account for

    def units5(self):
        """5v5 units (line + pair) and their time shares."""
        U, w = [], []
        for l, tl in zip(self.lines, self.line_share):
            for p, tp in zip(self.pairs, self.pair_share):
                U.append(tuple(l) + tuple(p))
                w.append(tl * tp)
        return U, np.array(w)

    def toi5(self, T5):
        """5v5 minutes per game of every skater."""
        out = Counter()
        for l, tl in zip(self.lines, self.line_share):
            for i in l:
                out[i] += tl * T5
        for p, tp in zip(self.pairs, self.pair_share):
            for i in p:
                out[i] += tp * T5
        return pd.Series(out, dtype=float)

    def skaters(self):
        return sorted({i for l in self.lines for i in l} | {i for p in self.pairs for i in p})

    def describe(self, names):
        nm = lambda u: " - ".join(names.get(int(i), str(i)) for i in u)
        rows = [("line", k + 1, nm(l), s_) for k, (l, s_) in enumerate(zip(self.lines, self.line_share))]
        rows += [("pair", k + 1, nm(p), s_) for k, (p, s_) in enumerate(zip(self.pairs, self.pair_share))]
        rows += [("PP", k + 1, nm(p), s_) for k, (p, s_) in enumerate(zip(self.pp, self.pp_share))]
        rows += [("PK", k + 1, nm(p), s_) for k, (p, s_) in enumerate(zip(self.pk, self.pk_share))]
        rows += [("G", k + 1, names.get(int(g), str(g)), s_) for k, (g, s_) in enumerate(self.goalies.items())]
        return pd.DataFrame(rows, columns=["unit", "rank", "players", "share"])


# ----------------------------------------------------------------------------- coach mode (observed)

def _greedy_groups(counter, n_groups, size):
    """Pick up to n_groups disjoint groups of `size` players, most-used first."""
    used, out = set(), []
    for grp, _ in counter.most_common():
        if len(grp) == size and not (set(grp) & used):
            out.append(grp)
            used |= set(grp)
            if len(out) == n_groups:
                break
    return out, used


def last_lineup(base, team):
    """Skaters `team` dressed in its last recent game (5v5 stints)."""
    r = base.r
    at, dt = base._att_def(r)
    with_data = set(r.game.values[(at == team) | (dt == team)])      # a game rejected by the checks has no rows
    gl = max((g for g in base.recent.get(team, ()) if g in with_data), default=None)
    out = set()
    for col, side in (("off", at), ("dfn", dt)):
        for u in r[col].values[(side == team) & (r.game.values == gl)]:
            out |= {int(i) for i in u}
    return out


def from_recent(base, team, pos, lineup="last", n_pp=4, n_pk=4):
    """'Coach' deployment of `team` reconstructed from its recent games in the factual model `base`:
    the most-used trios / pairs / PP / PK units, with shares from the players' 5v5 time per game played.
    lineup  'usage' : the players of the most-used trios and pairs (the core, as if everyone were available);
            'last'  : the skaters dressed in the last game;
            iterable of player IDs: an imposed set of dressed skaters (e.g. after a trade).
    Units are built only from dressed players; incomplete lines / pairs are filled by recent TOI."""
    r, rp = base.r, base.rp
    at, dt = base._att_def(r)
    g = r.game.values
    rec = base._is_recent
    skaters, w = [], []
    for col, side in (("off", at), ("dfn", dt)):
        m = (side == team) & rec(side, g)
        skaters += list(r[col].values[m])
        w += list(r.dur.values[m])
    trios, pairs_c, toi, gpl = Counter(), Counter(), Counter(), {}
    games = []
    for col, side in (("off", at), ("dfn", dt)):
        games += list(g[(side == team) & rec(side, g)])
    for sk, gm in zip(skaters, games):
        for i in sk:
            gpl.setdefault(int(i), set()).add(gm)
    for sk, d in zip(skaters, w):
        F = tuple(sorted(int(i) for i in sk if pos.get(int(i)) == "F"))
        D = tuple(sorted(int(i) for i in sk if pos.get(int(i)) == "D"))
        if len(F) == 3:
            trios[F] += d
        if len(D) == 2:
            pairs_c[D] += d
        for i in sk:
            toi[int(i)] += d
    dressed = None if isinstance(lineup, str) and lineup == "usage" else \
        (last_lineup(base, team) if isinstance(lineup, str) and lineup == "last" else {int(i) for i in lineup})
    if dressed is not None:
        trios = Counter({k_: v for k_, v in trios.items() if set(k_) <= dressed})
        pairs_c = Counter({k_: v for k_, v in pairs_c.items() if set(k_) <= dressed})
        for i in dressed:                                    # imposed players with no recent time with the team
            toi.setdefault(i, 0.0)
    lines, usedF = _greedy_groups(trios, 4, 3)
    pairs, usedD = _greedy_groups(pairs_c, 3, 2)
    # fill incomplete lines / pairs with the most-used remaining players
    ok = (lambda i: True) if dressed is None else (lambda i: i in dressed)
    restF = [i for i, _ in toi.most_common() if pos.get(i) == "F" and i not in usedF and ok(i)]
    restD = [i for i, _ in toi.most_common() if pos.get(i) == "D" and i not in usedD and ok(i)]
    while len(lines) < 4 and len(restF) >= 3:
        lines.append(tuple(restF[:3])); restF = restF[3:]
    while len(pairs) < 3 and len(restD) >= 2:
        pairs.append(tuple(restD[:2])); restD = restD[2:]
    mtpg = np.mean([toi[i] / len(gpl[i]) for i in gpl]) if gpl else 1.0
    tpg = lambda i: toi[i] / len(gpl[i]) if gpl.get(i) else mtpg      # 5v5 TOI per game played (new: mean)
    ls_ = np.array([np.mean([tpg(i) for i in l]) for l in lines]); ls_ /= ls_.sum()
    ps_ = np.array([np.mean([tpg(i) for i in p]) for p in pairs]); ps_ /= ps_.sum()
    o = np.argsort(-ls_); lines, ls_ = [lines[i] for i in o], ls_[o]
    o = np.argsort(-ps_); pairs, ps_ = [pairs[i] for i in o], ps_[o]

    atp, dtp = base._att_def(rp)
    gp = rp.game.values

    def units(col, side, n):
        m = (side == team) & rec(side, gp)
        c = Counter()
        for u, d in zip(rp[col].values[m], rp.dur.values[m]):
            c[tuple(sorted(int(i) for i in u))] += d
        tot = max(sum(c.values()), 1e-9)
        if dressed is not None:
            c = Counter({k_: v for k_, v in c.items() if set(k_) <= dressed})
        top = c.most_common(n)
        sh = np.array([v for _, v in top], float)
        cov = sh.sum() / tot
        return [u for u, _ in top], (sh / sh.sum() if len(sh) else sh), cov

    pp, pp_s, c_pp = units("off", atp, n_pp)
    pk, pk_s, c_pk = units("dfn", dtp, n_pk)
    st = base.starts.loc[team] if team in base.starts.index.get_level_values(0) else pd.Series(dtype=float)
    on, L, P = set(), set(lines), set(pairs)
    for u in lines + pairs:
        on |= set(u)
    cov = dict(skaters=sum(v for i, v in toi.items() if i in on) / sum(toi.values()),
               lines=sum(v for k_, v in trios.items() if k_ in L) / sum(w),
               pairs=sum(v for k_, v in pairs_c.items() if k_ in P) / sum(w),
               pp=c_pp, pk=c_pk)
    return Deployment(team, lines, ls_, pairs, ps_, pp, pp_s, pk, pk_s, {int(k): v for k, v in st.items()}, cov)


# ----------------------------------------------------------------------------- strengths of a deployment

def strengths(base, dep):
    """Team strengths (O5, D5, OP, DP, F, G, PD, PT) of deployment `dep`, on the league scale of `base`.
    If base has `known_pairs` (set_gate), synergy counts only pairs already observed together."""
    inp = base.inp
    eff, U, k = inp["eff"], inp.get("U"), inp.get("k", 4)
    o = lambda ids: eff.off.reindex(list(ids)).fillna(0).sum()
    d = lambda ids: eff.dfn.reindex(list(ids)).fillna(0).sum()
    units, w = dep.units5()
    if not len(units):                                           # no lines / pairs: placeholder unit
        units, w = [()], np.array([0.0])
    known = getattr(base, "known_pairs", None)
    if U is None or not sum(map(len, units)):
        f = np.zeros(len(units))
    elif known is not None:                                      # config.SYNERGY_GATE: known pairs only
        f = gated_synergy(units, U, known)
    else:
        f = synergy(pd.DataFrame(dict(off=[np.array(u, dtype=np.int64) for u in units])), U, np.ones(k))
    a = np.array([o(u) for u in units]) + f
    b = np.array([d(u) for u in units])
    out = {}
    if len(units) and np.sum(w) > 0:                            # no lines / pairs: no 5v5 strengths (kept factual)
        out.update(O5=np.log(w @ np.exp(a)) - base._cen["O5"], D5=-np.log(w @ np.exp(-b)) - base._cen["D5"])
    if len(dep.pp) and np.sum(dep.pp_share) > 0:
        ap = np.array([base.tot_o.reindex(list(u)).fillna(0).sum() for u in dep.pp])
        out["OP"] = np.log(dep.pp_share @ np.exp(ap)) - base._cen["OP"]
    if len(dep.pk) and np.sum(dep.pk_share) > 0:
        bp = np.array([base.tot_d.reindex(list(u)).fillna(0).sum() for u in dep.pk])
        out["DP"] = -np.log(dep.pk_share @ np.exp(-bp)) - base._cen["DP"]
    T5 = base.ls["T5"]
    toi = dep.toi5(T5)
    sr = base.srate.reindex(toi.index).fillna(base.mrate).values
    wt = toi.values * sr
    if wt.sum() > 0:
        out["F"] = (wt @ np.exp(inp["phi"].reindex(toi.index).fillna(0).values)) / wt.sum() / base._cen["F"]
    if dep.goalies:
        gsh = pd.Series(dep.goalies)
        out["G"] = (gsh.values @ np.exp(-inp["gam"].reindex(gsh.index).fillna(0).values)) / gsh.sum() / base._cen["G"]
    pen, pos = inp.get("pen"), inp.get("pos")
    if pen is not None and pos is not None and base.PD is not None:
        t_all = toi.copy()                                   # hours per game: 5v5 + PP / PK time
        for units_, sh in ((dep.pp, dep.pp_share), (dep.pk, dep.pk_share)):
            for u, s_ in zip(units_, sh):
                for i in u:
                    t_all[i] = t_all.get(i, 0.0) + s_ * base.T_PP
        t_all = t_all / 60
        isD = np.array([pos.get(int(i)) == "D" for i in t_all.index])
        for kind, key in (("drawn", "PD"), ("taken", "PT")):
            r_ = pen[kind]
            lam = np.exp(r_["c0"] + r_["cD"] * isD + r_["delta"].reindex(t_all.index).fillna(0).values)
            out[key] = float(t_all.values @ lam)
    return out


def with_deployment(base, dep, strengths_=None, team=None):
    """Copy of `base` where the team's strengths come from deployment `dep` (all other teams unchanged)."""
    st = strengths(base, dep) if strengths_ is None else strengths_
    team = dep.team if team is None else team
    m = copy.copy(base)
    for key, attr in (("O5", "O5"), ("D5", "D5"), ("OP", "OP"), ("DP", "DP"), ("F", "F"), ("G", "G"),
                      ("PD", "PD"), ("PT", "PT")):
        if key in st and getattr(base, attr) is not None:
            ser = getattr(base, attr).copy()
            ser[team] = st[key]
            setattr(m, attr, ser)
    return m


def _team_rows(base, team):
    """Recent 5v5 rows where `team` attacks (O) / defends (D): skater lists of `team`, durations, per-row parts."""
    inp, r = base.inp, base.r
    at, dt = base._att_def(r)
    g = r.game.values
    out = {}
    for key, col, side in (("O", "off", at), ("D", "dfn", dt)):
        m = (side == team) & base._is_recent(side, g)
        rr = r[m]
        if key == "O":
            v = player_part(rr, pd.DataFrame(dict(off=inp["eff"].off, dfn=0.0)))
            if inp.get("U") is not None:
                v = v + synergy(rr, inp["U"], np.ones(inp.get("k", 4)))
        else:
            v = -player_part(rr, pd.DataFrame(dict(off=0.0, dfn=inp["eff"].dfn)))
        out[key] = ([tuple(int(i) for i in u) for u in rr[col].values], rr.dur.values.astype(float), np.asarray(v))
    return out


def _rake(units, w, target, n_iter=200):
    """Max-entropy reweighting w' = w exp(sum_{i in unit} eta_i) such that each player's share of the time
    matches `target` (generalized iterative scaling, step 1/max unit size)."""
    w = w / w.sum()
    pl = sorted(target)
    idx = {p: k for k, p in enumerate(pl)}
    A = np.zeros((len(units), len(pl)))
    for s_, u in enumerate(units):
        for i in u:
            if i in idx:
                A[s_, idx[i]] = 1.0
    t = np.array([target[p] for p in pl])
    a = 1.0 / max(A.sum(1).max(), 1)
    for _ in range(n_iter):
        cur = w @ A
        f = np.where(cur > 0, t / np.maximum(cur, 1e-12), 1.0)
        w = w * np.exp(a * (A @ np.log(f)))
        w /= w.sum()
    return w


def decompose_coach(base, dep):
    """5v5 gap between the coach deployment and the factual strengths, telescoped in three steps:
    roster       keep only stints whose skaters are all in the deployment (actual combinations, reweighted);
    allocation   rake those stints so each player's share of 5v5 time equals the deployment's;
    combinations replace the actual combinations by the deployment's lines x pairs (independent shares).
    Returns O5, D5 at each step (league-centred) and the step contributions to GD_per_game."""
    rows, dressed = _team_rows(base, dep.team), set(dep.skaters())
    T5 = base.ls["T5"]
    target = (dep.toi5(T5) / T5).to_dict()
    st = {"obs": dict(O5=base.O5[dep.team], D5=base.D5[dep.team])}
    agg = {"O": lambda w, v: np.log(w @ np.exp(v) / w.sum()) - base._cen["O5"],
           "D": lambda w, v: -np.log(w @ np.exp(-v) / w.sum()) - base._cen["D5"]}
    st["roster"], st["alloc"] = {}, {}
    for key in ("O", "D"):
        units, w, v = rows[key]
        m = np.array([set(u) <= dressed for u in units])
        st["roster"][key + "5"] = agg[key](w[m], v[m])
        st["alloc"][key + "5"] = agg[key](_rake([units[i] for i in np.where(m)[0]], w[m], target), v[m])
        st["roster"]["cov_" + key] = w[m].sum() / w.sum()
    full = strengths(base, dep)
    st["dep"] = dict(O5=full["O5"], D5=full["D5"])
    gd = {k: with_deployment(base, None, {"O5": v["O5"], "D5": v["D5"]}, team=dep.team).rating().GD_per_game[dep.team]
          for k, v in st.items()}
    steps = ["obs", "roster", "alloc", "dep"]
    out = {f"{k}_{s_}": st[s_][k] for s_ in steps for k in ("O5", "D5")}
    out.update({f"dGD5_{b}": gd[b] - gd[a] for a, b in zip(steps[:-1], steps[1:])})
    out["cov_stints"] = 0.5 * (st["roster"]["cov_O"] + st["roster"]["cov_D"])
    return out


def check_coach(base, pos, teams=None, **kw):
    """Per team: strengths from its coach deployment (_dep) vs TeamModel's stint-based strengths (_obs), and
    dGD = GD_per_game with the coach deployment minus the factual GD_per_game."""
    rows, gd0 = {}, base.rating().GD_per_game
    gd = lambda st, t: with_deployment(base, None, st, team=t).rating().GD_per_game[t] - gd0[t]
    for t in (teams or base.teams):
        dep = from_recent(base, t, pos, **kw)
        st = strengths(base, dep)
        row = {f"{k}_dep": st.get(k, np.nan) for k in ("O5", "D5", "OP", "DP", "F", "G")}
        row.update({f"{k}_obs": getattr(base, k).get(t) for k in ("O5", "D5", "OP", "DP", "F", "G")})
        row["dGD"] = gd(st, t)
        for grp in (("O5",), ("D5",), ("OP",), ("DP",), ("F",), ("G",), ("PD", "PT")):   # one component at a time
            row["dGD_" + "+".join(grp)] = gd({k: st[k] for k in grp if k in st}, t)
        row.update({"cov_" + k: v for k, v in dep.coverage.items()})
        row.update(decompose_coach(base, dep))
        rows[t] = row
    return pd.DataFrame(rows).T.astype(float)


# ----------------------------------------------------------------------------- roster changes (coach mode)

def usage(base, pos):
    """Recent usage of every skater with his (main) recent team: 5v5, PP and PK minutes per game played,
    and the same relative to his team's mean at his position (the scale on which players are slotted)."""
    out = []
    for rr, kind in ((base.r, "ev"), (base.rp, "pp")):
        at, dt = base._att_def(rr)
        g = rr.game.values
        for col, side in (("off", at), ("dfn", dt)):
            m = base._is_recent(side, g)
            e = pd.DataFrame(dict(p=rr[col].values[m], team=side[m], g=g[m], d=rr.dur.values[m])).explode("p")
            e["kind"] = kind if kind == "ev" else ("pp" if col == "off" else "pk")
            out.append(e)
    e = pd.concat(out).astype({"p": np.int64})
    gp = e[e.kind == "ev"].groupby(["p", "team"]).g.nunique()
    t = e.groupby(["p", "team", "kind"]).d.sum().unstack("kind").fillna(0.0)
    t = t.join(gp.rename("gp"), how="inner")
    t = t.loc[t.groupby(level="p").ev.idxmax().values].reset_index(level="team")   # main recent team
    t["pos"] = t.index.map(pos)
    for k in ("ev", "pp", "pk"):
        t[k] = t.get(k, 0.0) / t.gp / 60 / (2 if k == "ev" else 1)    # 5v5 rows count each shift twice (O and D)
        t[k + "_rel"] = t[k] / t.groupby(["team", "pos"])[k].transform("mean")
    a = _toi_all([base.S], {g: (h, a_) for g, h, a_ in zip(base.played.index, base.played.home, base.played.away)})
    a = a[[g in base.recent.get(T, ()) for T, g in zip(a.team, a.game)]]
    a = a.groupby(["player", "team"]).toi.mean().mul(60)
    t["all"] = [a.get((i, T), np.nan) for i, T in zip(t.index, t.team)]
    t["all"] = t["all"].fillna(t.ev + t.pp + t.pk)                    # all-strength minutes per game played
    return t


def _toi_all(years, gt=None):
    """All-strength TOI (hours) of every player in every game, with his team: DataFrame(player, game, team, toi)."""
    out = []
    for y in years:
        st = read_stints(y)
        g_ = gt if gt is not None else meta.game_teams([y])
        e = pd.concat([st[["game", c, "dur"]].rename(columns={c: "player"}).assign(side=k)
                       for k, c in ((0, "H"), (1, "A"))]).explode("player").dropna(subset=["player"])
        e = e[e.game.isin(set(g_))].astype({"player": np.int64})
        e = e.groupby(["player", "game", "side"]).dur.sum().div(3600).rename("toi").reset_index()
        e["team"] = [g_[g][k] for g, k in zip(e.game, e.side)]
        out.append(e.drop(columns="side").assign(season=y))
    return pd.concat(out, ignore_index=True)


def toi_limits(years, pos, n=20, min_games=10, q=0.9, q_max=0.99):
    """Empirical limits on ice-time changes, from players who changed teams (in season or between seasons):
    dT = mean all-strength TOI / GP over his first n games with the new team - over his last n with the old one
    (at least min_games each). Returns dict(delta = q-quantile of dT, by position and pooled; tmax = q_max-quantile
    of TOI / GP over player-team stretches of >= n games, by position; changes = the table)."""
    a = _toi_all(years).sort_values(["player", "game"])
    a["seg"] = (a.team != a.groupby("player").team.shift()).groupby(a.player).cumsum()
    rows = []
    for p_, d in a.groupby("player"):
        segs = [x for _, x in d.groupby("seg")]
        for s0, s1 in zip(segs[:-1], segs[1:]):
            if len(s0) >= min_games and len(s1) >= min_games:
                rows.append(dict(player=p_, pos=pos.get(int(p_)), old=s0.team.iloc[0], new=s1.team.iloc[0],
                                 t_old=60 * s0.toi.iloc[-n:].mean(), t_new=60 * s1.toi.iloc[:n].mean(),
                                 season_new=s1.season.iloc[0]))
    ch = pd.DataFrame(rows)
    ch["dT"] = ch.t_new - ch.t_old
    st = a.groupby(["player", "seg"]).agg(gp=("toi", "size"), t=("toi", "mean")).reset_index()
    st = st[st.gp >= n]
    st["pos"] = st.player.map(pos)
    st["t"] *= 60
    dall = float(ch.dT.quantile(q))
    dP = {P: float(ch.dT[ch.pos == P].quantile(q)) if (ch.pos == P).sum() >= 20 else dall for P in ("F", "D")}
    out = dict(changes=ch, delta=dP | {"all": dall},
               tmax={P: float(st.t[st.pos == P].quantile(q_max)) for P in ("F", "D")})
    return out


TOI_LIMITS = dict(delta={"F": 3.0, "D": 3.0}, tmax={"F": 22.5, "D": 26.5})   # defaults; replace by toi_limits(...)


REPL = {"F": -10, "D": -20}          # placeholder IDs of replacement-level call-ups: -10, -11, ... / -20, -21, ...


def is_repl(i):
    return int(i) < 0


def with_replacement(base, use, max_gp=5):
    """Shallow copy of `base` whose inputs know replacement-level players (IDs REPL[P] - k): the TOI-weighted
    mean effects of skaters with at most `max_gp` recent games (call-ups / depth), by position."""
    m = copy.copy(base)
    inp = dict(base.inp)
    low = use[use.gp <= max_gp]
    eff, rows_e, rows_o, rows_d, pos2 = inp["eff"], {}, {}, {}, dict(inp.get("pos") or {})
    for P, i0 in REPL.items():
        l = low[low.pos == P]
        w = l.ev.values * l.gp.values
        wm = lambda ser: float(np.average(ser.reindex(l.index).fillna(0).values, weights=w)) if w.sum() > 0 else 0.0
        e = dict(off=wm(eff.off), dfn=wm(eff.dfn))
        for k in range(10):
            rows_e[i0 - k] = e
            rows_o[i0 - k], rows_d[i0 - k] = wm(base.tot_o), wm(base.tot_d)
            pos2[i0 - k] = P
    inp["eff"] = pd.concat([eff, pd.DataFrame(rows_e).T.reindex(columns=eff.columns)])
    inp["pos"] = pos2
    m.inp = inp
    m.tot_o = pd.concat([base.tot_o, pd.Series(rows_o)])
    m.tot_d = pd.concat([base.tot_d, pd.Series(rows_d)])
    return m


def _value(base, i):
    eff = base.inp["eff"]
    return eff.off.get(i, 0.0) + eff.dfn.get(i, 0.0)


def _cascade(groups, size, players, rank):
    """Rank cascade: `groups` (ordered slots, departed players already removed) receive `players`. Each new
    player enters the slot matching his rank among all dressed players at the position, displacing the slot's
    lowest-ranked member downward; holes left by departures are filled by promotion from the slots below."""
    groups = [list(gr) for gr in groups]
    while len(groups) * size < sum(map(len, groups)) + len(players):
        groups.append([])
    allp = [i for gr in groups for i in gr] + list(players)
    order = sorted(allp, key=lambda i: -rank(i))
    for p in sorted(players, key=lambda i: -rank(i)):
        k = min(order.index(p) // size, len(groups) - 1)
        groups[k].append(p)
        while len(groups[k]) > size and k + 1 < len(groups):
            q = min((i for i in groups[k] if i != p), key=rank)
            groups[k].remove(q); groups[k + 1].append(q)
            k, p = k + 1, q
    for k in range(len(groups)):                                     # promotion into holes
        while len(groups[k]) < size:
            below = [i for gr in groups[k + 1:] for i in gr]
            if not below:
                break
            q = max(below, key=rank)
            for gr in groups[k + 1:]:
                if q in gr:
                    gr.remove(q)
            groups[k].append(q)
    return [tuple(gr) for gr in groups if len(gr) == size]


def recent_skaters(base, team, k=5):
    """Skaters who played for `team` in its last k recent games (the press box: excludes long-term absentees)."""
    r = base.r
    at, dt = base._att_def(r)
    last = set(sorted(base.recent.get(team, ()))[-k:])
    out = set()
    for col, side in (("off", at), ("dfn", dt)):
        for u in r[col].values[(side == team) & np.isin(r.game.values, list(last))]:
            out |= {int(i) for i in u}
    return out


def redeploy(base, team, pos, out=(), inc=(), dressed=None, n_F=12, n_D=6, use=None, before=None, k_pool=3,
             limits=None, unavailable=(), dress_by="usage"):
    """Coach deployment of `team` after skaters / goalies `out` leave and `inc` arrive (rank cascade).

    Dressing: arrivals plus everyone available -- the last-game lineup and the press box, minus `out` and
    `unavailable` (or `dressed` if given) -- trimmed / completed to n_F forwards and n_D defensemen: arrivals
    always dressed; otherwise by usage (all-strength minutes per game
    played: the coach scratches his least-used player and calls up his most-used one; dress_by='value': by model
    value o_i + d_i instead) -- from the skaters who played for the team in its last
    k_pool games, minus `unavailable` (no injury data: list injured players there, or impose `dressed`).
    Slotting: by 5v5 (PP / PK) minutes per game relative to the player's own team at his position.
    PP / PK: nobody goes beyond his ice-time ceiling min(Tmax_pos - other_i, T_old_i + Delta_pos), with T_old his
    current 5v5 + PP + PK minutes per game and limits = toi_limits(...) (default TOI_LIMITS).
    Slot shares (lines, pairs, units) are the coach's current ones. Goalies: starts of a departing goalie go
    to the arriving one (pro rata to the others if none arrives)."""
    use = usage(base, pos) if use is None else use
    limits = TOI_LIMITS if limits is None else limits
    before = from_recent(base, team, pos) if before is None else before
    out, inc = {int(i) for i in out}, [int(i) for i in inc]
    sk_in = [i for i in inc if pos.get(i) in ("F", "D")]
    g_in = [i for i in inc if pos.get(i) == "G"]
    unav = {int(i) for i in unavailable}
    pool = (set(use.index[use.team == team]) & recent_skaters(base, team, k_pool)) - out - unav
    # the regular lineup is rebuilt from everyone available (last lineup + press box), not taken from the last
    # game: a regular who missed it (rest, minor injury) is back on both sides of a trade, not only after it
    dr = ((set(before.skaters()) | pool) - out - unav) | set(sk_in) if dressed is None else {int(i) for i in dressed}
    # dressing priority: coach mode by usage (all-strength minutes per game played; arrivals always dressed),
    # dress_by='value' by model value o_i + d_i
    rank_d = ((lambda i: use["all"].get(i, 0.0)) if dress_by == "usage" else (lambda i: _value(base, i)))
    avail = {P: [i for i in dr | pool if pos.get(i) == P] for P in ("F", "D")}
    tgt = {"F": min(n_F, len(avail["F"])), "D": min(n_D, len(avail["D"]))}
    gap = n_F + n_D - tgt["F"] - tgt["D"]                            # short at one position: dress an extra
    for P in ("F", "D"):                                             # player at the other (11F / 7D, 13F / 5D)
        add = min(gap, len(avail[P]) - tgt[P]); tgt[P] += add; gap -= add
    for P in ("F", "D"):
        cur = sorted((i for i in dr if pos.get(i) == P), key=lambda i: (i not in sk_in, -rank_d(i)))
        for i in cur[tgt[P]:]:                                       # too many: scratch the lowest value
            dr.discard(i)
        extra = sorted((i for i in pool - dr if pos.get(i) == P), key=lambda i: -rank_d(i))
        dr |= set(extra[:max(tgt[P] - len(cur), 0)])                # too few: dress from the press box
    deficit = n_F + n_D - len(dr)                                    # still short: replacement-level call-ups
    nF_have = sum(pos.get(i) == "F" for i in dr)
    for k in range(max(deficit, 0)):
        P = "F" if nF_have + k < n_F else "D"
        i = REPL[P] - k
        dr.add(i); pos = {**pos, i: P}
    rel = lambda k: (lambda i: use[k + "_rel"].get(i, 0.0))
    Fs = sorted((i for i in dr if pos.get(i) == "F"), key=lambda i: -rel("ev")(i))
    Ds = sorted((i for i in dr if pos.get(i) == "D"), key=lambda i: -rel("ev")(i))
    Fs, Ds = Fs + Ds[n_D:], Ds[:n_D] + Fs[n_F:]                      # the extra player (lowest usage) swings
    Fs = Fs[:n_F] if len(Fs) > n_F and len(Ds) >= n_D else Fs
    onF, onD = {j for l in before.lines for j in l}, {j for p in before.pairs for j in p}
    newF = [i for i in Fs if i not in onF]
    newD = [i for i in Ds if i not in onD]
    keepF = [[i for i in l if i in Fs] for l in before.lines]
    keepD = [[i for i in p if i in Ds] for p in before.pairs]
    lines = _cascade(keepF, 3, newF, rel("ev"))
    pairs = _cascade(keepD, 2, newD, rel("ev"))

    # ice-time ceiling (5v5 + PP + PK minutes per game): C_i = min(Tmax_pos - other_i, T_old_i + Delta_pos),
    # other_i = his all-strength TOI not at 5v5 / PP / PK (4v4, 3v3, ...), assumed unchanged
    T5 = base.ls["T5"]
    t5 = (Deployment(team, lines, before.line_share[:len(lines)] / before.line_share[:len(lines)].sum(),
                     pairs, before.pair_share[:len(pairs)] / before.pair_share[:len(pairs)].sum()).toi5(T5))
    old = (use.ev + use.pp + use.pk)
    other = (use["all"] - old).clip(lower=0)

    def cap(i):
        P = pos.get(i)
        if is_repl(i) or P not in ("F", "D") or i not in old.index:
            return np.inf
        return min(limits["tmax"][P] - other[i], old[i] + limits["delta"][P])

    load = Counter({i: t5.get(i, 0.0) for i in dr})

    def units(us, shares, key):
        """Units in order of share, keeping each unit's F / D composition: a hole left by a departure is filled by
        the most-used available player at the same position (any position if none fits); an arrival displaces
        the lowest-ranked member at his position if he is used more. Nobody goes beyond his ice-time ceiling."""
        res = [None] * len(us)
        for k_ in np.argsort(-np.asarray(shares)):
            add = shares[k_] * base.T_PP
            fits = lambda i: load[i] + add <= cap(i)
            u = [i for i in us[k_] if i in dr]
            holes = [pos.get(int(i)) for i in us[k_] if i not in dr]
            for P in holes:                                          # fill holes, same position first
                cand = sorted((i for i in dr if i not in u and fits(i)), key=lambda i: (pos.get(i) != P, -rel(key)(i)))
                if cand:
                    u.append(cand[0])
            for c in sorted((c for c in sk_in if c in dr and c not in u and fits(c)), key=lambda i: -rel(key)(i)):
                q = min((i for i in u if i not in sk_in and pos.get(i) == pos.get(c)), key=rel(key), default=None)
                if q is not None and rel(key)(c) > rel(key)(q):     # arrivals used more elsewhere displace
                    u.remove(q); u.append(c)
            for i in u:
                load[i] += add
            res[k_] = tuple(u)
        return res

    pp, pk = units(before.pp, before.pp_share, "pp"), units(before.pk, before.pk_share, "pk")
    gl = {g_: s_ for g_, s_ in before.goalies.items() if g_ not in out}
    lost = sum(s_ for g_, s_ in before.goalies.items() if g_ in out)
    if g_in:
        for g_ in g_in:
            gl[g_] = gl.get(g_, 0.0) + lost / len(g_in)
    elif gl and lost:
        tot = sum(gl.values())
        gl = {g_: s_ * (1 + lost / tot) for g_, s_ in gl.items()}
    return Deployment(team, lines, before.line_share[:len(lines)] / before.line_share[:len(lines)].sum(),
                      pairs, before.pair_share[:len(pairs)] / before.pair_share[:len(pairs)].sum(),
                      pp, before.pp_share, pk, before.pk_share, gl)


# ----------------------------------------------------------------------------- optimal mode

def ice_time(base, dep):
    """5v5 + PP + PK minutes per game of every player of deployment `dep`."""
    t = dep.toi5(base.ls["T5"]).to_dict()
    for us, sh in ((dep.pp, dep.pp_share), (dep.pk, dep.pk_share)):
        for u, s_ in zip(us, sh):
            for i in u:
                t[i] = t.get(i, 0.0) + s_ * base.T_PP
    return pd.Series(t, dtype=float)


def ceilings(players, pos, use, limits=None):
    """Ice-time ceilings C_i = min(Tmax_pos - other_i, T_old_i + Delta_pos) (minutes per game; inf if unknown)."""
    limits = TOI_LIMITS if limits is None else limits
    old = use.ev + use.pp + use.pk
    other = (use["all"] - old).clip(lower=0)
    out = {}
    for i in players:
        P = pos.get(int(i))
        out[i] = (np.inf if is_repl(i) or P not in ("F", "D") or i not in old.index
                  else min(limits["tmax"][P] - other[i], old[i] + limits["delta"][P]))
    return pd.Series(out, dtype=float)


def _gd(base, st, team):
    """Expected GD per game of `team` with strengths st against the league-average team, neutral ice."""
    m = with_deployment(base, None, st, team=team)
    h1, a1 = m.lam(team, "__AVG__")
    h2, a2 = m.lam("__AVG__", team)
    return 0.5 * ((h1 - a1) + (a2 - h2))


def compress(dep, lam=1.0, alpha=0.0):
    """Season-average version of a coach deployment: unit shares pulled toward equal shares,
    s' = lam s + (1 - lam) / n_units (lines, pairs, PP and PK units), and a share alpha of 5v5 time given to a
    replacement-level line and pair (REPL players: call-ups / depth covering injuries and line shuffling).
    lam = 1, alpha = 0: unchanged. Calibrated on actual season ice time (preseason backtests)."""
    if lam == 1.0 and alpha == 0.0:
        return dep
    flat = lambda s_: s_ if s_ is None or not len(s_) else lam * np.asarray(s_, float) + (1 - lam) / len(s_)
    d = copy.copy(dep)
    d.line_share, d.pair_share = flat(dep.line_share), flat(dep.pair_share)
    d.pp_share, d.pk_share = flat(dep.pp_share), flat(dep.pk_share)
    if alpha > 0 and len(dep.lines) and len(dep.pairs):
        f0, d0 = REPL["F"], REPL["D"]
        d.lines = list(dep.lines) + [(f0 - 7, f0 - 8, f0 - 9)]
        d.pairs = list(dep.pairs) + [(d0 - 8, d0 - 9)]
        d.line_share = np.append((1 - alpha) * d.line_share, alpha)
        d.pair_share = np.append((1 - alpha) * d.pair_share, alpha)
    return d


def anchored(base, br, dep, dep_ref, team=None, s_ref=None):
    """Strengths of `dep` anchored on base's factual strengths, relative to the reference deployment dep_ref:
    s_obs + s(dep) - s(dep_ref) (ratios for F, G, PD, PT). br: base with replacement players."""
    team = dep.team if team is None else team
    sa, sb = strengths(br, dep), (strengths(br, dep_ref) if s_ref is None else s_ref)
    st = {}
    for k in ("O5", "D5", "OP", "DP", "F", "G", "PD", "PT"):
        obs = getattr(base, k, None)
        if obs is not None and k in sa and k in sb and np.isfinite(sa[k]) and np.isfinite(sb[k]) and sb[k] != 0:
            st[k] = obs[team] + (sa[k] - sb[k]) if k in ("O5", "D5", "OP", "DP") else obs[team] * sa[k] / sb[k]
    return st


def optimize(base, dep0, pos, use=None, limits=None, keep_composition=True, n_restarts=4, seed=0,
             dep_ref=None, br=None, max_pass=50):
    """'Optimal' deployment: the lines, pairs, slot order and PP / PK units of dep0's dressed players that maximize
    the team's expected GD per game (anchored, see `anchored`), with dep0's slot shares, unit sizes, goalies and
    (if keep_composition) the F / D composition of every unit held fixed, and every player within his ice-time
    ceiling (or his dep0 ice time if higher). Local search by swaps (between lines, between pairs, of whole lines /
    pairs, of a unit member with a non-member), first improvement in random order, from dep0 and n_restarts
    random perturbations of it. Returns (best deployment, GD, GD of dep0)."""
    use = usage(base, pos) if use is None else use
    br = with_replacement(base, use) if br is None else br
    dep_ref = dep0 if dep_ref is None else dep_ref
    team, rng = dep0.team, np.random.default_rng(seed)
    cap = np.maximum(ceilings(dep0.skaters(), pos, use, limits), ice_time(base, dep0).reindex(dep0.skaters()).fillna(0))
    dressed = dep0.skaters()
    Ds = {i for i in dressed if any(i in p for p in dep0.pairs)}
    s_ref = strengths(br, dep_ref)

    def build(L, P, PP, PK):
        return Deployment(team, [tuple(x) for x in L], dep0.line_share, [tuple(x) for x in P], dep0.pair_share,
                          [tuple(x) for x in PP], dep0.pp_share, [tuple(x) for x in PK], dep0.pk_share, dep0.goalies)

    def value(d):
        t = ice_time(base, d)
        if (t.reindex(cap.index).fillna(0) > cap + 1e-9).any():
            return -np.inf
        return _gd(base, anchored(base, br, d, dep_ref, s_ref=s_ref), team)

    def moves(L, P, PP, PK):
        out = []
        for a in range(len(L)):
            for b in range(a + 1, len(L)):
                out.append(("lineswap", a, b))
                out += [("F", a, i, b, j) for i in range(3) for j in range(3)]
        for a in range(len(P)):
            for b in range(a + 1, len(P)):
                out.append(("pairswap", a, b))
                out += [("D", a, i, b, j) for i in range(2) for j in range(2)]
        for name, U in (("PP", PP), ("PK", PK)):
            for k, u in enumerate(U):
                for i, x in enumerate(u):
                    for y in dressed:
                        if y not in u and (not keep_composition or ((x in Ds) == (y in Ds))):
                            out.append((name, k, i, y))
        return out

    def apply(m, L, P, PP, PK):
        L, P, PP, PK = [list(x) for x in L], [list(x) for x in P], [list(x) for x in PP], [list(x) for x in PK]
        if m[0] == "lineswap":
            L[m[1]], L[m[2]] = L[m[2]], L[m[1]]
        elif m[0] == "pairswap":
            P[m[1]], P[m[2]] = P[m[2]], P[m[1]]
        elif m[0] in ("F", "D"):
            G = L if m[0] == "F" else P
            _, a, i, b, j = m
            G[a][i], G[b][j] = G[b][j], G[a][i]
        else:
            U = PP if m[0] == "PP" else PK
            if m[3] in U[m[1]]:
                return None                                          # stale move
            U[m[1]][m[2]] = m[3]
        return L, P, PP, PK

    def local(L, P, PP, PK):
        v = value(build(L, P, PP, PK))
        for _ in range(max_pass):
            improved = False
            ms = moves(L, P, PP, PK)
            for k in rng.permutation(len(ms)):
                cand = apply(ms[k], L, P, PP, PK)
                if cand is None:
                    continue
                vc = value(build(*cand))
                if vc > v + 1e-9:
                    (L, P, PP, PK), v, improved = cand, vc, True
            if not improved:
                break
        return (L, P, PP, PK), v

    start = ([list(x) for x in dep0.lines], [list(x) for x in dep0.pairs],
             [list(x) for x in dep0.pp], [list(x) for x in dep0.pk])
    v0 = value(build(*start))
    best, vb = local(*start)
    for _ in range(n_restarts):                                       # random perturbations (kicks)
        cur = best
        for _ in range(4):
            ms = moves(*cur)
            cur = apply(ms[rng.integers(len(ms))], *cur) or cur
        if value(build(*cur)) == -np.inf:
            continue
        cand, vc = local(*cur)
        if vc > vb:
            best, vb = cand, vc
    return build(*best), vb, v0


def coaching_gap(base, team, pos, use=None, limits=None, keep_composition=True, n_restarts=4, seed=0, dep=None):
    """Expected GD per game gained by the optimal deployment of `team`'s current dressed players over its coach
    deployment, with the change of each strength component (log scale: difference; ratio scale: ratio).
    An upper bound: the search exploits estimation noise in the effects (winner's curse)."""
    use = usage(base, pos) if use is None else use
    br = with_replacement(base, use)
    d0 = from_recent(base, team, pos) if dep is None else dep
    opt, v, v0 = optimize(base, d0, pos, use, limits, keep_composition, n_restarts, seed, br=br)
    sa, sb = strengths(br, opt), strengths(br, d0)
    comp = {k: (sa[k] - sb[k]) if k in ("O5", "D5", "OP", "DP") else sa[k] / sb[k] for k in sa}
    return dict(coach=d0, optimal=opt, gd_coach=v0, gd_optimal=v, gap=v - v0, components=comp)


# ----------------------------------------------------------------------------- league-level anchoring

_ADD = ("O5", "D5", "OP", "DP")                  # log-scale strengths (the others are ratios)


def league_offsets(base, sts):
    """ANCHOR = 'league': mean gap, over teams, between the unanchored coach strengths `sts` = {team: strengths}
    and the measured ones of `base` (difference for O5 / D5 / OP / DP, log ratio for F / G / PD / PT). The coach
    deployment's structural biases (idealized lines, PP / PK coverage) are league-wide: removed by these offsets."""
    off = {}
    for k in ("O5", "D5", "OP", "DP", "F", "G", "PD", "PT"):
        obs = getattr(base, k, None)
        d = [(v[k] - obs[T]) if k in _ADD else np.log(v[k] / obs[T]) for T, v in sts.items()
             if obs is not None and k in v and T in obs.index and np.isfinite(v[k]) and (k in _ADD or v[k] > 0)]
        if d:
            off[k] = float(np.mean(d))
    return off


def apply_offsets(st, off):
    return {k: (v - off[k] if k in _ADD else v * np.exp(-off[k])) if k in off else v for k, v in st.items()}


def set_gate(*models):
    """config.SYNERGY_GATE: attach to models the pairs already observed together (fm.known_pairs of the first),
    so that deployment strengths give new pairs no synergy. No-op when the option is off."""
    from . import config
    from .fm import known_pairs
    if not config.SYNERGY_GATE or not models:
        return
    kp = known_pairs(models[0])
    for m in models:
        m.known_pairs = kp
