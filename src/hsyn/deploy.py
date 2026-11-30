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

from .fm import synergy
from .rapm import player_part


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
    gl = max(base.recent.get(team, ()), default=None)
    out = set()
    for col, side in (("off", at), ("dfn", dt)):
        for u in r[col].values[(side == team) & (r.game.values == gl)]:
            out |= {int(i) for i in u}
    return out


def from_recent(base, team, pos, lineup="usage", n_pp=2, n_pk=2):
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
    """Team strengths (O5, D5, OP, DP, F, G, PD, PT) of deployment `dep`, on the league scale of `base`."""
    inp = base.inp
    eff, U, k = inp["eff"], inp.get("U"), inp.get("k", 4)
    o = lambda ids: eff.off.reindex(list(ids)).fillna(0).sum()
    d = lambda ids: eff.dfn.reindex(list(ids)).fillna(0).sum()
    units, w = dep.units5()
    f = synergy(pd.DataFrame(dict(off=[np.array(u, dtype=np.int64) for u in units])), U, np.ones(k)) \
        if U is not None else np.zeros(len(units))
    a = np.array([o(u) for u in units]) + f
    b = np.array([d(u) for u in units])
    out = dict(O5=np.log(w @ np.exp(a)) - base._cen["O5"], D5=-np.log(w @ np.exp(-b)) - base._cen["D5"])
    if len(dep.pp):
        ap = np.array([base.tot_o.reindex(list(u)).fillna(0).sum() for u in dep.pp])
        out["OP"] = np.log(dep.pp_share @ np.exp(ap)) - base._cen["OP"]
    if len(dep.pk):
        bp = np.array([base.tot_d.reindex(list(u)).fillna(0).sum() for u in dep.pk])
        out["DP"] = -np.log(dep.pk_share @ np.exp(-bp)) - base._cen["DP"]
    T5 = base.ls["T5"]
    toi = dep.toi5(T5)
    sr = base.srate.reindex(toi.index).fillna(base.mrate).values
    wt = toi.values * sr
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
