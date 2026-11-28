"""Player value: in-context contributions, goals above average, Net-Rating-like basis (sections 19, 22, 23).

All functions take the final model `mfit` (output of fm.fit_ll_fm) explicitly.
"""
import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .fm import synergy
from .meta import game_teams
from .rapm import eff_table, player_part, residuals_log
from .rows import load_ev2, read_stints


def main_team(r, gt):
    """Main team (largest 5v5 TOI) of each player in rows r -> (Series team, Series TOI in minutes)."""
    home = r.game.map({g: t[0] for g, t in gt.items()})
    away = r.game.map({g: t[1] for g, t in gt.items()})
    team = np.where(r.home.values == 1, home, away)
    e = pd.DataFrame(dict(player=r.off, team=team, dur=r.dur)).explode("player")
    t = e.groupby(["player", "team"]).dur.sum().reset_index()
    return t.sort_values("dur").groupby("player").team.last(), e.groupby("player").dur.sum() / 60


def contributions(r, rate, eff_s, U, k):
    """In-context 5v5 contributions (xG/60) of each player on rows r.

    offense: TOI-weighted mean over his attacking rows of rate_r * (1 - exp(-(o_i + u_i.(s_r - u_i))))
    defense: TOI-weighted mean over his defending rows of rate_r * (exp(d_i) - 1)
    eff_s : log-scale effects (off, dfn) indexed by player; U : style vectors (player -> k).
    Returns (offense Series, defense Series, offensive 5v5 TOI in minutes).
    """
    lens = r.off.map(len).values
    rows = np.repeat(np.arange(len(r)), lens)
    pl = np.concatenate(r.off.values)
    o = eff_s.off.reindex(pl).fillna(0).values
    Ur = U.reindex(pl).fillna(0).values
    S = np.zeros((len(r), k))
    np.add.at(S, rows, Ur)
    syn = (Ur * (S[rows] - Ur)).sum(1)
    t = r.dur.values[rows].astype(float)
    off = (pd.DataFrame(dict(player=pl, c=rate[rows] * -np.expm1(-(o + syn)) * t, t=t))
           .groupby("player")[["c", "t"]].sum())
    lens_d = r.dfn.map(len).values
    rows_d = np.repeat(np.arange(len(r)), lens_d)
    pdf = np.concatenate(r.dfn.values)
    d = eff_s.dfn.reindex(pdf).fillna(0).values
    t_d = r.dur.values[rows_d].astype(float)
    dfn = (pd.DataFrame(dict(player=pdf, c=rate[rows_d] * np.expm1(d) * t_d, t=t_d))
           .groupby("player")[["c", "t"]].sum())
    return off.c / off.t, dfn.c / dfn.t, off.t / 60


def _fitted(y, mfit, k=4):
    """Rows, season effects, fitted 5v5 rates (xG/60) and league rate of season y under the final model."""
    r = load_ev2([y], "xg")
    e = eff_table(mfit["eff"])
    e = e[e.season == y].set_index("player")
    pp_ = player_part(r, e) + synergy(r, mfit["U"], np.ones(k))
    rate = r.rate.values - residuals_log(r, pp_)
    return r, e, rate, np.average(rate, weights=r.dur.values)


def leaderboard(y, mfit, names, k=4):
    """Isolated (average teammates / context) vs in-context 5v5 impact (xG/60) per player in season y."""
    r, e, rate, mub = _fitted(y, mfit, k)
    c_off, c_def, toi = contributions(r, rate, e, mfit["U"], k)
    lb = pd.DataFrame(dict(toi=toi))
    lb["name"], lb["team"] = lb.index.map(names), lb.index.map(main_team(r, game_teams([y]))[0])
    lb["iso_off"] = mub * np.expm1(e.off.reindex(lb.index).fillna(0))
    lb["iso_def"] = -mub * np.expm1(-e.dfn.reindex(lb.index).fillna(0))
    lb["iso_net"] = lb.iso_off + lb.iso_def
    lb["ctx_off"], lb["ctx_def"] = c_off.reindex(lb.index), c_def.reindex(lb.index)
    lb["ctx_net"] = lb.ctx_off + lb.ctx_def
    lb["amp"] = lb.ctx_net - lb.iso_net
    return lb


def season_5v5(y, mfit, k=4):
    """5v5 isolated and in-context net value (goals above average) of each player in season y."""
    r, e, rate, mub = _fitted(y, mfit, k)
    c_off, c_def, toi = contributions(r, rate, e, mfit["U"], k)
    b = pd.DataFrame(dict(toi5=toi))
    o_, d_ = e.off.reindex(b.index).fillna(0), e.dfn.reindex(b.index).fillna(0)
    b["iso5"] = (mub * np.expm1(o_) - mub * np.expm1(-d_)) * b.toi5 / 60
    b["ctx5"] = (c_off.reindex(b.index) + c_def.reindex(b.index)) * b.toi5 / 60
    b["team"] = main_team(r, game_teams([y]))[0].reindex(b.index)
    return b


def season_board(y, mfit, ppo, pkd, fin, names=None, pen=None):
    """All components for season y in goals above average: 5v5 (iso / ctx), PP, PK, finishing, penalties
    (if pen, the penalties.season_table, is given) and totals."""
    b = season_5v5(y, mfit)
    q = ppo[ppo.season == y].set_index("player")
    k = pkd[pkd.season == y].set_index("player")
    f = fin[fin.season == y].set_index("shooter")
    b["pp"] = (q.xg60 * q.toi / 60).reindex(b.index).fillna(0)
    b["pk"] = (k.xg60 * k.toi / 60).reindex(b.index).fillna(0)
    b["fin"] = f.dG.reindex(b.index).fillna(0)
    b["pen"] = 0.0 if pen is None else pen[pen.season == y].set_index("player").pen.reindex(b.index).fillna(0)
    for base in ("iso5", "ctx5"):
        b[base + "+st"] = b[base] + b.pp + b.pk
        b[base + "+st+fin"] = b[base + "+st"] + b.fin
        b[base + "+all"] = b[base + "+st+fin"] + b.pen
    if names is not None:
        b["name"] = b.index.map(names)
    return b


def pace_board(y, mfit, ppo, pkd, fin, pos, names=None, pen=None):
    """season_board on a Net-Rating-like basis: cumulative over games played, centred by position (F / D)."""
    b = season_board(y, mfit, ppo, pkd, fin, names, pen)
    r = load_ev2([y], "xg")
    gp = (pd.DataFrame(dict(player=r.off, game=r.game)).explode("player")
          .drop_duplicates().groupby("player").size())
    b["gp"], b["pos"] = gp.reindex(b.index).fillna(0), b.index.map(pos)
    b = b[b.gp > 0].copy()
    for c in ("iso5+st+fin", "ctx5+st+fin", "iso5+all", "ctx5+all"):
        avg = b[c].groupby(b.pos).sum() / b.gp.groupby(b.pos).sum()
        b[c + "_nr"] = b[c] - b.pos.map(avg) * b.gp
    return b


def unexplained_persistence(y, s, tmin=300):
    """Split-half (even/odd games) correlation of per-player 5v5 on-ice unexplained excess (for - against) per 60.

    s : shots with phi / gam columns (finishing.attach_effects). Returns (correlation, number of players).
    """
    st = read_stints(y)
    st = st[(st.nH == 5) & (st.nA == 5) & (st.HG.map(len) == 1) & (st.AG.map(len) == 1)]
    sy = s[s.season == y].copy()
    lp = logit(np.clip(sy.p.values, 1e-6, 1 - 1e-6))
    sy["u"] = (sy.goal - sy.p) - (expit(lp + sy.phi.fillna(0) - sy.gam) - sy.p)
    agg = sy.groupby(["game", "stint", "side"]).u.sum()
    res = {}
    for h in (0, 1):
        sth, parts = st[(st.game % 2) == h], []
        for sd, osd in (("H", "A"), ("A", "H")):
            a = agg.xs(sd, level="side").rename("u").reset_index()
            m = sth[["game", "stint", sd, osd, "dur"]].merge(a, on=["game", "stint"], how="left").fillna({"u": 0})
            parts.append(m[[sd, "u", "dur"]].rename(columns={sd: "player"}).explode("player"))
            parts.append(m[[osd, "u", "dur"]].rename(columns={osd: "player"}).assign(u=lambda d: -d.u)
                         .explode("player"))
        res[h] = pd.concat(parts).groupby("player")[["u", "dur"]].sum()
    j = res[0].join(res[1], lsuffix="0", rsuffix="1").dropna()
    j = j[(j.dur0 / 120 >= tmin) & (j.dur1 / 120 >= tmin)]
    return np.corrcoef(j.u0 / j.dur0, j.u1 / j.dur1)[0, 1], len(j)
