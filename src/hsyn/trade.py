"""Counterfactual deployments: trades and player swaps.

A swap {team T: {Y: X}} puts X in Y's place in T's recent deployment: same ice time, linemates, PP / PK units
and (for goalies) starts. Everything else -- other teams, league constants, centring -- is held fixed, so the
difference with the factual model is the effect of the swap alone.

5v5 decomposition of a swap X for Y in a unit (exact):
    offence, row rate mu e^{x}, x = x_0 + o_Y + f_Y  ->  mu e^{x_0 + o_X + f_X}, delta = o_X - o_Y:
      (1) individual     mu delta
      (2) amplification  mu (e^{x} (e^{delta} - 1) - delta)        the same gain is worth more on a strong unit
      (3) chemistry      mu e^{x + delta} (e^{f_X - f_Y} - 1)       style fit with the new linemates
    defence, rate against mu e^{y}, y = y_0 - d_Y  ->  y_0 - d_X, delta_d = d_X - d_Y:
      (1) individual     -mu delta_d       (2) amplification  mu (e^{y} (e^{-delta_d} - 1) + delta_d)
with x, y including the actual opponents of each stint. Terms are averaged over the team's recent 5v5 time and
expressed in expected goals per game (x 5v5 minutes per game / 60).
"""
import numpy as np
import pandas as pd

from . import deploy
from .fm import synergy
from .project import TeamModel, playoff_probs, simulate
from .rapm import player_part


def counterfactual(base, swaps, s):
    """TeamModel with `swaps` on the same scale as `base` (same centring and calibration)."""
    return TeamModel(base.S, base.inp, base.played, s, base.n_recent, swaps=swaps, ref=base, rows=(base.r, base.rp))


def decompose_5v5(base, team, y_out, x_in):
    """Exact 5v5 decomposition (xG per game) of X replacing Y in `team`'s recent deployment."""
    r, inp = base.r, base.inp
    eff, U, k = inp["eff"], inp.get("U"), inp.get("k", 4)
    at, dt = base._att_def(r)
    recent = base._is_recent
    g = r.game.values
    w = r.dur.values.astype(float)
    mu = np.where(r.home.values == 1, base.ls["mu"][1], base.ls["mu"][0])
    T5 = base.ls["T5"]

    def x_of(rr):
        x = player_part(rr, eff)
        return x + (synergy(rr, U, np.ones(k)) if U is not None else 0.0)

    out = {}
    # offence: rows where team attacks with Y
    m_team = (at == team) & recent(at, g)
    has = m_team & np.fromiter((y_out in a for a in r.off.values), bool, len(r))
    if has.any():
        rr = r[has].reset_index(drop=True)
        rs = rr.assign(off=[np.array([x_in if p == y_out else p for p in a], dtype=np.int64) for a in rr.off])
        x = x_of(rr)
        dlt = eff.off.get(x_in, 0.0) - eff.off.get(y_out, 0.0)
        df = (synergy(rs, U, np.ones(k)) - synergy(rr, U, np.ones(k))) if U is not None else 0.0
        m_ = mu[has]
        terms = np.c_[m_ * dlt, m_ * (np.exp(x) * np.expm1(dlt) - dlt), m_ * np.exp(x + dlt) * np.expm1(df)]
        out["off"] = (w[has] @ terms) / w[m_team].sum() * T5 / 60
    else:
        out["off"] = np.zeros(3)
    # defence: rows where team defends with Y (no defensive chemistry)
    m_team = (dt == team) & recent(dt, g)
    has = m_team & np.fromiter((y_out in a for a in r.dfn.values), bool, len(r))
    if has.any():
        rr = r[has].reset_index(drop=True)
        y = x_of(rr)
        dd = eff.dfn.get(x_in, 0.0) - eff.dfn.get(y_out, 0.0)
        m_ = mu[has]
        terms = np.c_[-m_ * dd, m_ * (np.exp(y) * np.expm1(-dd) + dd)]
        out["def"] = (w[has] @ terms) / w[m_team].sum() * T5 / 60       # change in xG AGAINST (negative = better)
    else:
        out["def"] = np.zeros(2)
    o, d = out["off"], out["def"]
    return pd.Series(dict(off_individual=o[0], off_amplification=o[1], off_chemistry=o[2],
                          def_individual=-d[0], def_amplification=-d[1],
                          total_5v5=o.sum() - d.sum()))


def impact(base, swaps, s, st0=None, fut=None, NS=10_000, seed=0, tau=None):
    """Effect of `swaps` ({team: {out: in}}) on team strengths, with the 5v5 decomposition of every swap and,
    if current standings st0 and remaining games fut are given, on expected points and playoff odds
    (same random numbers in both simulations, so the differences are not noise from the draws).

    Returns dict(cf = counterfactual TeamModel, teams = rating changes, decomposition, sim = standings changes).
    """
    cf = counterfactual(base, swaps, s)
    rb, rc = base.rating(), cf.rating()
    teams = (rc - rb).loc[sorted(swaps)].add_prefix("d_")
    teams["GD_per_game_before"] = rb.GD_per_game.reindex(teams.index)
    dec = pd.DataFrame({(T, y, x): decompose_5v5(base, T, y, x) for T, m in swaps.items() for y, x in m.items()}).T
    dec.index.names = ["team", "out", "in"]
    out = dict(cf=cf, teams=teams, decomposition=dec)
    if st0 is not None and fut is not None:
        p0 = simulate(st0, fut, base, NS, seed, tau=tau)
        p1 = simulate(st0, fut, cf, NS, seed, tau=tau)
        out["sim"] = pd.DataFrame(dict(exp_pts=p0.mean(0), d_exp_pts=p1.mean(0) - p0.mean(0),
                                       playoff=playoff_probs(p0, st0), d_playoff=playoff_probs(p1, st0) - playoff_probs(p0, st0)),
                                  index=st0.index)
    return out


# ----------------------------------------------------------------------------- trades as roster changes

KEYS = ("O5", "D5", "OP", "DP", "F", "G", "PD", "PT")
ANCHOR = "team"    # "team": s_obs + s(after) - s(before); "league": s(after) minus league-wide offsets


def coach_offsets(base, pos, use=None, limits=None, br=None):
    """League-wide offsets of the coach deployment (no moves, every team) vs the measured strengths of `base`:
    deploy.league_offsets of the unanchored strengths (ANCHOR = 'league')."""
    use = deploy.usage(base, pos) if use is None else use
    br = deploy.with_replacement(base, use) if br is None else br
    deploy.set_gate(base, br)                                  # config.SYNERGY_GATE
    sts = {}
    for T in base.teams:
        try:
            b0 = deploy.redeploy(base, T, pos, use=use, before=deploy.from_recent(base, T, pos), limits=limits)
            sts[T] = deploy.strengths(br, b0)
        except Exception:                                    # unusual roster: left out of the league mean
            continue
    return deploy.league_offsets(base, sts)


def roster_trade(base, moves, pos, st0=None, fut=None, NS=10_000, seed=0, tau=None, dressed=None, use=None,
                 limits=None, unavailable=None, mode="coach", n_restarts=4, keep_composition=True, dress_by="usage",
                 anchor=None, offsets=None):
    """Effect of roster changes `moves` = {team: dict(out=[ids], in=[ids])} (any numbers, any positions).

    Each team is redeployed in coach mode (deploy.redeploy: dressing to 12F / 6D, rank cascade into lines,
    pairs, PP / PK units, goalie starts; replacement-level call-ups if the roster is short). Strengths are anchored on the factual ones:
        s_trade = s_obs + [s_dep(after) - s_dep(before)],
    so only the change in deployment counts, not the level gap between the stylized and actual deployment.
    `dressed` = {team: set of skaters} imposes dressing decisions; `unavailable` = {team: [ids]} (injuries).
    The pre-trade deployment goes through the same dressing rule (no moves), so a player missing from the last
    game (injury, rest) or an incomplete game counts on both sides, not as trade value.
    mode='optimal': both rosters (before and after) are deployed optimally (deploy.optimize) -- the trade's value
    if the team were deployed as well as the model can, net of the coaching gap (which would otherwise count).

    anchor='league' (default: module ANCHOR): s_trade = s_dep(after) - league offsets (coach_offsets, or `offsets`).

    Returns dict(model, teams = rating changes, deployments = {team: (before, after)}, sim if st0 / fut)."""
    anchor = ANCHOR if anchor is None else anchor
    use = deploy.usage(base, pos) if use is None else use
    br = deploy.with_replacement(base, use)                    # knows replacement-level call-ups (IDs < 0)
    deploy.set_gate(base, br)                                  # config.SYNERGY_GATE
    if anchor == "league" and offsets is None:
        offsets = coach_offsets(base, pos, use, limits, br)
    m, deps = base, {}
    for T, mv in moves.items():
        coach0 = deploy.from_recent(base, T, pos)
        kw = dict(use=use, before=coach0, limits=limits, unavailable=(unavailable or {}).get(T, ()), dress_by=dress_by)
        before = deploy.redeploy(base, T, pos, **kw)                 # same dressing rule, no moves: absences of
        after = deploy.redeploy(base, T, pos, mv.get("out", ()), mv.get("in", ()),   # the last game cancel out
                                dressed=(dressed or {}).get(T), **kw)
        if mode == "optimal":                                        # optimal before AND after: the trade's
            after = deploy.optimize(base, after, pos, use, limits, keep_composition, n_restarts, seed,
                                    dep_ref=before, br=br)[0]        # value net of the coaching gap
            before = deploy.optimize(base, before, pos, use, limits, keep_composition, n_restarts, seed,
                                     dep_ref=before, br=br)[0]
        sb, sa = deploy.strengths(br, before), deploy.strengths(br, after)
        st = {}
        if anchor == "league":
            st = deploy.apply_offsets({k: v for k, v in sa.items() if k in KEYS and getattr(base, k, None) is not None
                                       and np.isfinite(v)}, offsets)
        for k in ([] if anchor == "league" else KEYS):
            obs = getattr(base, k, None)
            if obs is not None and k in sa and k in sb and np.isfinite(sa[k]) and np.isfinite(sb[k]) and sb[k] != 0:
                st[k] = obs[T] + (sa[k] - sb[k]) if k in ("O5", "D5", "OP", "DP") else obs[T] * sa[k] / sb[k]
        m = deploy.with_deployment(m, None, st, team=T)
        deps[T] = (before, after)
    rb, rc = base.rating(), m.rating()
    teams = (rc - rb).loc[sorted(moves)].add_prefix("d_")
    teams["GD_per_game_before"] = rb.GD_per_game.reindex(teams.index)
    res = dict(model=m, teams=teams, deployments=deps)
    if st0 is not None and fut is not None:
        p0 = simulate(st0, fut, base, NS, seed, tau=tau)
        p1 = simulate(st0, fut, m, NS, seed, tau=tau)
        res["sim"] = pd.DataFrame(dict(exp_pts=p0.mean(0), d_exp_pts=p1.mean(0) - p0.mean(0),
                                       playoff=playoff_probs(p0, st0),
                                       d_playoff=playoff_probs(p1, st0) - playoff_probs(p0, st0)), index=st0.index)
    return res
