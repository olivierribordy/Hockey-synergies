"""Team strengths from player ratings, season simulation and standings projections.

Each team is summarized by its recent deployment (last `n_recent` games): TOI-weighted, over its stints,
  O = log mean exp(sum_off o_i + f_r)    (5v5 offence, chemistry included),
  D = -log mean exp(-sum_def d_j)        (5v5 defence),
the same for PP / PK units, finishing F = mean of e^phi (weighted by TOI x shot rate) and the goalie mixture
G = mean over recent starts of e^-gamma. All components are centred on the league (log scale) or normalized
to mean 1, so the "average team" is the league mean. For a game h (home) vs a (away):
  lam_h = c [mu5_home e^{O5_h - D5_a} T5 + mu_pp e^{OP_h - DP_a} T_PP] F_h G_a + other_home,
with c calibrated so that predicted goals match the games already played. Ties are drawn with the observed
OT rate tau (modulated per game by the Skellam tie probability); OT/SO winner with prob lam_h / (lam_h + lam_a).
"""
import time

import numpy as np
import pandas as pd
import requests
from scipy.stats import skellam

from . import config, penalties
from .evaluate import league_stats, starters
from .finishing import L_FIN, L_FIN_G_FX, fit_fin_years
from .fm import fit_ll_fm, synergy
from .meta import season_scores
from .rapm import L0, L1, fit_ll, l0_5v5, forecast_effects, forecast_effects_prior, forecast_vals, player_part
from .rows import load_ev2, load_pp, read_stints
from .special import L_PP, fit_pp

API = "https://api-web.nhle.com/v1"


# ----------------------------------------------------------------------------- NHL schedule / standings

def schedule(S, refresh=False):
    """All regular-season games of season S from the club schedules: index game, columns date, state, home, away.
    Kept in memory per season (refresh=True to re-download, e.g. for game states of the current season)."""
    if refresh or S not in _SCHED:
        _SCHED[S] = _schedule(S)
    return _SCHED[S].copy()


_SCHED = {}


def _schedule(S):
    date = f"{S + 1}-01-15"
    if date >= pd.Timestamp.today().strftime("%Y-%m-%d"):     # current season: that date is in the future
        date = "now"
    teams = [x["teamAbbrev"]["default"] for x in
             requests.get(f"{API}/standings/{date}", timeout=20).json()["standings"]]
    if not teams:
        raise RuntimeError(f"no teams in standings/{date}")
    sess, out = requests.Session(), {}
    for t in teams:
        for gm in sess.get(f"{API}/club-schedule-season/{t}/{S}{S + 1}", timeout=20).json().get("games", []):
            if gm.get("gameType") == 2:
                out[gm["id"]] = (gm["gameDate"], gm.get("gameState"), gm["homeTeam"]["abbrev"], gm["awayTeam"]["abbrev"])
        time.sleep(0.1)
    return (pd.DataFrame([(g, *v) for g, v in out.items()], columns=["game", "date", "state", "home", "away"])
            .set_index("game").sort_index())


def standings(date=None):
    """Standings now (date=None) or at a date 'YYYY-MM-DD': pts, gp, otl, gf, ga, div, conf, clinch."""
    js = requests.get(f"{API}/standings/{date or 'now'}", timeout=20).json()["standings"]
    if not js:
        raise RuntimeError(f"no standings for {date or 'now'} (off-season date?)")
    return pd.DataFrame([dict(team=x["teamAbbrev"]["default"], pts=x["points"], gp=x["gamesPlayed"],
                              otl=x["otLosses"], gf=x["goalFor"], ga=x["goalAgainst"],
                              div=x.get("divisionAbbrev"), conf=x.get("conferenceAbbrev"),   # 2020-21: no conferences
                              clinch=x.get("clinchIndicator"))
                         for x in js]).set_index("team")


def last_game(S, cutoff, sch=None):
    """ID of the last regular-season game of season S played on or before `cutoff` ('YYYY-MM-DD')."""
    sch = schedule(S) if sch is None else sch
    return int(sch.index[sch.date <= cutoff].max())


def playoff_mask(tot, stand, T_idx):
    """Playoff qualification per simulation (rows): top 3 per division + 2 wild cards per conference."""
    made = np.zeros_like(tot, bool)
    ar = np.arange(tot.shape[0])[:, None]
    for conf, cg in stand.groupby("conf"):
        cidx = np.array([T_idx[t] for t in cg.index])
        for div, dg in cg.groupby("div"):
            didx = np.array([T_idx[t] for t in dg.index])
            made[ar, didx[np.argsort(-tot[:, didx], axis=1)[:, :3]]] = True
        sub = np.where(made[:, cidx], -np.inf, tot[:, cidx])
        made[ar, cidx[np.argsort(-sub, axis=1)[:, :2]]] = True
    return made


# ----------------------------------------------------------------------------- player-rating inputs

def _season_slice(keys, vals, S):
    """Values of season S from key-indexed arrays -> Series by player."""
    keys, vals = np.asarray(keys), np.asarray(vals)
    m = config.key_season(keys) == S
    return pd.Series(vals[m], index=config.key_player(keys[m]))


def inputs_final(S, mfit, ppfit, finfit, penfit=None, pos=None):
    """Inputs from the final model fitted on all seasons (current-season projections).

    mfit: fm.fit_ll_fm output; ppfit: special.fit_pp output; finfit: finishing.fit_finishing output;
    penfit: penalties.fit_all output and pos: positions (both optional: team PP time from penalty rates).
    """
    e = mfit["eff"]
    return dict(eff=pd.DataFrame(dict(off=_season_slice(e.key, e.off, S), dfn=_season_slice(e.key, e.dfn, S))),
                U=mfit["U"], k=mfit["U"].shape[1],
                phi=_season_slice(finfit["phi"].key, finfit["phi"].phi, S),
                gam=_season_slice(finfit["gam"].key, finfit["gam"].gam, S),
                dev_o=_season_slice(ppfit["ko"], ppfit["dev_o"], S), dev_d=_season_slice(ppfit["kd"], ppfit["dev_d"], S),
                k_o=ppfit["k_o"], k_d=ppfit["k_d"],
                pen=None if penfit is None else penalties.rate_inputs(penfit["fits"], S, "current"), pos=pos)


def inputs_origin(S, s, chemistry=True, k=4, kappa=0.8, L_FIN=L_FIN, L_PP=L_PP, pos=None, info=None, L_FIN_G=L_FIN_G_FX):
    """Inputs fitted on seasons < S only and forecast to S (backtests): 5v5 (log link, + chemistry),
    PP/PK with that origin's 5v5 prior, finishing / goalies, and (if pos is given) penalty rates.
    info (meta.player_info): age drift and rookie prior in the 5v5 model and its forecast.
    s: shot table with goalies."""
    train = list(range(config.FIRST_SEASON, S))
    if chemistry:
        m = fit_ll_fm(train, k=k, mu_rel=kappa, info=info)
        eff5, U = m["eff"], m["U"]
    else:
        eff5, U = fit_ll(train, info=info), None
    fx5 = _forecast5(eff5, S, info)
    pp = fit_pp(train, eff5, *L_PP)
    ks, phv, kg, gav = fit_fin_years(s, train, *L_FIN, *L_FIN_G)
    return dict(eff=fx5, U=U, k=k,
                phi=forecast_vals(ks, phv, S, *L_FIN), gam=forecast_vals(kg, gav, S, *L_FIN_G),
                dev_o=forecast_vals(pp["ko"], pp["dev_o"], S, *L_PP), dev_d=forecast_vals(pp["kd"], pp["dev_d"], S, *L_PP),
                k_o=pp["k_o"], k_d=pp["k_d"], pen=_pen_inputs(train, S, pos, "forecast"), pos=pos)


def _forecast5(eff5, S, info):
    """5v5 forecast to S: with the age / rookie prior if it was fitted, plain rho_g otherwise."""
    if info is not None and "prior" in eff5.attrs:
        return forecast_effects_prior(eff5, S, info, eff5.attrs["prior"], l0_5v5(), L1)
    return forecast_effects(eff5, S, l0_5v5(), L1)


def inputs_inseason(S, s, upto, chemistry=True, k=4, kappa=0.8, L_FIN=L_FIN, L_PP=L_PP, pos=None, info=None,
                    L_FIN_G=L_FIN_G_FX):
    """Inputs refitted on seasons < S PLUS the games of season S with ID <= upto (projections at a cutoff).

    Players with games in S before the cutoff get their (smoothed) season-S effect; the others get the
    forecast from their last earlier season, as in inputs_origin. s: shot table with goalies.
    """
    years = list(range(config.FIRST_SEASON, S + 1))
    if chemistry:
        m = fit_ll_fm(years, k=k, mu_rel=kappa, upto=upto, info=info)
        eff5, U = m["eff"], m["U"]
    else:
        eff5, U = fit_ll(years, upto=upto, info=info), None
    fx5 = _forecast5(eff5, S, info)
    eff = pd.DataFrame(dict(off=_season_slice(eff5.key, eff5.off, S), dfn=_season_slice(eff5.key, eff5.dfn, S)))
    eff = eff.combine_first(fx5)

    pp = fit_pp(years, eff5, *L_PP, upto=upto)
    cur_or_fx = lambda keys, vals, lams: _season_slice(keys, vals, S).combine_first(forecast_vals(keys, vals, S, *lams))
    s_cut = s[(s.season < S) | ((s.season == S) & (s.game <= upto))]
    ks, phv, kg, gav = fit_fin_years(s_cut, years, *L_FIN, *L_FIN_G)
    return dict(eff=eff, U=U, k=k,
                phi=cur_or_fx(ks, phv, L_FIN), gam=cur_or_fx(kg, gav, L_FIN_G),
                dev_o=cur_or_fx(pp["ko"], pp["dev_o"], L_PP), dev_d=cur_or_fx(pp["kd"], pp["dev_d"], L_PP),
                k_o=pp["k_o"], k_d=pp["k_d"], pen=_pen_inputs(years, S, pos, "current", upto), pos=pos)


def _pen_inputs(years, S, pos, mode, upto=None):
    """Penalty-rate inputs fitted on `years` (None if pos is None)."""
    if pos is None:
        return None
    c = penalties.counts(years, upto=upto)
    fits = {k: penalties.fit(c, pos, k, *penalties.L_PEN[k]) for k in ("drawn", "taken")}
    return penalties.rate_inputs(fits, S, mode)


# ----------------------------------------------------------------------------- team model

class TeamModel:
    """Team strengths of season S from player ratings `inp`, using the deployment of the games in `played`
    (DataFrame indexed by game ID with home, away, hs, as_; typically meta.season_scores, cut at a date).
    s: shot table (season, strength, shooter, game) for the shot-rate weights of finishing."""

    def __init__(self, S, inp, played, s, n_recent=15, swaps=None, ref=None, rows=None):
        """swaps: {team: {old player: new player}} -- counterfactual deployment where the new player takes the old
        one's place (ice time, linemates, PP / PK units, starts if goalies) in that team's games.
        ref: a TeamModel of the same season whose league centring and calibration are reused (so that the
        counterfactual is compared on the same scale). rows: (r, rp) already loaded, to avoid reloading."""
        self.S, self.inp, self.played = S, inp, played.sort_index()
        self.swaps, self.ref = swaps or {}, ref
        self.n_recent = n_recent
        g = set(self.played.index)
        self.teams = sorted(set(self.played.home) | set(self.played.away))
        self.recent = {t: set(self.played.index[(self.played.home == t) | (self.played.away == t)][-n_recent:])
                       for t in self.teams}
        if rows is None:
            r = load_ev2([S], "xg")
            rp = load_pp([S])
            rows = (r[r.game.isin(g)].reset_index(drop=True), rp[rp.game.isin(g)].reset_index(drop=True))
        self.r, self.rp = (self._swap_rows(x) for x in rows)
        self._cen = {}
        self._strengths(s)
        self._penalties()
        self._constants()

    def _center(self, key, ser, log=True):
        """League centring (log scale: subtract the mean; ratio scale: divide by it), with the reference's means."""
        m = self.ref._cen[key] if self.ref is not None else ser.mean()
        self._cen[key] = m
        return ser - m if log else ser / m

    def _swap_rows(self, rr):
        """Apply self.swaps to the off / dfn lists of the rows where the team attacks / defends."""
        if not self.swaps:
            return rr
        rr = rr.copy()
        at, dt = self._att_def(rr)
        for col, team in (("off", at), ("dfn", dt)):
            vals = rr[col].values.copy()
            for T, m in self.swaps.items():
                for i in np.where(team == T)[0]:
                    vals[i] = np.array([m.get(int(p), p) for p in vals[i]], dtype=np.int64)
            rr[col] = vals
        return rr

    def _is_recent(self, ta, ga):
        return np.fromiter((g in self.recent.get(t, ()) for t, g in zip(ta, ga)), bool, len(ga))

    def _att_def(self, rr):
        h, a = rr.game.map(self.played.home).values, rr.game.map(self.played.away).values
        return np.where(rr.home.values == 1, h, a), np.where(rr.home.values == 1, a, h)

    def _od(self, rr, off_r, d_r):
        at, dt = self._att_def(rr)
        g, w = rr.game.values, rr.dur.values.astype(float)
        ma, md = self._is_recent(at, g), self._is_recent(dt, g)
        off_r, d_r = np.asarray(off_r), np.asarray(d_r)
        O = np.log(pd.Series(w[ma] * np.exp(off_r[ma])).groupby(at[ma]).sum() / pd.Series(w[ma]).groupby(at[ma]).sum())
        D = -np.log(pd.Series(w[md] * np.exp(-d_r[md])).groupby(dt[md]).sum() / pd.Series(w[md]).groupby(dt[md]).sum())
        return O, D

    def _strengths(self, s):
        inp, r, rp = self.inp, self.r, self.rp
        eff = inp["eff"]
        off5 = player_part(r, pd.DataFrame(dict(off=eff.off, dfn=0.0)))
        if inp.get("U") is not None:
            off5 = off5 + synergy(r, inp["U"], np.ones(inp.get("k", 4)))
        d5 = -player_part(r, pd.DataFrame(dict(off=0.0, dfn=eff.dfn)))
        O5, D5 = self._od(r, off5, d5)
        self.O5, self.D5 = self._center("O5", O5), self._center("D5", D5)
        tot_o = (inp["k_o"] * eff.off).add(inp["dev_o"], fill_value=0)
        tot_d = (inp["k_d"] * eff.dfn).add(inp["dev_d"], fill_value=0)
        self.tot_o, self.tot_d = tot_o, tot_d                 # total PP / PK effects (deployment model)
        offp = player_part(rp, pd.DataFrame(dict(off=tot_o, dfn=0.0)).fillna(0))
        dp = -player_part(rp, pd.DataFrame(dict(off=0.0, dfn=tot_d)).fillna(0))
        OP, DP = self._od(rp, offp, dp)
        self.OP, self.DP = self._center("OP", OP), self._center("DP", DP)

        # finishing: e^phi over recent attacking 5v5 stints, weighted by TOI x shot rate (games played only)
        toi = (pd.DataFrame(dict(player=r.off, t=r.dur)).explode("player").astype({"player": np.int64})
               .groupby("player").t.sum())
        sh = s[(s.season == self.S) & (s.strength == "5v5") & s.game.isin(set(self.played.index))].shooter.value_counts()
        srate, mrate = (sh / toi).dropna(), sh.sum() / toi.sum()
        self.srate, self.mrate = srate, mrate                 # 5v5 shots per second of TOI (deployment model)
        lens = r.off.map(len).values
        rows = np.repeat(np.arange(len(r)), lens)
        pl = np.concatenate(r.off.values)
        at, _ = self._att_def(r)
        at_r, g_r = at[rows], r.game.values[rows]
        m = self._is_recent(at_r, g_r)
        w = (r.dur.values[rows] * srate.reindex(pl).fillna(mrate).values)[m]
        F = (pd.Series(w * np.exp(inp["phi"].reindex(pl[m]).fillna(0).values)).groupby(at_r[m]).sum()
             / pd.Series(w).groupby(at_r[m]).sum())
        self.F = self._center("F", F, log=False)

        # goalies: mixture over recent starts
        stt = starters(self.S)
        gs = pd.concat([pd.DataFrame(dict(team=self.played.home.reindex(stt[1].index).values, game=stt[1].index,
                                          g=stt[1].values)),
                        pd.DataFrame(dict(team=self.played.away.reindex(stt[0].index).values, game=stt[0].index,
                                          g=stt[0].values))], ignore_index=True)
        gs = gs[[gm in self.recent.get(t, ()) for t, gm in zip(gs.team, gs.game)]].copy()
        for T, m in self.swaps.items():
            k = (gs.team == T).values
            gs.loc[k, "g"] = [m.get(int(p), p) for p in gs.g.values[k]]
        self.starts = gs.groupby("team").g.value_counts(normalize=True)   # goalie share of recent starts
        G = gs.assign(f=np.exp(-gs.g.map(inp["gam"]).fillna(0))).groupby("team").f.mean()
        self.G = self._center("G", G, log=False)

    def _penalties(self):
        """Expected weighted penalties drawn / taken per game by each team (recent deployment, pre-game TOI)."""
        self.PD = self.PT = None
        pen, pos = self.inp.get("pen"), self.inp.get("pos")
        if pen is None or pos is None:
            return
        st = read_stints(self.S)
        st = st[st.game.isin(set(self.played.index))]
        e = pd.concat([st[["game", c_, "dur"]].rename(columns={c_: "player"}).assign(home=h)
                       for c_, h in (("H", 1), ("A", 0))]).explode("player").dropna(subset=["player"])
        e = e.astype({"player": np.int64}).groupby(["game", "player", "home"]).dur.sum().div(3600).reset_index()
        e["team"] = np.where(e.home == 1, e.game.map(self.played.home), e.game.map(self.played.away))
        e = e[[g in self.recent.get(t, ()) for t, g in zip(e.team, e.game)]].copy()
        for T, m in self.swaps.items():
            k = (e.team == T).values
            e.loc[k, "player"] = [m.get(int(p), p) for p in e.player.values[k]]
        p_ = e.player.map(pos)
        e = e[p_.isin(["F", "D"]).values]
        isD = (e.player.map(pos) == "D").values
        ng = e.groupby("team").game.nunique()
        for kind, attr in (("drawn", "PD"), ("taken", "PT")):
            r = pen[kind]
            lam = np.exp(r["c0"] + r["cD"] * isD + r["delta"].reindex(e.player.values).fillna(0).values)
            setattr(self, attr, pd.Series(e.dur.values * lam).groupby(e.team.values).sum() / ng)
        self._cen["PD"] = self.ref._cen["PD"] if self.ref is not None else self.PD.mean()
        self._cen["PT"] = self.ref._cen["PT"] if self.ref is not None else self.PT.mean()

    def T_PP_of(self, h, a):
        """PP minutes of h against a: m * (drawn by h + taken by a) / 2, rescaled to the league mean."""
        if self.PD is None:
            return self.T_PP
        mD, mT = self._cen["PD"], self._cen["PT"]
        n = 0.5 * (self.PD.get(h, mD) + self.PT.get(a, mT))
        return self.T_PP * n / (0.5 * (mD + mT))

    def _constants(self):
        """League constants from the played games, and the level calibration c (copied from ref if given)."""
        if self.ref is not None:
            for k in ("ls", "base_pp", "T_PP", "other", "c"):
                setattr(self, k, getattr(self.ref, k))
            return
        self.ls = ls = league_stats(self.S, self.played.index)
        rp = self.rp
        self.base_pp = 3600 * rp.y.sum() / rp.dur.sum()
        self.T_PP = rp.dur.sum() / 60 / (2 * self.r.game.nunique())
        self.other = ls["goals"] - ls["x5"] - self.base_pp * self.T_PP / 60        # [home, away]
        pred = np.array([sum(self.lam_raw(h, a)) for h, a in zip(self.played.home, self.played.away)])
        obs = (self.played.hs + self.played.as_).values
        self.c = (obs.mean() - self.other.sum()) / pred.mean()

    def lam_raw(self, h, a):
        """5v5 + PP expected goals (home, away) before calibration and without 'other' goals."""
        ls = self.ls
        xh = (ls["mu"][1] * np.exp(self.O5.get(h, 0) - self.D5.get(a, 0)) * ls["T5"] / 60
              + self.base_pp * np.exp(self.OP.get(h, 0) - self.DP.get(a, 0)) * self.T_PP_of(h, a) / 60) \
            * self.F.get(h, 1) * self.G.get(a, 1)
        xa = (ls["mu"][0] * np.exp(self.O5.get(a, 0) - self.D5.get(h, 0)) * ls["T5"] / 60
              + self.base_pp * np.exp(self.OP.get(a, 0) - self.DP.get(h, 0)) * self.T_PP_of(a, h) / 60) \
            * self.F.get(a, 1) * self.G.get(h, 1)
        return xh, xa

    def lam(self, h, a):
        """Expected goals (home, away) of a game between teams h (home) and a (away)."""
        xh, xa = self.lam_raw(h, a)
        return self.c * xh + self.other[0], self.c * xa + self.other[1]

    def rating(self):
        """Per team: component strengths and GD_per_game, the expected goal differential per game against the
        league-average team on neutral ice (average of home and away)."""
        avg = "__AVG__"
        rows = {}
        for t in self.teams:
            h1, a1 = self.lam(t, avg)
            h2, a2 = self.lam(avg, t)
            rows[t] = dict(O5=self.O5.get(t, 0), D5=self.D5.get(t, 0), OPP=self.OP.get(t, 0), DPK=self.DP.get(t, 0),
                           PEN_D=np.nan if self.PD is None else self.PD.get(t) / self._cen["PD"],
                           PEN_T=np.nan if self.PT is None else self.PT.get(t) / self._cen["PT"],
                           F=self.F.get(t, 1), G=self.G.get(t, 1), GD_per_game=0.5 * ((h1 - a1) + (a2 - h2)))
        return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------- simulation

def ot_rate(st0):
    """Share of games decided in OT / SO so far (from overtime losses in the standings)."""
    return st0.otl.sum() / (st0.gp.sum() / 2)


def ot_rate_shrunk(st0, S, n0=400):
    """OT rate shrunk toward the previous season's final rate tau_prev:
    tau = (n tau_obs + n0 tau_prev) / (n + n0), n = games played so far. n0 ~ tau(1-tau) / var(true season rate)."""
    prev = standings(schedule(S - 1).date.max())                     # final standings of season S-1
    n = st0.gp.sum() / 2
    return (n * ot_rate(st0) + n0 * ot_rate(prev)) / (n + n0)


class BlockModel:
    """Team strengths that change during the season (injuries, returns): for team T and game g, the strengths
    block_st[T][game_block[T][g]] (dicts over O5, D5, OP, DP, F, G, PD, PT) replace the base model's; any
    component or game not given keeps the base value. Rates use exactly TeamModel.lam's formula."""
    KEYS = ("O5", "D5", "OP", "DP", "F", "G", "PD", "PT")

    def __init__(self, base, game_block=None, block_st=None):
        self.base, self.game_block, self.block_st = base, game_block or {}, block_st or {}
        self.teams = base.teams

    def _st(self, T, g):
        b = self.game_block.get(T, {}).get(g)
        return {} if b is None else self.block_st[T][b]

    def _get(self, T, st, k, default):
        if k in st and st[k] is not None and np.isfinite(st[k]):
            return st[k]
        ser = getattr(self.base, k, None)
        return default if ser is None else ser.get(T, default)

    def lam_game(self, g, h, a):
        """Expected goals (home, away) of game g between h and a."""
        m, ls = self.base, self.base.ls
        sh, sa = self._st(h, g), self._st(a, g)
        v = lambda T, st, k, d: self._get(T, st, k, d)
        if m.PD is None:
            tpp = lambda x, sx, y, sy: m.T_PP
        else:
            mD, mT = m._cen["PD"], m._cen["PT"]
            tpp = lambda x, sx, y, sy: m.T_PP * 0.5 * (v(x, sx, "PD", mD) + v(y, sy, "PT", mT)) / (0.5 * (mD + mT))
        xh = (ls["mu"][1] * np.exp(v(h, sh, "O5", 0) - v(a, sa, "D5", 0)) * ls["T5"] / 60
              + m.base_pp * np.exp(v(h, sh, "OP", 0) - v(a, sa, "DP", 0)) * tpp(h, sh, a, sa) / 60) \
            * v(h, sh, "F", 1) * v(a, sa, "G", 1)
        xa = (ls["mu"][0] * np.exp(v(a, sa, "O5", 0) - v(h, sh, "D5", 0)) * ls["T5"] / 60
              + m.base_pp * np.exp(v(a, sa, "OP", 0) - v(h, sh, "DP", 0)) * tpp(a, sa, h, sh) / 60) \
            * v(a, sa, "F", 1) * v(h, sh, "G", 1)
        return m.c * xh + m.other[0], m.c * xa + m.other[1]

    def rating(self):
        return self.base.rating()


def team_blocks(fut, n_blocks):
    """For each team, its games of `fut` in order (by date if given, else by game ID) split into n_blocks blocks of
    (almost) equal length: {team: {game: block}}."""
    f = fut.sort_values("date") if "date" in fut else fut.sort_index()
    out = {}
    for T in set(f.home) | set(f.away):
        gs = f.index[(f.home == T) | (f.away == T)]
        out[T] = {g: min(i * n_blocks // max(len(gs), 1), n_blocks - 1) for i, g in enumerate(gs)}
    return out


def simulate(st0, fut, model, NS=10_000, seed=0, tau=None):
    """Final points (NS x teams, in st0 order) from current standings st0 and remaining games fut (home, away;
    indexed by game). model: TeamModel, or BlockModel (strengths varying by game)."""
    T_idx = {t: i for i, t in enumerate(st0.index)}
    if hasattr(model, "lam_game"):
        lh, la = map(np.array, zip(*[model.lam_game(g, h, a) for g, h, a in zip(fut.index, fut.home, fut.away)]))
    else:
        lh, la = map(np.array, zip(*[model.lam(h, a) for h, a in zip(fut.home, fut.away)]))
    tau = ot_rate(st0) if tau is None else tau
    p0, pH = skellam.pmf(0, lh, la), skellam.sf(0, lh, la)                  # P(D = 0), P(D > 0)
    tau_g = np.clip(p0 * tau / p0.mean(), 0, 0.5)
    rng = np.random.default_rng(seed)
    n = len(fut)
    u = rng.random((NS, n))
    tie = u < tau_g
    hw = np.where(tie, rng.random((NS, n)) < lh / (lh + la), u < tau_g + (1 - tau_g) * pH / (1 - p0))
    Hm, Am = np.zeros((n, len(T_idx))), np.zeros((n, len(T_idx)))
    Hm[np.arange(n), fut.home.map(T_idx).values] = 1
    Am[np.arange(n), fut.away.map(T_idx).values] = 1
    return st0.pts.values + np.where(hw, 2, tie.astype(int)) @ Hm + np.where(~hw, 2, tie.astype(int)) @ Am


def playoff_probs(pts, st0, seed=2):
    """Playoff probability per team from simulated final points (ties broken at random)."""
    T_idx = {t: i for i, t in enumerate(st0.index)}
    tot = pts + np.random.default_rng(seed).random(pts.shape) * 1e-3
    return playoff_mask(tot, st0, T_idx).mean(0)


def season_length(st0, fut):
    """Games played + remaining per team (should be the season length for every team)."""
    return (st0.gp + fut.home.value_counts().reindex(st0.index).fillna(0)
            + fut.away.value_counts().reindex(st0.index).fillna(0))


def projection_table(st0, pts, model):
    """Expected points, 10th / 90th percentiles, playoff probability and GD_per_game, sorted by division."""
    proj = st0[["pts", "gp", "div", "conf"]].assign(
        exp_pts=pts.mean(0), p10=np.percentile(pts, 10, axis=0), p90=np.percentile(pts, 90, axis=0),
        playoff=playoff_probs(pts, st0), GD_per_game=model.rating().GD_per_game.reindex(st0.index))
    return proj.sort_values(["conf", "div", "exp_pts"], ascending=[True, True, False])


def project_current(S, inp, s, NS=10_000, n_recent=15, seed=0, tau_n0=None):
    """Projected final standings of the current season S -> (table, simulated points, TeamModel).
    Games not final yet (including live ones) count as remaining."""
    st0, sch = standings(), schedule(S, refresh=True)
    fut = sch[~sch.state.isin(["OFF", "FINAL"])]
    n = season_length(st0, fut)
    print(f"remaining games: {len(fut)},  games per team: {n.unique()}")
    model = TeamModel(S, inp, season_scores(S), s, n_recent)
    tau = ot_rate(st0) if tau_n0 is None else ot_rate_shrunk(st0, S, tau_n0)
    print(f"c = {model.c:.3f},  tau = {tau:.3f}")
    pts = simulate(st0, fut, model, NS, seed, tau=tau)
    return projection_table(st0, pts, model), pts, model


# ----------------------------------------------------------------------------- standings backtest

def baseline_samples(st0, n_games, pace, NS=10_000, seed=1):
    """Final points = current + R * pace + Gaussian noise of variance R * sigma_g^2 (per-game points variance)."""
    R = (n_games - st0.gp).values
    W, O = ((st0.pts - st0.otl) / 2).sum() / st0.gp.sum(), st0.otl.sum() / st0.gp.sum()
    sg2 = 4 * W + O - (2 * W + O) ** 2
    return st0.pts.values + R * pace + np.random.default_rng(seed).standard_normal((NS, len(st0))) * np.sqrt(R * sg2)


def baselines(st0, n_games, n0_pts=41, n0_gd=25, NS=10_000):
    """Raw points pace, regressed pace (n0 = (sigma_luck / sigma_talent)^2) and regressed goal differential
    (pace = league mean + beta GD/game, beta fitted across teams at the cutoff)."""
    m_bar = st0.pts.sum() / st0.gp.sum()
    gdpg = (st0.gf - st0.ga) / st0.gp
    beta = np.polyfit(gdpg, st0.pts / st0.gp, 1)[0]
    return {"pace_raw": baseline_samples(st0, n_games, (st0.pts / st0.gp).values, NS),
            "pace_reg": baseline_samples(st0, n_games, ((st0.pts + n0_pts * m_bar) / (st0.gp + n0_pts)).values, NS),
            "gd_reg": baseline_samples(st0, n_games, (m_bar + beta * gdpg * st0.gp / (st0.gp + n0_gd)).values, NS)}


def backtest_standings(S, cutoff, inp, s, NS=10_000, n_recent=15, eps=1e-3, seed=0, tau_n0=None):
    """Project season S from the state at `cutoff` ('YYYY-MM-DD') and score against the final standings.

    inp must not use games after the cutoff (inputs_origin, or inputs_inseason with upto = last game before it).
    tau_n0: if given, the OT rate is shrunk toward the previous season's (ot_rate_shrunk).
    Returns dict(metrics, paired, table, samples, model, per, playoff).
    paired: differences baseline - model of squared error and playoff log-loss (> 0: model better), mean +- SE.
    """
    sch = schedule(S)
    played_ids, fut = sch.index[sch.date <= cutoff], sch[sch.date > cutoff]
    st0, stF = standings(cutoff), standings(sch.date.max())
    n = season_length(st0, fut)
    print(f"games per team: {n.unique()},  mean gp at cutoff: {st0.gp.mean():.1f}")
    sc = season_scores(S)
    model = TeamModel(S, inp, sc[sc.index.isin(set(played_ids))], s, n_recent)
    tau = ot_rate(st0) if tau_n0 is None else ot_rate_shrunk(st0, S, tau_n0)
    print(f"c = {model.c:.3f},  tau = {tau:.3f}")
    cands = {"model": simulate(st0, fut, model, NS, seed, tau=tau), **baselines(st0, n.values, NS=NS)}

    y_pts = stF.pts.reindex(st0.index).values
    y_po = stF.clinch.reindex(st0.index).isin(["x", "y", "z", "p"]).values.astype(float)
    print(f"playoff teams in final standings: {int(y_po.sum())}")
    met, per, po = {}, {}, {}
    for k, v in cands.items():
        p = playoff_probs(v, st0).clip(eps, 1 - eps)
        po[k] = pd.Series(p, index=st0.index)
        se = (v.mean(0) - y_pts) ** 2
        ll = -(y_po * np.log(p) + (1 - y_po) * np.log(1 - p))
        per[k] = (se, ll)
        met[k] = dict(rmse=np.sqrt(se.mean()), mae=np.sqrt(se).mean(), po_logloss=ll.mean())
    nt = len(st0)
    paired = pd.DataFrame({k: dict(dMSE=(per[k][0] - per["model"][0]).mean(),
                                   dMSE_se=(per[k][0] - per["model"][0]).std(ddof=1) / np.sqrt(nt),
                                   dLL=(per[k][1] - per["model"][1]).mean(),
                                   dLL_se=(per[k][1] - per["model"][1]).std(ddof=1) / np.sqrt(nt))
                           for k in cands if k != "model"}).T
    table = st0[["pts", "gp"]].assign(final=y_pts, made=y_po, model=cands["model"].mean(0),
                                      pace_reg=cands["pace_reg"].mean(0), gd_reg=cands["gd_reg"].mean(0),
                                      err=cands["model"].mean(0) - y_pts,
                                      GD_per_game=model.rating().GD_per_game.reindex(st0.index))
    return dict(metrics=pd.DataFrame(met).T, paired=paired, table=table.sort_values("err"), samples=cands,
                model=model, per=per, playoff=pd.DataFrame(po))


def pool_backtests(results):
    """Pool several backtest_standings outputs (e.g. three seasons): RMSE, playoff log-loss and paired
    differences baseline - model with SE over all team-seasons."""
    keys = list(results[0]["per"])
    se = {k: np.concatenate([r["per"][k][0] for r in results]) for k in keys}
    ll = {k: np.concatenate([r["per"][k][1] for r in results]) for k in keys}
    n = len(se["model"])
    met = pd.DataFrame({k: dict(rmse=np.sqrt(se[k].mean()), po_logloss=ll[k].mean()) for k in keys}).T
    paired = pd.DataFrame({k: dict(dMSE=(se[k] - se["model"]).mean(), dMSE_se=(se[k] - se["model"]).std(ddof=1) / np.sqrt(n),
                                   dLL=(ll[k] - ll["model"]).mean(), dLL_se=(ll[k] - ll["model"]).std(ddof=1) / np.sqrt(n))
                           for k in keys if k != "model"}).T
    return met, paired
