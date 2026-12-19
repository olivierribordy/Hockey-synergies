"""Predictive validation: rolling-origin harness on stint rates (sections 12-17) and game backtests (24, v2).

Every model is fitted on seasons config.FIRST_SEASON ... S-1 only and evaluated on season S.
"""
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import logit
from scipy.stats import skellam

from . import config
from .config import prior_tag
from .finishing import L_FIN, L_FIN_G_FX, fit_fin_years
from .fm import fit_ll_fm, synergy
from .meta import game_teams, season_scores
from .rapm import L0, L1, fit_ll, fit_ps, forecast_effects, forecast_vals, player_part, residuals
from .rows import load_ev, load_ev2, load_pp, player_block, read_stints
from .special import L_PP, fit_pp
from .value import main_team


# ----------------------------------------------------------------------------- stint-rate harness

def gain(r, e0, e1, mask=None):
    """Weighted MSE reduction of residuals e1 vs e0, with SE from per-game sums."""
    m = np.ones(len(r), bool) if mask is None else mask
    d = pd.Series((r.dur.values * (e0 ** 2 - e1 ** 2))[m]).groupby(r.game.values[m]).sum()
    W = r.dur.values[m].sum()
    return d.sum() / W, d.std(ddof=1) * np.sqrt(len(d)) / W


def player_diag(r, e, net):
    """Per-player TOI (min), mean on-ice residuals (off, def, net) and QoT (mean net of the 4 teammates)."""
    players = np.unique(np.concatenate(r.off.values))
    pid = {p: k for k, p in enumerate(players)}
    P = len(players)
    Bo = player_block(r.off, pid, P, 0, 1.0)[:, :P]
    Bd = player_block(r.dfn, pid, P, 0, 1.0)[:, :P]
    t = r.dur.values.astype(float)
    nv = net.reindex(players).fillna(0).values
    To, Td = Bo.T @ t, Bd.T @ t
    off_res, def_res = (Bo.T @ (t * e)) / To, (Bd.T @ (t * e)) / Td
    qot = (Bo.T @ (t * (Bo @ nv)) - nv * To) / (4 * To)
    return pd.DataFrame(dict(toi=To / 60, off_res=off_res, def_res=def_res,
                             net_res=off_res - def_res, qot=qot), index=players)


class Harness:
    """Rolling-origin comparison of player models on hold-out stint rates.

    For each hold-out season s, ff(train_years, s) must return pp(r) -> player part of each row of r
    (additive scale, or log scale with resid=residuals_log). Residuals are stored in RES[name][(s, outcome)].
    carry=True uses the carryover rows (load_ev2), as in sections 16-17.
    """

    def __init__(self, seasons=(2023, 2024, 2025), carry=True):
        self.seasons, self.load = tuple(seasons), (load_ev2 if carry else load_ev)
        self.EV = {(s, o): self.load([s], o) for s in self.seasons for o in ("xg", "G")}
        self.RES = {"null": {k: residuals(r, 0.0) for k, r in self.EV.items()}}
        self.gt = game_teams([min(self.seasons) - 1, *self.seasons])
        self.MOVERS = {s: self.movers_for(s) for s in self.seasons}

    def movers_for(self, s):
        """Players whose main team differs between s-1 and s (>= 200 5v5 min in each)."""
        tA, oA = main_team(self.load([s - 1], "xg"), self.gt)
        tB, oB = main_team(self.EV[(s, "xg")], self.gt)
        both = tA.index.intersection(tB.index)
        both = both[(oA[both] >= 200) & (oB[both] >= 200)]
        return set(both[tA[both] != tB[both]])

    def run_model(self, name, ff, resid=residuals):
        self.RES[name] = {}
        for s in self.seasons:
            t0 = time.time()
            pp = ff(list(range(config.FIRST_SEASON, s)), s)(self.EV[(s, "xg")])          # same rows for both outcomes
            for o in ("xg", "G"):
                self.RES[name][(s, o)] = resid(self.EV[(s, o)], pp)
            print(f"{name}: origin {s} done ({time.time() - t0:.0f}s)")

    def pgain(self, a, b, o):
        """Pooled weighted-MSE gain of model b over model a, outcome o, with SE (per-game sums)."""
        parts, W = [], 0.0
        for s in self.seasons:
            r = self.EV[(s, o)]
            parts.append(pd.Series(r.dur.values * (self.RES[a][(s, o)] ** 2 - self.RES[b][(s, o)] ** 2))
                         .groupby(r.game.values).sum())
            W += r.dur.sum()
        d = pd.concat(parts)
        return d.sum() / W, d.std(ddof=1) * np.sqrt(len(d)) / W

    def mover_gain(self, a, b):
        """Pooled mover-score improvement of model b over model a (outcome xg), with SE over players."""
        parts, W = [], 0.0
        for s in self.seasons:
            r, mv = self.EV[(s, "xg")], list(self.MOVERS[s])
            da = player_diag(r, self.RES[a][(s, "xg")], pd.Series(dtype=float)).loc[mv]
            db = player_diag(r, self.RES[b][(s, "xg")], pd.Series(dtype=float)).loc[mv]
            parts.append(da.toi * (da.off_res ** 2 + da.def_res ** 2 - db.off_res ** 2 - db.def_res ** 2))
            W += da.toi.sum()
        d = pd.concat(parts)
        return d.sum() / W, d.std(ddof=1) * np.sqrt(len(d)) / W


def ff_additive(carry=True):
    """Additive smoothed model (section 11 / 16)."""
    def ff(train, season):
        fx = forecast_effects(fit_ps(train, "xg", L0, L1, carry=carry), season, L0, L1)
        return lambda r: player_part(r, fx)
    return ff


def ff_ll(train, season):
    """Log-link model (player part on the log scale; use resid=residuals_log)."""
    fx = forecast_effects(fit_ll(train), season, L0, L1)
    return lambda r: player_part(r, fx)


def ff_ll_prior(info):
    """Log-link model with age drift and rookie prior (use resid=residuals_log)."""
    from .rapm import forecast_effects_prior

    def ff(train, season):
        eff = fit_ll(train, info=info)
        fx = forecast_effects_prior(eff, season, info, eff.attrs["prior"], L0, L1)
        print(f"  prior {season}: " + ", ".join(f"{k}={np.round(v, 4)}" for k, v in eff.attrs["prior"].items()))
        return lambda r: player_part(r, fx)
    return ff


def ff_llfm_recent(kappa, n_recent, k=4, info=None):
    """Log link + chemistry where the style vectors come from the last n_recent training seasons only
    (individual effects from all training seasons). Tests whether old chemistry should be forgotten."""
    from .rapm import forecast_effects_prior

    def ff(train, season):
        m_all = fit_ll_fm(train, k=k, mu_rel=kappa, info=info)
        U = m_all["U"] if n_recent >= len(train) else fit_ll_fm(train[-n_recent:], k=k, mu_rel=kappa, info=info)["U"]
        eff = m_all["eff"]
        fx = (forecast_effects_prior(eff, season, info, eff.attrs["prior"], L0, L1) if info is not None
              else forecast_effects(eff, season, L0, L1))
        return lambda r: player_part(r, fx) + synergy(r, U, np.ones(k))
    return ff


def ff_llfm_rel(kappa, k=4):
    """Log link + chemistry with mu_U = kappa x (k-th activation threshold of each origin)."""
    def ff(train, season):
        m = fit_ll_fm(train, k=k, mu_rel=kappa)
        fx = forecast_effects(m["eff"], season, L0, L1)
        return lambda r: player_part(r, fx) + synergy(r, m["U"], np.ones(k))
    return ff


# ----------------------------------------------------------------------------- game backtests

def league_stats(y, games=None):
    """League constants of season y (optionally restricted to `games`): 5v5 xG/60 by side mu = {0: away, 1: home},
    5v5 minutes per game T5, goals per game [home, away], 5v5 xG per game x5 [home, away], scores sc."""
    r, sc = load_ev2([y], "xg"), season_scores(y)
    if games is not None:
        g = set(games)
        r, sc = r[r.game.isin(g)], sc[sc.index.isin(g)]
    mu = {h: 3600 * r.y[r.home == h].sum() / r.dur[r.home == h].sum() for h in (0, 1)}
    T5 = r.dur.sum() / 2 / r.game.nunique() / 60
    return dict(mu=mu, T5=T5, goals=np.array([sc.hs.mean(), sc.as_.mean()]),
                x5=np.array([mu[1], mu[0]]) * T5 / 60, sc=sc)


def p_home_win(lh, la):
    """Poisson goals; ties (OT/SO) split 50/50."""
    return (1 - skellam.cdf(0, lh, la)) + 0.5 * skellam.pmf(0, lh, la)


def game_lambda(r, rate, st):
    """Per game: time-averaged predicted 5v5 rate x league 5v5 time + league non-5v5 goals -> (lam_home, lam_away)."""
    d = pd.DataFrame(dict(game=r.game.values, home=r.home.values, w=r.dur.values, wr=r.dur.values * rate))
    a = d.groupby(["game", "home"])[["w", "wr"]].sum()
    rg = (a.wr / a.w).unstack("home")
    other = st["goals"] - st["x5"]
    return rg[1] * st["T5"] / 60 + other[0], rg[0] * st["T5"] / 60 + other[1]


def row_mean(lists, ser, default):
    """Mean over each row's players of ser (missing players -> default)."""
    lens = lists.map(len).values
    rows = np.repeat(np.arange(len(lists)), lens)
    out = np.zeros(len(lists))
    np.add.at(out, rows, ser.reindex(np.concatenate(lists.values)).fillna(default).values)
    return out / lens


def raw_onice(y, k=200 * 60):
    """Raw on-ice 5v5 xGF/60 and xGA/60 per player in season y, lightly shrunk to the league rate (k seconds)."""
    r = load_ev2([y], "xg")
    mu = 3600 * r.y.sum() / r.dur.sum()
    f = pd.DataFrame(dict(player=r.off, y=r.y, t=r.dur)).explode("player").groupby("player")[["y", "t"]].sum()
    a = pd.DataFrame(dict(player=r.dfn, y=r.y, t=r.dur)).explode("player").groupby("player")[["y", "t"]].sum()
    return (3600 * f.y + mu * k) / (f.t + k), (3600 * a.y + mu * k) / (a.t + k), mu


def team_prev(sc_prev, sc):
    """Attack/defence multipliers from previous-season goals for/against (no lineups). UTA inherits ARI."""
    tm = pd.concat([pd.DataFrame(dict(t=sc_prev.home, gf=sc_prev.hs, ga=sc_prev.as_)),
                    pd.DataFrame(dict(t=sc_prev.away, gf=sc_prev.as_, ga=sc_prev.hs))])
    agg, gbar = tm.groupby("t")[["gf", "ga"]].mean(), tm.gf.mean()
    look = lambda col, t: agg[col].get(t, agg[col].get({"UTA": "ARI"}.get(t, t), gbar)) / gbar
    lh = np.array([sc_prev.hs.mean() * look("gf", h) * look("ga", a) for h, a in zip(sc.home, sc.away)])
    la = np.array([sc_prev.as_.mean() * look("gf", a) * look("ga", h) for h, a in zip(sc.home, sc.away)])
    return lh, la


def backtest_games(s):
    """v1: home-win probabilities of every kept game of season s (home_only, team_prev, raw_onice, additive,
    loglink), all fitted on seasons < s."""
    train, prev = list(range(config.FIRST_SEASON, s)), league_stats(s - 1)
    r = load_ev2([s], "xg")
    sc = season_scores(s).loc[np.unique(r.game.values)]
    base = np.where(r.home.values == 1, prev["mu"][1], prev["mu"][0])
    fx_ll = forecast_effects(fit_ll(train), s, L0, L1)
    fx_add = forecast_effects(fit_ps(train, "xg", L0, L1, carry=True), s, L0, L1)
    xgf, xga, mu_p = raw_onice(s - 1)
    rates = {"home_only": base,
             "raw_onice": base + (row_mean(r.off, xgf, mu_p) - mu_p) + (row_mean(r.dfn, xga, mu_p) - mu_p),
             "additive": base + player_part(r, fx_add),
             "loglink": base * np.exp(player_part(r, fx_ll))}
    out = pd.DataFrame(index=sc.index)
    for k, rate in rates.items():
        lh, la = game_lambda(r, rate, prev)
        out[k] = p_home_win(lh.reindex(sc.index).values, la.reindex(sc.index).values)
    lh, la = team_prev(prev["sc"], sc)
    out["team_prev"] = p_home_win(lh, la)
    out["y"] = (sc.hs > sc.as_).astype(int).values
    out["season"] = s
    return out


def side_mean(r, val, w):
    """Weighted mean of val per (game, home) -> DataFrame with columns 0 (away) and 1 (home)."""
    d = (pd.DataFrame(dict(game=r.game.values, home=r.home.values, w=w, wv=w * val))
         .groupby(["game", "home"])[["w", "wv"]].sum())
    return (d.wv / d.w).unstack("home")


def starters(S):
    """Goalie with the most ice time in each game: {1: home starter, 0: away starter}, indexed by game."""
    st = read_stints(S)
    out = {}
    for col, side in (("HG", 1), ("AG", 0)):
        e = st[["game", col, "dur"]].explode(col).dropna(subset=[col]).astype({col: np.int64})
        t = e.groupby(["game", col]).dur.sum().reset_index()
        out[side] = t.sort_values("dur").groupby("game")[col].last()
    return out


def expected_pp_minutes(S, pos, m, L_PEN=None, T_league=None):
    """Per game (index) and side (0 away, 1 home): expected PP minutes from the dressed players' penalty rates.

    Rates are fitted on seasons < S and forecast to S. Exposure t_i is PRE-GAME: the player's mean TOI per game in
    season S-1 (position mean for newcomers), never the TOI of the game itself (which depends on the game's
    penalties and score). n_A = (expected drawn by A + expected taken by B) / 2 weighted penalties, T_PP_A = m n_A;
    if T_league is given, T_PP is rescaled so that its mean equals T_league.
    """
    from . import penalties
    L_PEN = penalties.L_PEN if L_PEN is None else L_PEN
    train = list(range(config.FIRST_SEASON, S))
    c = penalties.counts(train)
    prev = penalties.player_games([S - 1])
    prev = prev[prev.player.map(pos).isin(["F", "D"])]
    t_prev = prev.groupby("player").toi.mean()
    t_pos = prev.assign(p=prev.player.map(pos)).groupby("p").toi.mean()

    st = read_stints(S)
    dressed = (pd.concat([st[["game", c_]].rename(columns={c_: "player"}).assign(home=h)
                          for c_, h in (("H", 1), ("A", 0))]).explode("player").dropna()
               .astype({"player": np.int64}).drop_duplicates(["game", "player"]))
    dressed = dressed[dressed.player.map(pos).isin(["F", "D"])]
    p_ = dressed.player.map(pos)
    dressed["t"] = dressed.player.map(t_prev).fillna(p_.map(t_pos)).values
    exp = {}
    for kind in ("drawn", "taken"):
        f = penalties.fit(c, pos, kind, *L_PEN[kind])
        co = f["coef"]
        last = max([k for k in co if k.startswith("season_")], default=None)
        base = co["icpt"] + (co[last] if last else 0.0) + co["isD"] * (p_ == "D").values
        dl = forecast_vals(f["keys"], f["eff"].delta.values, S, *L_PEN[kind]).reindex(dressed.player.values).fillna(0).values
        exp[kind] = dressed.assign(x=dressed.t.values * np.exp(base + dl)).groupby(["game", "home"]).x.sum().unstack("home")
    n = {h: 0.5 * (exp["drawn"][h] + exp["taken"][1 - h]) for h in (0, 1)}
    out = pd.DataFrame({h: m * n[h] for h in (0, 1)})
    if T_league is not None:
        out *= T_league / np.nanmean(out.values)
    return out


def backtest_v2(S, s, L_FIN=L_FIN, L_PP=L_PP, pos=None, L_FIN_G=L_FIN_G_FX):
    """v2: home-win probabilities of season S under v1, v1+pp, v1+fg and v2 (all models fitted on seasons < S).

    s : shot table with goalies (finishing.shots_with_goalies). Oracle lineups (actual units and starters).
    L_FIN_G : goalie penalty (pass L_FIN to reproduce the shared-penalty v2 of Nov. 2026).
    pos : player positions (meta.positions); if given, adds v2+pen, where each team's PP time comes from its
          players' penalty rates (expected_pp_minutes) instead of the league average.
    """
    t0 = time.time()
    train, prev = list(range(config.FIRST_SEASON, S)), league_stats(S - 1)
    r = load_ev2([S], "xg")
    sc = season_scores(S).loc[np.unique(r.game.values)]

    # 5v5 (log link, as v1)
    eff5 = fit_ll(train)
    fx5 = forecast_effects(eff5, S, L0, L1)
    base = np.where(r.home.values == 1, prev["mu"][1], prev["mu"][0])
    R5 = side_mean(r, base * np.exp(player_part(r, fx5)), r.dur.values.astype(float)).reindex(sc.index)

    # PP / PK: actual units of the game, league-average PP time from S-1
    rp_prev, n_prev = load_pp([S - 1]), load_ev2([S - 1], "xg").game.nunique()
    base_pp = 3600 * rp_prev.y.sum() / rp_prev.dur.sum()
    T_PP = rp_prev.dur.sum() / 60 / (2 * n_prev)
    pp = fit_pp(train, eff5, *L_PP)
    k_o, k_d = pp["k_o"], pp["k_d"]
    tot_o = (k_o * fx5.off).add(forecast_vals(pp["ko"], pp["dev_o"], S, *L_PP), fill_value=0)
    tot_d = (k_d * fx5.dfn).add(forecast_vals(pp["kd"], pp["dev_d"], S, *L_PP), fill_value=0)
    rp = load_pp([S])
    RP = side_mean(rp, base_pp * np.exp(player_part(rp, pd.DataFrame(dict(off=tot_o, dfn=tot_d)).fillna(0))),
                   rp.dur.values.astype(float)).reindex(sc.index).fillna(base_pp)

    # finishing (attackers' e^phi weighted by game TOI x previous-season shot rate) and starting goalies
    ks, phv, kg, gav = fit_fin_years(s, train, *L_FIN, *L_FIN_G)
    phi_fx, gam_fx = forecast_vals(ks, phv, S, *L_FIN), forecast_vals(kg, gav, S, *L_FIN_G)
    rprev = load_ev2([S - 1], "xg")
    toi_prev = (pd.DataFrame(dict(player=rprev.off, t=rprev.dur)).explode("player")
                .astype({"player": np.int64}).groupby("player").t.sum())
    shots_prev = s[(s.season == S - 1) & (s.strength == "5v5")].shooter.value_counts()
    srate, mrate = (shots_prev / toi_prev).dropna(), shots_prev.sum() / toi_prev.sum()
    lens = r.off.map(len).values
    rows = np.repeat(np.arange(len(r)), lens)
    pl = np.concatenate(r.off.values)
    w = r.dur.values[rows] * srate.reindex(pl).fillna(mrate).values
    rr = r.iloc[rows]
    FIN = side_mean(rr, np.exp(phi_fx.reindex(pl).fillna(0).values), w).reindex(sc.index).fillna(1.0)
    stt = starters(S)
    gk = {h: np.exp(-stt[h].reindex(sc.index).map(gam_fx).fillna(0).values) for h in (0, 1)}

    # expected goals per variant; other[0] = home, other[1] = away
    T5 = prev["T5"]
    xpp_lg = base_pp * T_PP / 60
    other1 = prev["goals"] - prev["x5"]
    other2 = prev["goals"] - prev["x5"] - xpp_lg
    x5 = {h: R5[h].values * T5 / 60 for h in (0, 1)}
    xp = {h: RP[h].values * T_PP / 60 for h in (0, 1)}
    fin = {h: FIN[h].values for h in (0, 1)}
    opp = {1: 0, 0: 1}
    lam = {
        "v1": {h: x5[h] + other1[1 - h] for h in (0, 1)},
        "v1+pp": {h: x5[h] + xp[h] + other2[1 - h] for h in (0, 1)},
        "v1+fg": {h: (x5[h] + xpp_lg) * fin[h] * gk[opp[h]] + other2[1 - h] for h in (0, 1)},
        "v2": {h: (x5[h] + xp[h]) * fin[h] * gk[opp[h]] + other2[1 - h] for h in (0, 1)},
    }
    if pos is not None:
        from . import penalties
        m = rp_prev.dur.sum() / 60 / penalties.load_penalties([S - 1], rp_prev.game.unique()).weight.sum()
        TPP = expected_pp_minutes(S, pos, m, T_league=T_PP).reindex(sc.index)
        TPP = TPP.fillna({0: T_PP, 1: T_PP})
        xpe = {h: RP[h].values * TPP[h].values / 60 for h in (0, 1)}
        lam["v2+pen"] = {h: (x5[h] + xpe[h]) * fin[h] * gk[opp[h]] + other2[1 - h] for h in (0, 1)}
        print(f"origin {S}: PP min per weighted penalty m = {m:.2f}, team PP time per game "
              f"mean {np.nanmean(TPP.values):.2f} (league {T_PP:.2f}), sd {np.nanstd(TPP.values):.2f}")
    out = pd.DataFrame(index=sc.index)
    for k, l in lam.items():
        out[k] = p_home_win(l[1], l[0])
    out["lam_home"], out["lam_away"] = lam["v2"][1], lam["v2"][0]
    out["y"], out["season"] = (sc.hs > sc.as_).astype(int).values, S
    print(f"origin {S}: {len(out)} games, kappa_o={k_o:.2f}, kappa_d={k_d:.2f}, "
          f"PP {base_pp:.2f} xG/60 x {T_PP:.1f} min, ({time.time() - t0:.0f}s)")
    return out


def summarize(BT, models, ref):
    """Log-loss, Brier, accuracy and paired log-loss difference vs `ref` (positive = better than ref)."""
    LL = {m: -(BT.y * np.log(BT[m]) + (1 - BT.y) * np.log(1 - BT[m])) for m in models}
    return pd.DataFrame({m: dict(logloss=LL[m].mean(), brier=((BT[m] - BT.y) ** 2).mean(),
                                 acc=((BT[m] > 0.5) == BT.y).mean(),
                                 gain_vs_ref=(LL[ref] - LL[m]).mean(),
                                 se=(LL[ref] - LL[m]).std() / np.sqrt(len(BT))) for m in models}).T


def calibration(BT, model, bins=10):
    """Logistic calibration slope / intercept of `model` and observed vs predicted by decile."""
    z = logit(BT[model].clip(1e-6, 1 - 1e-6))
    m = sm.Logit(BT.y, sm.add_constant(z)).fit(disp=0)
    tab = BT.groupby(pd.qcut(BT[model], bins), observed=True).agg(pred=(model, "mean"), obs=("y", "mean"),
                                                                    n=("y", "size"))
    return dict(slope=m.params.iloc[1], slope_se=m.bse.iloc[1], intercept=m.params.iloc[0]), tab


# ----------------------------------------------------------------------------- in-season smoothing (l1_cur)

def inseason_heldout(S, frac, l1_cur=None, info=None, chemistry=False, k=4, kappa=0.8, usage=None):
    """Held-out fit of the rest of season S from a model fitted on seasons <= S cut after a fraction `frac` of
    S's games, with smoothing l1_cur on the transition into S (None = L1).

    Player effects as in projections (project.inputs_inseason): season-S effect for players with games before the
    cutoff, forecast from earlier seasons otherwise. On the 5v5 xG rows after the cutoff, the context (intercept,
    home, zones, score, carryover) is refitted with the player part as a fixed offset, and the quasi-Poisson
    deviance 2 sum [Y log(Y / mu) - (Y - mu)] is returned with the TOI (hours) and the number of rows."""
    import scipy.sparse as sp
    from .fm import _irls_offset
    from .project import _forecast5, _season_slice
    from .rows import context
    games = np.sort(season_scores(S).index.values)
    upto = int(games[int(frac * len(games)) - 1])
    years = list(range(config.FIRST_SEASON, S + 1))
    if chemistry:
        m = fit_ll_fm(years, k=k, mu_rel=kappa, upto=upto, info=info, l1_cur=l1_cur, usage=usage)
        eff5, U = m["eff"], m["U"]
    else:
        eff5, U = fit_ll(years, upto=upto, info=info, l1_cur=l1_cur, usage=usage), None
    eff = pd.DataFrame(dict(off=_season_slice(eff5.key, eff5.off, S), dfn=_season_slice(eff5.key, eff5.dfn, S)))
    eff = eff.combine_first(_forecast5(eff5, S, info))
    r = load_ev2([S], "xg")
    r = r[r.game > upto].reset_index(drop=True)
    f = player_part(r, eff)
    if U is not None:
        f = f + synergy(r, U, np.ones(U.shape[1]))
    C = sp.csr_matrix(context(r).values.astype(float))
    e, Y = r.dur.values / 3600, r.y.values
    b0 = np.zeros(C.shape[1])
    b0[0] = np.log(Y.sum() / e.sum())
    b = _irls_offset(C, Y, e, 1e-8 * sp.identity(C.shape[1]).tocsr(), f, b0)
    mu = e * np.exp(C @ b + f)
    dev = 2 * np.sum(np.where(Y > 0, Y * np.log(np.where(Y > 0, Y, 1) / mu), 0.0) - (Y - mu))
    return dict(S=S, frac=frac, l1_cur=l1_cur if l1_cur is not None else L1, upto=upto, usage=usage,
                deviance=float(dev), hours=float(e.sum()), rows=len(r), prior=dict(eff5.attrs.get("prior", {})))


def cv_l1_cur(seasons=(2023, 2024, 2025), fracs=(0.25, 0.5), grid=(3e5, 1e5, 3e4, 1e4), info=None,
              chemistry=False, verbose=True, cache_tag=None):
    """Rolling-origin choice of the in-season smoothing l1_cur: held-out deviance of the rest of each season
    (inseason_heldout) for every (season, cutoff fraction, l1_cur). Returns the long table and, per l1_cur, the
    total deviance difference to l1_cur = L1 with its paired standard error over the (season, cutoff) cells."""
    from .cache import memo
    rows = []
    for S in seasons:
        for fr in fracs:
            for l1c in grid:
                t0 = time.time()
                fn = lambda: inseason_heldout(S, fr, l1c, info, chemistry)
                res = fn() if cache_tag is None else memo(f"l1cur{prior_tag()}_{cache_tag}_{S}_{fr}_{l1c:g}_{int(chemistry)}", fn)
                rows.append(res)
                if verbose:
                    print(f"S={S} frac={fr} l1_cur={l1c:g}: dev/h {res['deviance'] / res['hours']:.5f} "
                          f"({time.time() - t0:.0f}s)", flush=True)
    t = pd.DataFrame(rows)
    ref = t[t.l1_cur == L1].set_index(["S", "frac"]).deviance
    t["d_dev"] = t.deviance - t.set_index(["S", "frac"]).index.map(ref).values
    summ = t.groupby("l1_cur").d_dev.agg(total="sum", mean="mean", se=lambda x: x.std(ddof=1) / np.sqrt(len(x)),
                                         n="size")
    return t, summ


# ----------------------------------------------------------------------------- optimal deployment: honest gap

def optimizer_split(S, finfit, penfit, pos, s, teams=None, info=None, chemistry=True, k=4, kappa=0.8,
                    l_pp=(L_PP,), limits=None, keep_composition=True, n_restarts=1, seed=0, cache_tag=None,
                    verbose=True):
    """Split-sample test of the optimal deployment mode (winner's curse).

    5v5 and PP / PK effects are fitted twice, on the even and on the odd game IDs (all seasons; finishing,
    goalies and penalty rates from the full fits finfit / penfit). For each half h and team: the coach
    deployment d0 (from the actual recent games), the deployment optimized with half h's effects, and its gain
    over d0 evaluated with half h's effects (in-sample, inflated by the search) and with the OTHER half's
    effects (honest: independent noise). For each PP / PK penalty pair in l_pp. Returns the per-team table."""
    from . import deploy
    from .cache import memo
    from .project import TeamModel, inputs_final
    from .rows import fit_games
    years = list(range(config.FIRST_SEASON, S + 1))
    played = season_scores(S)

    def fit5(h):
        with fit_games(lambda g: g % 2 == h):
            if chemistry:
                return fit_ll_fm(years, k=k, mu_rel=kappa, info=info)
            return dict(eff=fit_ll(years, info=info), U=None)

    def fitpp(h, eff, lp):
        with fit_games(lambda g: g % 2 == h):
            return fit_pp(years, eff, *lp)

    out = []
    for lp in l_pp:
        bases = {}
        for h in (0, 1):
            m5 = fit5(h) if cache_tag is None else memo(f"split5{prior_tag()}_{cache_tag}_{S}_{h}_{int(chemistry)}", fit5, h)
            pp = (fitpp(h, m5["eff"], lp) if cache_tag is None
                  else memo(f"splitpp{prior_tag()}_{cache_tag}_{S}_{h}_{int(chemistry)}_{lp[0]:g}_{lp[1]:g}", fitpp, h, m5["eff"], lp))
            if m5["U"] is None:
                m5 = dict(m5, U=pd.DataFrame(np.zeros((0, k))))       # no chemistry: zero synergy
            bases[h] = TeamModel(S, inputs_final(S, m5, pp, finfit, penfit, pos), played, s)
        use = deploy.usage(bases[0], pos)
        brs = {h: deploy.with_replacement(bases[h], use) for h in (0, 1)}
        for T in (teams or bases[0].teams):
            d0 = deploy.from_recent(bases[0], T, pos)
            for h in (0, 1):
                t0 = time.time()
                opt, v_in, v0_in = deploy.optimize(bases[h], d0, pos, use, limits, keep_composition, n_restarts,
                                                   seed, br=brs[h])
                o = 1 - h
                v_out = deploy._gd(bases[o], deploy.anchored(bases[o], brs[o], opt, d0), T)
                v0_out = deploy._gd(bases[o], deploy.anchored(bases[o], brs[o], d0, d0), T)
                out.append(dict(l_pp=lp, team=T, half=h, gap_in=v_in - v0_in, gap_out=v_out - v0_out))
                if verbose:
                    print(f"l_pp={lp} {T} half {h}: in {v_in - v0_in:+.3f}  out {v_out - v0_out:+.3f} "
                          f"({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(out)


def cv_usage(seasons=(2023, 2024, 2025), fracs=(0.1, 0.25, 0.5), info=None, chemistry=False, verbose=True,
             cache_tag=None):
    """Rolling-origin test of the usage term of the prior level: held-out deviance of the rest of each season
    (inseason_heldout) with and without it. Returns the table (with the estimated g_off, g_dfn) and the paired
    total / mean / se of the deviance difference (usage - none; negative = better)."""
    from .cache import memo
    rows = []
    for S in seasons:
        for fr in fracs:
            for u in (False, True):
                t0 = time.time()
                fn = lambda: inseason_heldout(S, fr, None, info, chemistry, usage=u)
                res = fn() if cache_tag is None else memo(f"usage_{cache_tag}_{S}_{fr}_{int(u)}_{int(chemistry)}", fn)
                g = res["prior"]
                rows.append(dict(S=S, frac=fr, usage=u, deviance=res["deviance"], hours=res["hours"],
                                 g_off=g.get("g_off", np.nan), g_dfn=g.get("g_dfn", np.nan)))
                if verbose:
                    print(f"S={S} frac={fr} usage={u}: dev/h {res['deviance'] / res['hours']:.5f}  "
                          f"g_off {rows[-1]['g_off']:+.4f}  g_dfn {rows[-1]['g_dfn']:+.4f} ({time.time() - t0:.0f}s)",
                          flush=True)
    t = pd.DataFrame(rows)
    p = t.pivot_table(index=["S", "frac"], columns="usage", values="deviance")
    d = p[True] - p[False]
    return t, pd.Series(dict(total=d.sum(), mean=d.mean(), se=d.std(ddof=1) / np.sqrt(len(d)), n=len(d)))


def season_l0_cv(S, l0s, info=None, verbose=True, method="ridge"):
    """Level penalty for a season-only fit (workflow.season_model), by split-half cross-validation within
    season S: fit the 5v5 model on even (odd) games with each l0, Poisson deviance of the other half's xG
    (player part as offset, context refitted). The dynamic model's l0 is tuned with the random walk, which pools
    seasons; alone, one season needs much more shrinkage. method='l1': Laplace prior (rapm.fit_ll_l1), l0s are
    then its lam values (info ignored). -> Series l0 -> total held-out deviance."""
    from .project import _season_slice
    from .rapm import fit_ll, fit_ll_l1, player_part, residuals_log
    from .rows import fit_games, load_ev2
    r_all = load_ev2([S], "xg")
    r_all = r_all[r_all.dur > 0]
    out = {}
    for l0 in l0s:
        dev = 0.0
        for h in (0, 1):
            with fit_games(lambda g, h=h: g % 2 == h):
                e = fit_ll_l1([S], l0) if method == "l1" else fit_ll([S], l0=l0, info=info)
            fx = pd.DataFrame(dict(off=_season_slice(e.key, e.off, S), dfn=_season_slice(e.key, e.dfn, S)))
            r = r_all[r_all.game % 2 != h]
            off = player_part(r, fx)
            mu_rate = r.rate.values - residuals_log(r, off)
            ex = r.dur.values / 3600
            Y, mu = r.rate.values * ex, mu_rate * ex
            dev += 2 * float(np.sum(np.where(Y > 0, Y * np.log(np.maximum(Y, 1e-300) / mu), 0.0) - (Y - mu)))
        out[l0] = dev
        if verbose:
            print(f"l0 = {l0:g}: held-out deviance {dev:.2f}", flush=True)
    return pd.Series(out)


def chem_heldout(S, frac, variant, info=None, k=4, kappa=0.8, mu_u=None, pair_min_h=5.0, l_pair=3e4):
    """Out-of-sample test of the chemistry term's form (inseason_heldout design: fit on seasons <= S cut after a
    fraction `frac` of S, quasi-Poisson deviance of the rest of S's 5v5 xG).

    variant: 'none' (multiplicative model only), 'fm' (k style vectors, the model's term), 'fm1' (rank 1: one
    'amplifier' parameter per player, s_ij = u_i u_j; mu_u fixed, e.g. the k-vector fit's), 'pairs' (one
    unstructured effect per attacking pair with pair_min_h+ hours together before the cutoff, ridge l_pair).
    Returns deviance on all held-out rows and on rows whose attacking unit holds at least one pair with
    pair_min_h+ hours before the cutoff ('established'), plus mu_u of an FM fit."""
    import scipy.sparse as sp
    from .fm import _irls_offset
    from .project import _forecast5, _season_slice
    from .rapm import pair_design, pair_hours_rows
    from .rows import context
    games = np.sort(season_scores(S).index.values)
    upto = int(games[int(frac * len(games)) - 1])
    years = list(range(config.FIRST_SEASON, S + 1))
    U, gam, mu_out = None, None, None
    if variant in ("fm", "fm1"):
        kk = k if variant == "fm" else 1
        m = fit_ll_fm(years, k=kk, mu_u=mu_u, mu_rel=None if mu_u is not None else kappa, upto=upto, info=info)
        eff5, U = m["eff"], m["U"]
        mu_out = mu_u if mu_u is not None else kappa * m["lam_over"][-1]
    elif variant == "pairs":
        eff5 = fit_ll(years, upto=upto, info=info, pair_min_h=pair_min_h, l_pair=l_pair)
        gam = eff5.attrs["pairs"]
    else:
        eff5 = fit_ll(years, upto=upto, info=info)
    eff = pd.DataFrame(dict(off=_season_slice(eff5.key, eff5.off, S), dfn=_season_slice(eff5.key, eff5.dfn, S)))
    eff = eff.combine_first(_forecast5(eff5, S, info))
    r_tr = load_ev2(years, "xg", upto=upto)
    ph = pair_hours_rows(r_tr)
    est_pairs = list(ph.index[ph >= pair_min_h])
    r = load_ev2([S], "xg")
    r = r[r.game > upto].reset_index(drop=True)
    f = player_part(r, eff)
    if U is not None:
        f = f + synergy(r, U, np.ones(U.shape[1]))
    if gam is not None and len(gam):
        f = f + pair_design(r, [tuple(x) for x in gam.index]) @ gam.values
    est = np.asarray(pair_design(r, est_pairs).sum(1)).ravel() > 0
    C = sp.csr_matrix(context(r).values.astype(float))
    e, Y = r.dur.values / 3600, r.y.values
    b0 = np.zeros(C.shape[1])
    b0[0] = np.log(Y.sum() / e.sum())
    b = _irls_offset(C, Y, e, 1e-8 * sp.identity(C.shape[1]).tocsr(), f, b0)
    mu = e * np.exp(C @ b + f)
    d = 2 * (np.where(Y > 0, Y * np.log(np.where(Y > 0, Y, 1) / mu), 0.0) - (Y - mu))
    g = pd.Series(d).groupby(r.game.values)
    ge = pd.Series(np.where(est, d, 0.0)).groupby(r.game.values)
    return dict(S=S, frac=frac, variant=variant, l_pair=l_pair if variant == "pairs" else None,
                deviance=float(d.sum()), dev_established=float(d[est].sum()), share_established=float(e[est].sum() / e.sum()),
                dev_by_game=g.sum(), dev_est_by_game=ge.sum(), mu_u=mu_out, rows=len(r))
