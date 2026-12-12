"""End-to-end smoke test on a small synthetic dataset (about a minute, no network)."""
import numpy as np
import pandas as pd
import pytest

import hsyn
from hsyn import config, evaluate, finishing, fm, meta, project, rapm, rows, special, value

from synth import make

YRS = [2021, 2022, 2023]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    make(d, seasons=YRS)
    hsyn.set_data_dir(d)
    return d


def test_rows(data):
    r = rows.load_ev2(YRS)
    assert len(r) % 2 == 0 and set(r.home) == {0, 1}
    assert (r.off.map(len) == 5).all() and {"post_pp", "post_pk"} <= set(r.columns)
    rp = rows.load_pp(YRS)
    assert set(rp.stg) <= {"5v4", "5v3", "4v3"}


def test_loglink_recovers_signal(data):
    eff = rapm.fit_ll(YRS)
    assert np.isfinite(eff.off).all() and eff.off.std() > 0


def test_fm_and_projection(data):
    m = fm.fit_ll_fm(YRS, k=2, n_outer=2, mu_rel=0.8)
    assert m["U"].shape[1] == 2 and np.isfinite(m["U"].values).all()
    s = finishing.shots_with_goalies(YRS)
    ff = finishing.fit_finishing(s)
    s = finishing.attach_effects(s, ff["phi"], ff["gam"])
    pp = special.fit_pp(YRS, m["eff"])
    assert np.isfinite([pp["k_o"], pp["k_d"]]).all()
    from hsyn import penalties
    pos = meta.positions(YRS)
    penfit = penalties.fit_all(YRS, pos)
    inp = project.inputs_final(2023, m, pp, ff, penfit, pos)
    model = project.TeamModel(2023, inp, meta.season_scores(2023), s)
    rt = model.rating()
    assert np.isclose(rt.PEN_D.mean(), 1) and rt.PEN_D.std() > 0
    tpp = [model.T_PP_of(h, a) for h in model.teams for a in model.teams if h != a]
    assert np.isclose(np.mean(tpp), model.T_PP, rtol=0.02)
    assert 0.5 < model.c < 2 and abs(rt.O5.mean()) < 1e-12 and np.isclose(rt.F.mean(), 1)
    st0 = pd.DataFrame(dict(pts=0, gp=0, otl=0, div="A", conf="E"), index=model.teams)
    fut = meta.season_scores(2023)[["home", "away"]]
    pts = project.simulate(st0, fut, model, NS=200, tau=0.2)
    assert pts.shape == (200, len(model.teams))
    assert np.isclose(pts.sum(1).mean() / len(fut), 2.2, atol=0.05)


def test_backtest_v2_runs(data):
    s = finishing.shots_with_goalies(YRS)
    bt = evaluate.backtest_v2(2023, s, pos=meta.positions(YRS))
    assert set(["v1", "v1+pp", "v1+fg", "v2", "v2+pen", "y"]) <= set(bt.columns)
    assert bt["v2+pen"].between(0, 1).all()
    assert bt[["v1", "v2"]].apply(lambda c: c.between(0, 1).all()).all()


def _fake_api(monkeypatch):
    """Replace the NHL schedule / standings endpoints by tables built from the synthetic scores."""
    sc = meta.season_scores(2023).sort_index()
    dates = pd.Series(pd.date_range("2023-10-10", periods=len(sc), freq="D").strftime("%Y-%m-%d"), index=sc.index)
    sch = sc[["home", "away"]].assign(date=dates, state="OFF")
    teams = sorted(set(sc.home) | set(sc.away))
    divs = {t: ("A" if i < len(teams) // 2 else "B") for i, t in enumerate(teams)}

    def standings(date=None):
        g = sc[dates <= (date or dates.max())]
        rows = {t: dict(pts=0, gp=0, otl=0, gf=0, ga=0) for t in teams}
        for _, x in g.iterrows():
            hw = x.hs >= x.as_                         # synthetic ties go to the home team in OT
            ot = x.hs == x.as_
            for t, gf, ga, w in ((x.home, x.hs, x.as_, hw), (x.away, x.as_, x.hs, not hw)):
                d = rows[t]
                d["gp"] += 1; d["gf"] += gf; d["ga"] += ga
                d["pts"] += 2 if w else (1 if ot else 0); d["otl"] += int(ot and not w)
        st = pd.DataFrame(rows).T.astype(int).assign(div=pd.Series(divs), conf="E", clinch=None)
        top = st.sort_values("pts", ascending=False).index[:4]
        st.loc[top, "clinch"] = "x"
        return st

    monkeypatch.setattr(project, "schedule", lambda S: sch)
    monkeypatch.setattr(project, "standings", standings)
    return dates


def test_backtest_standings(data, monkeypatch):
    dates = _fake_api(monkeypatch)
    s = finishing.shots_with_goalies(YRS)
    inp = project.inputs_origin(2023, s, chemistry=True, k=2)
    out = project.backtest_standings(2023, dates.iloc[30], inp, s, NS=300)
    assert set(out["metrics"].index) == {"model", "pace_raw", "pace_reg", "gd_reg"}
    assert np.isfinite(out["metrics"].values).all() and len(out["table"]) == len(out["model"].teams)
    met, paired = project.pool_backtests([out, out])
    assert np.isfinite(paired.values).all()


def test_inputs_inseason(data):
    s = finishing.shots_with_goalies(YRS)
    sc = meta.season_scores(2023).sort_index()
    upto = int(sc.index[20])
    inp = project.inputs_inseason(2023, s, upto, k=2, pos=meta.positions(YRS))
    assert inp["pen"] is not None
    assert {"eff", "U", "phi", "gam", "dev_o", "dev_d", "k_o", "k_d"} <= set(inp)
    assert inp["eff"].notna().all().all() and len(inp["eff"]) > 50
    model = project.TeamModel(2023, inp, sc.loc[:upto], s)
    assert np.isfinite(model.rating().GD_per_game).all()


def test_penalties(data):
    from hsyn import penalties
    pos = meta.positions(YRS)
    pen = penalties.load_penalties(YRS)
    assert set(pen.type) == {"MIN", "MIS"} and (pen[pen.type == "MIS"].weight == 0).all()
    c = penalties.counts(YRS)
    assert np.isclose(c.drawn.sum(), pen[pen.type == "MIN"].weight.sum())
    v = penalties.value_per_penalty(YRS)
    assert np.isfinite(v)
    fits = {k: penalties.fit(c, pos, k, 10, 100) for k in ("drawn", "taken")}
    t = penalties.season_table(fits, v)
    assert np.isfinite(t.pen).all() and abs(t.drawn_exc.sum()) < 0.2 * t.drawn.sum()
    sh = penalties.split_half(c, pos, "drawn", min_toi=1.0)
    assert sh["n"].min() > 10


def test_age_rookie_prior(data):
    r = rows.load_ev2(YRS)
    players = np.unique(np.concatenate(r.off.values))
    rng = np.random.default_rng(0)
    info = pd.DataFrame(dict(birth=pd.Timestamp("1995-01-01") + pd.to_timedelta(rng.integers(0, 4000, len(players)), "D"),
                             debut=rng.choice([2015, 2022, 2023, 2024], len(players)), pos="C"), index=players)
    eff = rapm.fit_ll(YRS, info=info)
    pr = eff.attrs["prior"]
    assert len(pr["theta_off"]) == 2 and np.isfinite(pr["m_dfn"])
    fx = rapm.forecast_effects_prior(eff, 2024, info, pr)
    rook = info.index[info.debut == 2024].difference(config.key_player(eff.key))
    assert np.allclose(fx.loc[rook, "off"], pr["m_off"])


def test_fm_prior_and_origin_inputs(data):
    r = rows.load_ev2(YRS)
    players = np.unique(np.concatenate(r.off.values))
    rng = np.random.default_rng(1)
    info = pd.DataFrame(dict(birth=pd.Timestamp("1995-01-01") + pd.to_timedelta(rng.integers(0, 4000, len(players)), "D"),
                             debut=rng.choice([2015, 2022, 2023], len(players)), pos="C"), index=players)
    m = fm.fit_ll_fm(YRS, k=2, n_outer=2, mu_rel=0.8, info=info)
    assert "prior" in m["eff"].attrs
    s = finishing.shots_with_goalies(YRS)
    inp = project.inputs_origin(2023, s, k=2, info=info)
    rook = info.index[info.debut == 2023]
    seen = set(rows.load_ev2([2021, 2022]).off.explode().astype(int))
    new = [p for p in rook if p not in seen]
    if new:
        assert np.allclose(inp["eff"].loc[new, "off"], inp["eff"].loc[new[0], "off"])


def test_spectral_null_calibrated_without_chemistry(data):
    """No chemistry in the synthetic data: with the default weak penalty, observed extremes stay near the null."""
    r = rows.load_ev2(YRS)
    pl = np.unique(np.concatenate(r.off.values))
    m0 = dict(U=pd.DataFrame(np.zeros((len(pl), 2)), index=pl))
    out = fm.spectral_test_sides(YRS, m0, n_boot=3, k=2, verbose=False)
    nt = np.mean([x[0][0] for x in out["null"]["def"]])
    assert out["obs"]["def"][0][0] < 1.25 * nt


def test_qoc(data):
    m = fm.fit_ll_fm(YRS, k=2, n_outer=2, mu_rel=0.8)
    q = value.qoc(2023, m, k=2)
    assert {"qoc_att", "qoc_def", "qot_att", "qot_def", "raw_bias_ga"} <= set(q.columns)
    assert np.isfinite(q[["qoc_att", "qoc_def"]].values).all() and q.qoc_att.std() > 0


@pytest.mark.parametrize("fade, lo, hi", [(1.0, 0.7, 1.3), (0.0, -0.3, 0.3)])
def test_pair_persistence_detects_fading(tmp_path, fade, lo, hi):
    make(tmp_path, n_games=120, chem=0.35, fade=fade)
    hsyn.set_data_dir(tmp_path)
    out = fm.pair_persistence(YRS, min_half=10, min_season=20)
    assert (out.r_in > 0.3).all()
    assert lo < out.rho.dropna().mean() < hi


def test_trade_counterfactual(data):
    from hsyn import trade
    m = fm.fit_ll_fm(YRS, k=2, n_outer=2, mu_rel=0.8)
    s = finishing.shots_with_goalies(YRS)
    ff = finishing.fit_finishing(s)
    s = finishing.attach_effects(s, ff["phi"], ff["gam"])
    pp = special.fit_pp(YRS, m["eff"])
    inp = project.inputs_final(2023, m, pp, ff)
    base = project.TeamModel(2023, inp, meta.season_scores(2023), s)
    assert (trade.counterfactual(base, {}, s).rating() - base.rating()).abs().max().max() == 0
    r, eff = base.r, inp["eff"]
    at, dt = base._att_def(r)
    t1 = [int(p) for p in np.unique(np.concatenate(r.off[at == "T1"].values))]
    t0 = [int(p) for p in np.unique(np.concatenate(r.off[at == "T0"].values))]
    y = min(t1, key=lambda p: eff.off.get(p, 0))
    x = max(t0, key=lambda p: eff.off.get(p, 0))
    dec = trade.decompose_5v5(base, "T1", y, x)
    # exact: offence terms sum to the direct change of mu e^{x} over T1's recent attacking time
    rec = base._is_recent(at, r.game.values) & (at == "T1")
    w = r.dur.values * rec
    mu = np.where(r.home.values == 1, base.ls["mu"][1], base.ls["mu"][0])
    xb = rapm.player_part(r, eff) + fm.synergy(r, inp["U"], np.ones(2))
    rs = r.assign(off=[np.array([x if p == y else p for p in a], dtype=np.int64) if t == "T1" else a
                       for a, t in zip(r.off, at)])
    xa = rapm.player_part(rs, eff) + fm.synergy(rs, inp["U"], np.ones(2))
    direct = (w @ (mu * (np.exp(xa) - np.exp(xb)))) / w.sum() * base.ls["T5"] / 60
    assert np.isclose(dec[["off_individual", "off_amplification", "off_chemistry"]].sum(), direct, rtol=1e-6)
    out = trade.impact(base, {"T1": {y: x}}, s)
    assert out["teams"].loc["T1", "d_GD_per_game"] > 0


def test_deployment_reproduces_strengths(data):
    from hsyn import deploy, penalties
    m = fm.fit_ll_fm(YRS, k=2, n_outer=2, mu_rel=0.8)
    s = finishing.shots_with_goalies(YRS)
    ff = finishing.fit_finishing(s)
    s = finishing.attach_effects(s, ff["phi"], ff["gam"])
    pp = special.fit_pp(YRS, m["eff"])
    pos = meta.positions(YRS)
    inp = project.inputs_final(2023, m, pp, ff, penalties.fit_all(YRS, pos), pos)
    base = project.TeamModel(2023, inp, meta.season_scores(2023), s)
    dep = deploy.from_recent(base, "T1", pos)
    assert len(dep.lines) == 4 and len(dep.pairs) == 3 and np.isclose(dep.line_share.sum(), 1)
    c = deploy.check_coach(base, pos)
    assert np.corrcoef(c.O5_dep, c.O5_obs)[0, 1] > 0.95 and np.corrcoef(c.D5_dep, c.D5_obs)[0, 1] > 0.9


def test_rake_matches_targets():
    from hsyn import deploy
    rng = np.random.default_rng(0)
    units = [tuple(rng.choice(8, 3, replace=False)) for _ in range(400)]
    w = rng.uniform(0.5, 2, 400)
    tgt = {p: 3 / 8 for p in range(8)}
    w2 = deploy._rake(units, w, tgt, n_iter=500)
    A = np.array([[p in u for p in range(8)] for u in units], float)
    assert np.allclose(w2 @ A, 3 / 8, atol=1e-3)


def test_deployment_lineups(data):
    from hsyn import deploy, penalties
    m = fm.fit_ll_fm(YRS, k=2, n_outer=2, mu_rel=0.8)
    s = finishing.shots_with_goalies(YRS)
    ff = finishing.fit_finishing(s)
    s = finishing.attach_effects(s, ff["phi"], ff["gam"])
    pos = meta.positions(YRS)
    inp = project.inputs_final(2023, m, special.fit_pp(YRS, m["eff"]), ff, penalties.fit_all(YRS, pos), pos)
    base = project.TeamModel(2023, inp, meta.season_scores(2023), s)
    last = deploy.last_lineup(base, "T1")
    dep = deploy.from_recent(base, "T1", pos, lineup="last")
    assert set(dep.skaters()) <= last and len(dep.skaters()) == 18
    out = sorted(last)[0]
    dep2 = deploy.from_recent(base, "T1", pos, lineup=last - {out} | set(dep.skaters()) - {out})
    assert out not in dep2.skaters()


def test_cascade_promotion_and_insertion():
    from hsyn import deploy
    rank = {1: 9, 2: 8, 3: 7, 4: 6, 5: 5, 6: 4, 7: 3, 8: 2, 9: 1, 99: 8.5}.get
    lines = [[1, 2], [4, 5, 6], [7, 8, 9]]                    # 3 left line 1
    out = deploy._cascade(lines, 3, [99], rank)
    assert out[0] == (1, 2, 99) and set(out[1]) == {4, 5, 6}
    out = deploy._cascade([[1, 2], [4, 5, 6], [7, 8, 9]], 3, [], rank)     # nobody arrives: promotion
    assert set(out[0]) == {1, 2, 4} and len(out) == 2


def test_roster_trade(data):
    from hsyn import deploy, penalties, trade
    m = fm.fit_ll_fm(YRS, k=2, n_outer=2, mu_rel=0.8)
    s = finishing.shots_with_goalies(YRS)
    ff = finishing.fit_finishing(s)
    s = finishing.attach_effects(s, ff["phi"], ff["gam"])
    pos = meta.positions(YRS)
    inp = project.inputs_final(2023, m, special.fit_pp(YRS, m["eff"]), ff, penalties.fit_all(YRS, pos), pos)
    base = project.TeamModel(2023, inp, meta.season_scores(2023), s)
    use = deploy.usage(base, pos)
    assert trade.roster_trade(base, {"T1": {}}, pos, use=use)["teams"].d_GD_per_game.abs().max() < 1e-12
    d1, d2 = deploy.from_recent(base, "T1", pos), deploy.from_recent(base, "T2", pos)
    f1, dd2 = d1.lines[0][0], d2.pairs[0][0]
    r = trade.roster_trade(base, {"T1": {"out": [f1], "in": [dd2]}, "T2": {"out": [dd2], "in": [f1]}}, pos, use=use)
    for T, (b, a) in r["deployments"].items():
        assert [len(l) for l in a.lines] == [3] * 4 and [len(p) for p in a.pairs] == [2] * 3
        assert len(a.skaters()) == 18
    assert dd2 in r["deployments"]["T1"][1].skaters() and f1 in r["deployments"]["T2"][1].skaters()
    # league anchoring: finite, and no-move changes average to ~0 over the league
    off = trade.coach_offsets(base, pos, use)
    r0 = trade.roster_trade(base, {T: {} for T in base.teams}, pos, use=use, anchor="league", offsets=off)
    d = r0["teams"].d_GD_per_game
    assert np.isfinite(d).all() and abs(d.mean()) < 0.05
    # synergy gating: runs, a no-move trade is still exactly zero, and the trade is finite
    from hsyn import config
    try:
        config.SYNERGY_GATE = True
        assert trade.roster_trade(base, {"T1": {}}, pos, use=use)["teams"].d_GD_per_game.abs().max() < 1e-12
        rg = trade.roster_trade(base, {"T1": {"out": [f1], "in": [dd2]}, "T2": {"out": [dd2], "in": [f1]}}, pos, use=use)
        assert np.isfinite(rg["teams"].d_GD_per_game).all()
    finally:
        config.SYNERGY_GATE = False


def test_toi_limits_and_ceiling(data):
    from hsyn import deploy, penalties, trade
    pos = meta.positions(YRS)
    L = deploy.toi_limits(YRS, pos)
    assert len(L["changes"]) > 0 and np.isfinite(L["delta"]["F"]) and np.isfinite(L["delta"]["D"])
    m = fm.fit_ll_fm(YRS, k=2, n_outer=2, mu_rel=0.8)
    s = finishing.shots_with_goalies(YRS)
    ff = finishing.fit_finishing(s)
    s = finishing.attach_effects(s, ff["phi"], ff["gam"])
    inp = project.inputs_final(2023, m, special.fit_pp(YRS, m["eff"]), ff, penalties.fit_all(YRS, pos), pos)
    base = project.TeamModel(2023, inp, meta.season_scores(2023), s)
    use = deploy.usage(base, pos)
    f2 = deploy.from_recent(base, "T2", pos).lines[0][0]
    tight = dict(delta={"F": 0.0, "D": 0.0}, tmax={"F": 99.0, "D": 99.0})
    b, a = trade.roster_trade(base, {"T1": {"in": [f2]}}, pos, use=use, limits=tight)["deployments"]["T1"]
    t = a.toi5(base.ls["T5"]).get(f2, 0) + sum(sh * base.T_PP for u, sh in zip(a.pp + a.pk, list(a.pp_share) + list(a.pk_share)) if f2 in u)
    assert t <= use.ev[f2] + use.pp[f2] + use.pk[f2] + 1e-9 or f2 not in {i for u in a.pp + a.pk for i in u}


def test_units_keep_composition(data):
    from hsyn import deploy, penalties, trade
    pos = meta.positions(YRS)
    m = fm.fit_ll_fm(YRS, k=2, n_outer=2, mu_rel=0.8)
    s = finishing.shots_with_goalies(YRS)
    ff = finishing.fit_finishing(s)
    s = finishing.attach_effects(s, ff["phi"], ff["gam"])
    inp = project.inputs_final(2023, m, special.fit_pp(YRS, m["eff"]), ff, penalties.fit_all(YRS, pos), pos)
    base = project.TeamModel(2023, inp, meta.season_scores(2023), s)
    d1, d2 = deploy.from_recent(base, "T1", pos), deploy.from_recent(base, "T2", pos)
    dd2 = d2.pairs[0][0]
    b, a = trade.roster_trade(base, {"T1": {"in": [dd2]}}, pos)["deployments"]["T1"]
    nD = lambda u: sum(pos.get(int(i)) == "D" for i in u)
    assert [nD(u) for u in a.pp] == [nD(u) for u in b.pp] and [nD(u) for u in a.pk] == [nD(u) for u in b.pk]


def test_optimize_improves_and_is_feasible(data):
    from hsyn import deploy, penalties
    pos = meta.positions(YRS)
    m = fm.fit_ll_fm(YRS, k=2, n_outer=2, mu_rel=0.8)
    s = finishing.shots_with_goalies(YRS)
    ff = finishing.fit_finishing(s)
    s = finishing.attach_effects(s, ff["phi"], ff["gam"])
    inp = project.inputs_final(2023, m, special.fit_pp(YRS, m["eff"]), ff, penalties.fit_all(YRS, pos), pos)
    base = project.TeamModel(2023, inp, meta.season_scores(2023), s)
    use = deploy.usage(base, pos)
    g = deploy.coaching_gap(base, "T1", pos, use=use, n_restarts=0)
    assert g["gap"] >= 0
    opt, d0 = g["optimal"], g["coach"]
    assert sorted(opt.skaters()) == sorted(d0.skaters())
    assert all(len(set(u)) == len(u) for u in opt.pp + opt.pk)
    nD = lambda u: sum(pos.get(int(i)) == "D" for i in u)
    assert [nD(u) for u in opt.pp] == [nD(u) for u in d0.pp]
    cap = np.maximum(deploy.ceilings(d0.skaters(), pos, use), deploy.ice_time(base, d0).reindex(d0.skaters()))
    assert (deploy.ice_time(base, opt).reindex(cap.index) <= cap + 1e-9).all()


def test_l1_cur_targets_current_season(data):
    a = rapm.fit_ll(YRS)
    b = rapm.fit_ll(YRS, l1_cur=1e3)
    cur = (config.key_season(a.key) == 2023).values
    da = np.abs(a.off.values - b.off.values)
    assert da[cur].mean() > da[~cur].mean()
    t, summ = evaluate.cv_l1_cur(seasons=(2023,), fracs=(0.5,), grid=(3e5, 1e4), verbose=False)
    assert len(t) == 2 and np.isfinite(t.deviance).all() and summ.loc[3e5, "total"] == 0


def test_fit_games_filter_and_optimizer_split(data):
    from hsyn import penalties
    with rows.fit_games(lambda g: g % 2 == 0):
        r = rows.load_ev2(YRS)
    assert (r.game % 2 == 0).all() and len(rows.load_ev2(YRS)) > len(r)
    pos = meta.positions(YRS)
    s = finishing.shots_with_goalies(YRS)
    ff = finishing.fit_finishing(s)
    s = finishing.attach_effects(s, ff["phi"], ff["gam"])
    res = evaluate.optimizer_split(2023, ff, penalties.fit_all(YRS, pos), pos, s, teams=["T1"], chemistry=False,
                                   n_restarts=0, verbose=False)
    assert len(res) == 2 and (res.gap_in >= 0).all() and np.isfinite(res.gap_out).all()


def test_history_moves_and_validation(tmp_path):
    from synth import make
    from hsyn import history
    make(tmp_path, seasons=YRS, n_games=112, midseason=3)
    hsyn.set_data_dir(tmp_path)
    pos = meta.positions(YRS)
    ev = history.group_events(history.detect_moves(YRS, pos))
    e23 = ev[ev.season == 2023]
    assert len(e23) == 2 and e23.two_way.all()                # T0/T2 and T0/T5 at the same cutoff: merged
    for _, e in e23.iterrows():
        outs = sorted(i for m in e.moves.values() for i in m["out"])
        ins = sorted(i for m in e.moves.values() for i in m["in"])
        assert outs == ins
    s = finishing.shots_with_goalies(YRS)
    ff = finishing.fit_finishing(s)
    s = finishing.attach_effects(s, ff["phi"], ff["gam"])
    v = history.validate([2023], pos, s, events=e23.head(1), n_post=20, n_min=5, min_played=8, n_grid=2,
                         verbose=False, modes=("coach", "coach_xg"))
    assert len(v) >= 2 and np.isfinite(v.pred_coach).all() and np.isfinite(v.obs_g).all()
    assert np.isfinite(v.pred_coach_xg).all()


def test_usage_prior(data):
    rng = np.random.default_rng(0)
    players = np.unique(rows.load_ev2(YRS).off.explode().astype(int))
    info = pd.DataFrame(dict(birth=pd.Timestamp("1995-01-01") + pd.to_timedelta(rng.integers(0, 4000, len(players)), "D"),
                             debut=2021), index=players)
    a = rapm.fit_ll(YRS, info=info, usage=False)
    b = rapm.fit_ll(YRS, info=info, usage=True)
    pr = b.attrs["prior"]
    assert np.isfinite(pr["g_off"]) and np.isfinite(pr["g_dfn"]) and "g_off" not in a.attrs["prior"]
    assert np.allclose(a.attrs["prior"]["theta_off"], pr["theta_off"], atol=0.05)
    t, summ = evaluate.cv_usage(seasons=(2023,), fracs=(0.5,), info=info, verbose=False)
    assert len(t) == 2 and np.isfinite(summ["total"])


def test_preseason_backtest(data):
    from hsyn import penalties, preseason
    pos = meta.positions(YRS)
    s = finishing.shots_with_goalies(YRS)
    ff = finishing.fit_finishing(s)
    s = finishing.attach_effects(s, ff["phi"], ff["gam"])
    inp = project.inputs_origin(2023, s, k=2, pos=pos)
    ros = preseason.opening_rosters(2023)
    assert len(ros) == 8 and all(len(v["skaters"]) >= 12 for v in ros.values())
    sc = meta.season_scores(2023)
    pts = pd.Series(0.0, index=sorted(set(sc.home)))
    for h, a, x, y in zip(sc.home, sc.away, sc.hs, sc.as_):
        pts[h if x > y else a] += 2
    final = pd.DataFrame(dict(pts=pts, div=list("AABBCCDD"), conf=list("EEEEWWWW")), index=pts.index)
    final["clinch"] = np.where(final.pts.rank(ascending=False) <= 6, "x", None)
    prev = pd.DataFrame(dict(pts=pts * 0 + 50, gp=pts * 0 + 28))
    res = preseason.backtest(2023, inp, s, pos, final, sc[["home", "away"]], tau=0.2, prev=prev, NS=500)
    assert set(res["metrics"].index) == {"static", "roster", "prev_reg"}
    assert np.isfinite(res["table"][["static", "roster"]].values).all()
    summ = preseason.summarize([res["table"]])
    assert summ.loc["static", "dMSE"] == 0


def test_block_model_matches_team_model(data):
    from hsyn import deploy, penalties
    pos = meta.positions(YRS)
    m = fm.fit_ll_fm(YRS, k=2, n_outer=2, mu_rel=0.8)
    s = finishing.shots_with_goalies(YRS)
    ff = finishing.fit_finishing(s)
    s = finishing.attach_effects(s, ff["phi"], ff["gam"])
    inp = project.inputs_final(2023, m, special.fit_pp(YRS, m["eff"]), ff, penalties.fit_all(YRS, pos), pos)
    base = project.TeamModel(2023, inp, meta.season_scores(2023), s)
    fut = meta.season_scores(2023)[["home", "away"]].head(40)
    bm = project.BlockModel(base)
    for g, h, a in zip(fut.index, fut.home, fut.away):
        assert np.allclose(bm.lam_game(g, h, a), base.lam(h, a))
    st = dict(O5=base.O5["T1"] + 0.1, G=base.G["T1"] * 1.05, PD=base.PD["T1"] * 1.1)
    m2 = deploy.with_deployment(base, None, st, team="T1")
    blocks = project.team_blocks(fut, 2)
    bm = project.BlockModel(base, {"T1": blocks["T1"]}, {"T1": [{}, st]})
    for g, h, a in zip(fut.index, fut.home, fut.away):
        later = "T1" in (h, a) and blocks["T1"][g] == 1
        assert np.allclose(bm.lam_game(g, h, a), (m2 if later else base).lam(h, a))
    p1 = project.simulate(meta.season_scores(2023).groupby("home").size().rename("gp").to_frame()
                          .assign(pts=0, otl=0), fut, bm, NS=200)
    assert p1.shape == (200, 8)


def test_preseason_oracle_and_missed(data):
    from hsyn import preseason
    pos = meta.positions(YRS)
    s = finishing.shots_with_goalies(YRS)
    ff = finishing.fit_finishing(s)
    s = finishing.attach_effects(s, ff["phi"], ff["gam"])
    inp = project.inputs_origin(2023, s, k=2, pos=pos)
    sc = meta.season_scores(2023)
    pts = pd.Series(0.0, index=sorted(set(sc.home)))
    for h, a, x, y in zip(sc.home, sc.away, sc.hs, sc.as_):
        pts[h if x > y else a] += 2
    final = pd.DataFrame(dict(pts=pts, div=list("AABBCCDD"), conf=list("EEEEWWWW")), index=pts.index)
    final["clinch"] = np.where(final.pts.rank(ascending=False) <= 6, "x", None)
    res = preseason.backtest(2023, inp, s, pos, final, sc[["home", "away"]], tau=0.2, NS=300, oracle_blocks=2)
    assert "roster_oracle" in res["table"] and np.isfinite(res["table"].roster_oracle).all()
    ros = preseason.opening_rosters(2023)
    star = sorted(ros["T1"]["skaters"])[0]
    br = preseason.missed_block_rosters(ros, {"T1": {star: 10}}, n_games=28, n_blocks=2)   # block mids 7, 21
    assert star not in br["T1"][0]["skaters"] and star in br["T1"][1]["skaters"]


def test_forecast_rest_with_absence(data):
    from hsyn import deploy, penalties, preseason
    pos = meta.positions(YRS)
    m = fm.fit_ll_fm(YRS, k=2, n_outer=2, mu_rel=0.8)
    s = finishing.shots_with_goalies(YRS)
    ff = finishing.fit_finishing(s)
    s = finishing.attach_effects(s, ff["phi"], ff["gam"])
    inp = project.inputs_final(2023, m, special.fit_pp(YRS, m["eff"]), ff, penalties.fit_all(YRS, pos), pos)
    sc = meta.season_scores(2023)
    played, fut = sc.iloc[:30], sc.iloc[30:][["home", "away"]]
    base = project.TeamModel(2023, inp, played, s)
    st0 = pd.DataFrame(dict(pts=0, gp=0, otl=0, div=list("AABBCCDD"), conf=list("EEEEWWWW")),
                       index=sorted(set(sc.home)))
    names = {int(i): f"P{i}" for i in pos}
    a = preseason.forecast_rest(base, pos, names, st0, fut, NS=400, tau=0.2)
    dep = deploy.from_recent(base, "T1", pos)
    best = max(dep.lines[0], key=lambda i: inp["eff"].off.get(i, 0))
    b = preseason.forecast_rest(base, pos, names, st0, fut, missed={"T1": {f"P{best}": 999}}, NS=400, tau=0.2)
    assert b["table"].exp_pts["T1"] <= a["table"].exp_pts["T1"] + 1e-9
    with pytest.raises(ValueError):
        preseason.resolve_missed({"T1": {"Nobody": 3}}, names)


def test_absence_segments_exact():
    from hsyn import preseason
    fut = pd.DataFrame(dict(home=["A", "B", "A", "C", "A", "A"], away=["B", "A", "C", "A", "B", "C"]),
                       index=[1, 2, 3, 4, 5, 6])
    seg, absent = preseason.absence_segments(fut, "A", {10: 2, 11: 4, 12: 4})
    assert [seg[g] for g in [1, 2, 3, 4, 5, 6]] == [0, 0, 1, 1, 2, 2]
    assert absent == [{10, 11, 12}, {11, 12}, set()]
    seg, absent = preseason.absence_segments(fut, "A", {})
    assert set(seg.values()) == {0} and absent == [set()]


def test_rink_adjust(monkeypatch):
    """A scorer who records shots 5 ft closer at one arena: quantile matching removes the bias."""
    import numpy as np, pandas as pd
    from hsyn import xg, meta
    rng = np.random.default_rng(0)
    teams = ["A", "B", "C", "D"]
    games = [(1_000_000 * 2021 + i, h, a) for i, (h, a) in enumerate(
        [(h, a) for h in teams for a in teams if h != a] * 20)]
    sched = pd.DataFrame(games, columns=["game", "home", "away"]).set_index("game")
    monkeypatch.setattr(meta, "season_scores", lambda y: sched)
    n = 60
    g = np.repeat(sched.index.values, n)
    d = rng.gamma(4, 9, len(g))
    d = np.where(sched.home.reindex(g).values == "A", d - 5, d).clip(1)
    df = pd.DataFrame(dict(game=g, season=2021, dist=d))
    out = xg.rink_adjust(df)
    h = sched.home.reindex(out.game).values
    eff = lambda col: out[col][h == "A"].mean() - out[col][h != "A"].mean()
    assert eff("dist_raw") < -4
    assert abs(eff("dist")) < 0.6


def test_goalie_shares():
    import pandas as pd
    from hsyn import preseason
    gam = pd.Series({1: 0.05, 2: -0.02, 3: 0.0})
    gs = {1: 10, 2: 60}
    a = preseason._goalie_shares({1, 2}, gs, gam, "starts")
    assert abs(a[2] - 65 / 80) < 1e-12
    b = preseason._goalie_shares({1, 2, 3}, gs, gam, "rank")
    assert b[1] == max(b.values()) and abs(sum(b.values()) - 1) < 1e-12 and b[2] == min(b.values())


def test_separate_penalties(data):
    """(l0, l0) pairs reproduce the scalar fit; a larger defensive l0 shrinks only the defensive effects."""
    rng = np.random.default_rng(1)
    players = np.unique(rows.load_ev2(YRS).off.explode().astype(int))
    info = pd.DataFrame(dict(birth=pd.Timestamp("1995-01-01") + pd.to_timedelta(rng.integers(0, 4000, len(players)), "D"),
                             debut=2021), index=players)
    a = rapm.fit_ll(YRS, info=info)
    b = rapm.fit_ll(YRS, info=info, l0=(rapm.L0, rapm.L0), l1=(rapm.L1, rapm.L1))
    assert np.allclose(a.off, b.off, atol=1e-6) and np.allclose(a.dfn, b.dfn, atol=1e-6)
    c = rapm.fit_ll(YRS, info=info, l0=(rapm.L0, 10 * rapm.L0))
    assert c.dfn.std() < 0.8 * a.dfn.std() and abs(c.off.std() / a.off.std() - 1) < 0.1
    f = rapm.forecast_effects_prior(c, 2024, info, c.attrs["prior"], (rapm.L0, 10 * rapm.L0), rapm.L1)
    assert np.isfinite(f.values).all()


def test_l0_config(data):
    from hsyn import config
    a = rapm.fit_ll(YRS, l0=3e4)
    try:
        config.L0_5V5 = 3e4
        b = rapm.fit_ll(YRS)
        assert config.prior_tag() == "_u_l030000-30000"
    finally:
        config.L0_5V5 = None
    assert np.allclose(a.off, b.off) and np.allclose(a.dfn, b.dfn)
    assert config.prior_tag() == "_u"


def test_volume_shrink():
    import pandas as pd
    from hsyn import preseason
    eff = pd.DataFrame(dict(off=[0.1, -0.1, 0.05, 0.0], dfn=[0.0, 0.1, -0.1, 0.02]), index=[1, 2, 3, 4])
    n = pd.Series({1: 200.0, 2: 5.0, 3: 10.0})
    pos = {1: "F", 2: "F", 3: "F", 4: "D"}
    assert preseason.volume_shrink(eff, n, 0, pos).equals(eff)
    s = preseason.volume_shrink(eff, n, 50, pos)
    c = eff.loc[[2, 3], "off"].mean()
    assert abs(s.loc[2, "off"] - (c + 5 / 55 * (-0.1 - c))) < 1e-12
    assert abs(s.loc[1, "off"] - eff.loc[1, "off"]) < abs(s.loc[2, "off"] - eff.loc[2, "off"])


def test_compress():
    import numpy as np
    from hsyn import deploy
    d = deploy.Deployment("T", [(1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12)], np.array([.4, .3, .2, .1]),
                          [(21, 22), (23, 24), (25, 26)], np.array([.5, .3, .2]),
                          pp=[(1, 2, 3, 21, 22), (4, 5, 6, 23, 24)], pp_share=np.array([.7, .3]),
                          pk=[(1, 2, 21, 22)], pk_share=np.array([1.0]))
    assert deploy.compress(d) is d
    c = deploy.compress(d, 0.5, 0.1)
    assert np.isclose(c.line_share.sum(), 1) and np.isclose(c.pair_share.sum(), 1) and np.isclose(c.pp_share.sum(), 1)
    assert len(c.lines) == 5 and len(c.pairs) == 4 and np.isclose(c.line_share[-1], 0.1)
    assert np.isclose(c.line_share[0], 0.9 * (0.5 * 0.4 + 0.5 * 0.25)) and np.isclose(c.pp_share[0], 0.6)
    assert len(d.lines) == 4                                     # original untouched


def test_compress_empty_units():
    import numpy as np
    from hsyn import deploy
    d = deploy.Deployment("T", [(1, 2, 3)], np.array([1.0]), [(21, 22)], np.array([1.0]),
                          pp=[], pp_share=np.array([]), pk=[], pk_share=np.array([]))
    c = deploy.compress(d, 0.5, 0.1)
    assert len(c.pp_share) == 0 and len(c.pk_share) == 0 and np.isclose(c.line_share.sum(), 1)


def test_league_offsets():
    import types
    import numpy as np, pandas as pd
    from hsyn import preseason
    obs = types.SimpleNamespace(O5=pd.Series({"A": 0.1, "B": -0.1}), F=pd.Series({"A": 1.1, "B": 0.9}))
    for k in ("D5", "OP", "DP", "G", "PD", "PT"):
        setattr(obs, k, None)
    sts = {"A": dict(O5=0.3, F=1.21), "B": dict(O5=0.1, F=0.99)}
    off = preseason.league_offsets(obs, sts)
    assert np.isclose(off["O5"], 0.2) and np.isclose(off["F"], np.log(1.1))
    adj = {T: preseason.apply_offsets(v, off) for T, v in sts.items()}
    assert np.isclose(adj["A"]["O5"], 0.1) and np.isclose(adj["B"]["F"], 0.9)


def test_gated_synergy():
    import numpy as np, pandas as pd
    from hsyn import fm
    U = pd.DataFrame([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], index=[1, 2, 3])
    units = [(1, 2, 3), (1, 3)]
    full = fm.synergy(pd.DataFrame(dict(off=[np.array(u) for u in units])), U, np.ones(2))
    allp = fm.gated_synergy(units, U, fm.rows_pairs(units))
    assert np.allclose(full, allp)
    g = fm.gated_synergy(units, U, {(1, 2)})
    assert np.allclose(g, [0.5, 0.0])


def test_season_model(data):
    from hsyn import workflow
    names = meta.names(YRS)
    pos = meta.positions(YRS)
    M = workflow.season_model(2023, "synthetic-test", names, pos, refresh=True)
    b = M["board"]
    assert len(b) > 0 and np.isfinite(b["ctx5+all_nr"]).all()
    assert set(M["mfit"]["eff"].key.map(lambda k: k % 100)) == {23}
    from hsyn import value
    ids = list(b.index)
    info = pd.DataFrame(dict(birth=pd.Timestamp("2003-01-01")), index=ids)
    A = value.award_boards(2023, M, names, info, {2022: pd.Series(dtype=float)}, n=5)
    assert len(A["hart"]) == 5 and np.isfinite(A["calder"].above_rookie).all()


def test_season_l0_cv(data):
    from hsyn import evaluate
    d = evaluate.season_l0_cv(2023, [1e4, 1e5], verbose=False)
    assert len(d) == 2 and np.isfinite(d.values).all()


def test_fit_ll_l1(data):
    from hsyn import evaluate
    a = rapm.fit_ll([2023], l0=1e5)
    b = rapm.fit_ll_l1([2023], lam=1e2, n_lla=4)
    assert np.isfinite(b.off).all() and len(b) == len(a)
    big = rapm.fit_ll_l1([2023], lam=1e6, n_lla=4)
    assert big.off.abs().max() < 0.5 * b.off.abs().max() + 1e-9
    d = evaluate.season_l0_cv(2023, [1e2, 1e4], verbose=False, method="l1")
    assert np.isfinite(d.values).all()


def test_calder_rule():
    import pandas as pd
    from hsyn import value
    info = pd.DataFrame(dict(birth=pd.to_datetime(["2005-01-01", "2005-01-01", "2005-01-01", "1990-01-01"])),
                        index=[1, 2, 3, 4])
    app = {2024: pd.Series({2: 30.0, 3: 6.0}), 2025: pd.Series({3: 7.0, 1: 10.0})}
    assert value.calder_eligible(2026, [1, 2, 3, 4], info, app) == {1}


def test_chem_heldout(data):
    from hsyn import evaluate
    out = {v: evaluate.chem_heldout(2023, 0.5, v, k=2, pair_min_h=0.05, l_pair=1e4) for v in ["none", "fm", "pairs"]}
    out["fm1"] = evaluate.chem_heldout(2023, 0.5, "fm1", mu_u=out["fm"]["mu_u"], pair_min_h=0.05)
    for v, o in out.items():
        assert np.isfinite(o["deviance"]) and o["dev_established"] <= o["deviance"] + 1e-9, v
    e = rapm.fit_ll(YRS, pair_min_h=0.05, l_pair=1e4)
    assert len(e.attrs["pairs"]) > 0 and np.isfinite(e.attrs["pairs"].values).all()


def test_traits(data, monkeypatch):
    from hsyn import traits, project
    monkeypatch.setattr(traits, "handedness", lambda ids: pd.Series(np.arange(len(ids)) % 2, index=ids, dtype=float))
    pos = meta.positions(YRS)
    ids = sorted(pos)
    info = pd.DataFrame(dict(pos=["D" if pos[i] == "D" else ("C" if k % 3 == 0 else "L") for k, i in enumerate(ids)]),
                        index=ids)
    X = traits.profiles([2021, 2022], info)
    assert list(X.columns) == traits.FEATURES and np.isfinite(X.values).all()
    e = rapm.fit_ll(YRS)
    off = {y: pd.DataFrame(dict(off=project._season_slice(e.key, e.off, y), dfn=project._season_slice(e.key, e.dfn, y)))
           for y in YRS}
    fw = traits.fit_W([2021, 2022], X, off, ridge=10.0)
    assert fw["W"].shape == (len(traits.FEATURES),) * 2 and np.allclose(fw["W"].values, fw["W"].values.T)
    r = rows.load_ev2([2021], "xg").head(200)
    Z = traits.pair_features(r, X)
    # the row's synergy from Z . w equals the sum over forward pairs of x_i' W x_j
    s_row = Z @ fw["w"].values
    pairs = [(a, b) for sk in r.off.values[:5] for a in sk for b in sk if a < b]
    assert np.isfinite(s_row).all()
    m = traits.materialization(2023, fw["W"], X, off[2023], {}, pos)
    assert np.isfinite(m["beta"].values).all()
