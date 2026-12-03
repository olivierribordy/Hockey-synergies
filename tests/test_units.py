"""Unit tests on hand-made inputs (no data needed)."""
import numpy as np
import pandas as pd
import pytest

from hsyn import config, fm, project, rapm, rows, stints, xg


def test_build_stints_and_attach_convention():
    # two home skaters swap at t=30; goalies all game
    sh = pd.DataFrame(dict(playerId=[1, 2, 3, 9, 8], side=["H", "H", "H", "H", "A"],
                           pos=["C", "C", "D", "G", "G"], period=1,
                           start=[0, 30, 0, 0, 0], end=[30, 60, 60, 60, 60]))
    st = stints.build_stints(sh)
    assert list(st.start) == [0, 30] and list(st.end) == [30, 60]
    assert st.H[0] == frozenset({1, 3}) and st.H[1] == frozenset({2, 3})
    # an event at t = 30 belongs to the first stint (start < t <= end)
    ev = pd.DataFrame(dict(t=[30, 31], side=["H", "H"], type=["goal", "shot-on-goal"]))
    st, ev = stints.attach(st, ev)
    assert list(ev.stint) == [0, 1] and list(st.GH) == [1, 0] and list(st.FH) == [1, 1]


def test_seq_adjust_flurry():
    df = pd.DataFrame(dict(game=1, period=1, side="H", t=[1, 2, 10], rebound=[0, 1, 0], p=[.2, .5, .1]))
    out = xg.seq_adjust(df)
    assert np.allclose(out.xg, [.2, .5 * .8, .1])


def test_formula_matches_notebook():
    f = xg.formula(range(2021, 2026))
    assert "tip_2022 + tip_2023 + tip_2024 + tip_2025 +" in f and "tip_2021" not in f


def test_diff_matrix_and_forecast_factor():
    keys = config.ps_key(np.array([7, 7, 8]), np.array([2021, 2023, 2022]))   # player 7 in 2021, 2023; 8 in 2022
    D = rows.diff_matrix(keys).toarray()
    assert D.shape == (1, 3) and np.allclose(D[0], [-1 / np.sqrt(2), 1 / np.sqrt(2), 0])
    eff = pd.DataFrame(dict(key=keys, off=[1.0, 2.0, 3.0], dfn=0.0))
    fx = rapm.forecast_effects(eff, 2024, 1e4, 3e5)
    rho1 = 3e5 / (1e4 + 3e5)
    rho3 = (3e5 / 2) / (1e4 + 3e5 / 2)
    assert np.isclose(fx.off[7], 2 * rho1) and np.isclose(fx.off[8], 3 * rho3)


def test_synergy_equals_pair_sum():
    rng = np.random.default_rng(0)
    U = pd.DataFrame(rng.normal(size=(6, 3)), index=range(6))
    r = pd.DataFrame(dict(off=[np.array([0, 1, 2]), np.array([3, 4, 5, 0])]))
    f = fm.synergy(r, U, np.ones(3))
    brute = [sum(U.loc[i] @ U.loc[j] for a, i in enumerate(o) for j in o[a + 1:]) for o in r.off]
    assert np.allclose(f, brute)


def test_playoff_mask_rule():
    # one conference, two divisions of 5: top 3 of each + 2 wild cards = 8 of 10
    st0 = pd.DataFrame(dict(div=list("AAAAABBBBB"), conf="E"), index=[f"T{i}" for i in range(10)])
    T = {t: i for i, t in enumerate(st0.index)}
    pts = np.array([[100, 99, 98, 50, 40, 97, 96, 95, 94, 93]], float)
    made = project.playoff_mask(pts, st0, T)[0]
    assert made.sum() == 8 and not made[3] and not made[4] and made[8] and made[9]


class _Const:
    def __init__(self, lh, la):
        self.lh, self.la = lh, la

    def lam(self, h, a):
        return self.lh, self.la


def test_simulate_points_and_ties():
    st0 = pd.DataFrame(dict(pts=[0, 0], gp=0, otl=[1, 1]), index=["A", "B"])
    fut = pd.DataFrame(dict(home=["A"] * 4000, away=["B"] * 4000))
    pts = project.simulate(st0, fut, _Const(3.0, 3.0), NS=5, seed=0, tau=0.22)
    per_game = pts.sum(1) / 4000
    assert np.allclose(per_game, 2.22, atol=0.03)                 # 2 points + 1 per tied game


def test_ps_codes_keys():
    r = pd.DataFrame(dict(off=[np.array([5, 6])], season=[2023]))
    codes, rr = rows.ps_codes(r.off, r.season)
    assert list(codes) == [523, 623] and list(rr) == [0, 0]          # player * 100 + (season - 2000)



def test_key_encoding_roundtrip():
    p, y = np.array([8478402, 8477934, 1]), np.array([2015, 2026, 2099])
    k = config.ps_key(p, y)
    assert (config.key_player(k) == p).all() and (config.key_season(k) == y).all()


def test_mmss_tolerant_and_end_from_duration():
    assert stints.mmss("12:34") == 754 and np.isnan(stints.mmss("")) and np.isnan(stints.mmss(None))
    pbp = dict(rosterSpots=[dict(playerId=1, positionCode="C")], plays=[], homeTeam=dict(id=10))
    sh = [dict(playerId=1, teamId=10, typeCode=517, period=1, startTime="01:00", endTime="", duration="00:45"),
          dict(playerId=1, teamId=10, typeCode=517, period=1, startTime="", endTime="03:00", duration="00:30")]
    df = stints.shifts_df(pbp, sh)
    assert len(df) == 1 and df.start.iloc[0] == 60 and df.end.iloc[0] == 105
