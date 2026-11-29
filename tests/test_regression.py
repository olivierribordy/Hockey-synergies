"""Regression tests against results of the original notebook, on the real data.

Run with the data directory set, e.g.
    HSYN_DATA=~/hockey/data pytest -m data tests/test_regression.py
They are skipped when HSYN_DATA is not set. Most take minutes (marked slow).
"""
import os

import numpy as np
import pandas as pd
import pytest

import hsyn
from hsyn import config, evaluate, finishing, special, workflow, xg

DATA = os.environ.get("HSYN_DATA")
pytestmark = [pytest.mark.data,
              pytest.mark.skipif(not DATA or not (config.path("stints_x_2025.parquet")).exists(),
                                 reason="HSYN_DATA not set or data missing")]
YEARS = [2021, 2022, 2023, 2024, 2025, 2026]


def close(x, exp):
    v, tol = exp
    assert abs(x - v) <= tol, f"{x:.4f} vs expected {v} +- {tol}"


@pytest.fixture(scope="module")
def shots():
    hsyn.set_data_dir(DATA)
    return finishing.shots_with_goalies(YEARS)


@pytest.mark.slow
def test_game_backtests(shots, expected):
    BT = pd.concat([evaluate.backtest_v2(S, shots, L_FIN_G=finishing.L_FIN) for S in (2023, 2024, 2025)])   # Nov. 2026 setting
    tab = evaluate.summarize(BT, ["v1", "v1+pp", "v1+fg", "v2"], "v1")
    close(tab.loc["v1", "logloss"], expected["backtest_v1_loglink_logloss"])
    close(tab.loc["v2", "logloss"], expected["backtest_v2_logloss"])
    close(evaluate.calibration(BT, "v2")[0]["slope"], expected["backtest_v2_calibration_slope"])


@pytest.mark.slow
def test_xg_cv_auc(expected):
    from sklearn.metrics import roc_auc_score
    yrs = [2021, 2022, 2023, 2024, 2025]
    allx = xg.prep_xg(xg.load_shots(yrs), yrs)
    oof, _ = xg.cv_xg(allx, {"season": xg.formula(yrs)})
    close(roc_auc_score(allx.loc[oof["season"].index].goal, oof["season"]), expected["xg_cv_auc_season_model"])


def test_finishing_spread(shots, expected):
    ff = finishing.fit_finishing(shots)
    s = finishing.attach_effects(shots, ff["phi"], ff["gam"])
    fin, _ = finishing.season_tables(s)
    close(fin[fin.shots >= 100].phi.std(), expected["finishing_sd_phi_regulars"])


@pytest.mark.slow
def test_pp_kappas(expected):
    F = workflow.final_model(YEARS, tag="regression-test")
    close(F["ppfit"]["k_o"], expected["pp_kappa_o"])
    close(F["ppfit"]["k_d"], expected["pp_kappa_d"])
    close(F["ppfit"]["rate"], expected["pp_rate_xg60"])
