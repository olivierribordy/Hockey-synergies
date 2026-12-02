import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))        # tests/synth.py


@pytest.fixture(scope="session")
def expected():
    return json.loads((pathlib.Path(__file__).parent / "expected.json").read_text())


@pytest.fixture(autouse=True)
def first_season_2021():
    """Synthetic and regression data start in 2021."""
    from hsyn import config
    prev = config.FIRST_SEASON
    config.set_first_season(2021)
    yield
    config.set_first_season(prev)
