import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))        # tests/synth.py


@pytest.fixture(scope="session")
def expected():
    return json.loads((pathlib.Path(__file__).parent / "expected.json").read_text())
