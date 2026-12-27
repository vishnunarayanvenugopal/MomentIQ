import copy
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import assemble_explainer as A  # noqa: E402


@pytest.fixture(scope="session")
def plan():
    return A.load_plan()


@pytest.fixture(scope="session")
def frozen(plan):
    return A.build_timeline(plan, A.frozen_vo_rows(plan))


@pytest.fixture()
def mutable_plan(plan):
    return copy.deepcopy(plan)
