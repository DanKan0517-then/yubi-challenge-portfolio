import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from pmsim import market, clients  # noqa: E402
from pmsim.models import Universe  # noqa: E402


@pytest.fixture(scope="session")
def assets():
    return market.load_assets(os.path.join(ROOT, "data", "assets.json"))


@pytest.fixture(scope="session")
def uni(assets):
    return Universe(assets)


@pytest.fixture(scope="session")
def sample_clients():
    return clients.load(os.path.join(ROOT, "data", "clients.json"))


@pytest.fixture
def rng():
    return np.random.default_rng(1234)
