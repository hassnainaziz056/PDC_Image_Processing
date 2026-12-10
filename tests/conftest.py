import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GUI = os.path.join(ROOT, "gui")
if GUI not in sys.path:
    sys.path.insert(0, GUI)

import engine as eng  # noqa: E402


@pytest.fixture(scope="session")
def engine():
    try:
        return eng.Engine()
    except eng.EngineNotBuiltError as e:
        pytest.skip(f"engine not built: {e}")


@pytest.fixture(scope="session")
def rng():
    return np.random.default_rng(1234)


def random_image(rng, h, w, c):
    shape = (h, w) if c == 1 else (h, w, c)
    return rng.integers(0, 256, shape, dtype=np.uint8)
