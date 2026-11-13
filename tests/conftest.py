import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def panel():
    from forecast.data import load_sales, make_panel
    return make_panel(load_sales())


@pytest.fixture(scope="session")
def study():
    """The full study, run once for the whole test session (about a minute)."""
    from forecast.pipeline import run
    return run()
