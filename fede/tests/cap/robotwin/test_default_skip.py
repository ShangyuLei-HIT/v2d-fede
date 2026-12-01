import os

import pytest

pytestmark = pytest.mark.skipif(os.getenv("CAP_ROBOTWIN_TESTS") != "1", reason="RoboTwin disabled by default")

def test_robotwin_opt_in_placeholder():
    assert os.getenv("CAP_ROBOTWIN_TESTS") == "1"
