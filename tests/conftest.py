# /// script
# requires-python = ">=3.11"
# dependencies = ["pytest>=8.0", "torch>=2.5"]
# ///
import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: loads real models; opt-in via -m slow")
