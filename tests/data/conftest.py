"""Make tests/data helpers importable (pytest runs with --import-mode=importlib)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from data_fixtures import overpass_json  # noqa: E402,F401  (fixture re-export)
