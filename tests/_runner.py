"""Bundled stdlib test runner (§16, §18).

Runs the offline suite with no third-party dependency — ``unittest`` discovers
the ``test_*.py`` modules, so ``python tests/_runner.py`` works without ``pytest``
(``difflib`` and ``sqlite3`` stand in for ``rapidfuzz`` / ``duckdb``).

Equivalent to ``pytest -q`` for this package's offline tests.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    sys.path.insert(0, str(ROOT))
    loader = unittest.TestLoader()
    suite = loader.discover(str(ROOT / "tests"), pattern="test_*.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
