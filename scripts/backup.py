#!/usr/bin/env python
"""Create a portable backup archive of the continuity memory database."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from continuity.backup import backup_main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(backup_main())
