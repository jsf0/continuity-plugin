#!/usr/bin/env python
"""Restore a continuity memory backup archive into a Hermes install."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from continuity.backup import restore_main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(restore_main())
