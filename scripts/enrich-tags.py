#!/usr/bin/env python
"""Enrich continuity records with LLM-suggested retrieval tags."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from continuity.tag_enrichment import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
