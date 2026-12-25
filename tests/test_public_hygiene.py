"""Guard against personal paths or credentials leaking into public code/examples."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC_PATHS = [
    *sorted((ROOT / "continuity").rglob("*.py")),
    *sorted((ROOT / "examples").rglob("*")),
    ROOT / "README.md",
    *sorted((ROOT / "docs").glob("*.md")),
]
PATTERNS = {
    "home path": re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+"),
    "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "token": re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b"),
}


def test_public_code_and_examples_have_no_personal_paths_or_credentials() -> None:
    offenders: list[str] = []
    for path in PUBLIC_PATHS:
        if not path.is_file() or path.suffix in {".png", ".pyc"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for label, pattern in PATTERNS.items():
            if pattern.search(text):
                offenders.append(f"{path.relative_to(ROOT)}: {label}")

    assert offenders == []
