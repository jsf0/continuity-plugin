from __future__ import annotations

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_versions_dependencies_and_provider_entry_point_are_aligned() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert pyproject["project"]["version"] == "0.3.0"
    for manifest in (ROOT / "plugin.yaml", ROOT / "continuity" / "plugin.yaml"):
        text = manifest.read_text()
        assert re.search(r"^version: 0\.3\.0$", text, re.MULTILINE)
        assert "python_dependencies" not in text
    entry_points = pyproject["project"]["entry-points"]["hermes_agent.memory_providers"]
    assert entry_points["continuity"] == "continuity:register"
    assert pyproject["project"]["optional-dependencies"]["embeddings"] == [
        "sentence-transformers>=3.0,<6",
        "torch>=2.2",
    ]


def test_report_script_help_works_outside_repository_import_path(tmp_path: Path) -> None:
    script = ROOT / "scripts" / "report-record-quality.py"
    environment = dict(os.environ)
    environment["PYTHONPATH"] = ""

    result = subprocess.run(
        [sys.executable, "-S", str(script), "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert "Report or backfill quality metadata" in result.stdout


def test_configuration_docs_cover_current_defaults_and_semantic_tier() -> None:
    text = (ROOT / "docs" / "CONFIGURATION.md").read_text()

    assert "run_on_initialize: true" in text
    assert "run_on_turn: true" in text
    assert "### `semantic_candidates" in text
    assert "### `reranker.score_activation`" in text
    assert "Default: `true` for both." in text
    assert "all-session" in text


def test_smoke_test_requires_the_real_installed_provider() -> None:
    text = (ROOT / "scripts" / "smoke-test.sh").read_text()

    assert "using in-repo provider" not in text
    assert "load_memory_provider" in text
    assert "continuity_config" not in text
