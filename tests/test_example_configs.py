from __future__ import annotations

import subprocess
from pathlib import Path

from continuity.config import ContinuityConfig
from continuity.tag_enrichment import _parse_simple_yaml_mapping

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "examples" / "config"


def _load_continuity(path: Path) -> dict[str, object]:
    parsed = _parse_simple_yaml_mapping(path.read_text(encoding="utf-8"))
    memory = parsed.get("memory")
    assert isinstance(memory, dict)
    assert memory.get("provider") == "continuity"
    continuity = memory.get("continuity")
    assert isinstance(continuity, dict)
    return continuity


def test_conservative_example_config_is_dependency_free_starter() -> None:
    path = CONFIG_DIR / "conservative.yaml"
    config = ContinuityConfig.from_mapping(_load_continuity(path))

    assert config.vector_enabled is True
    assert config.vector_backend == "sqlite-hash"
    assert config.reranker_enabled is False
    assert config.reranker_backend == "none"
    assert config.association_graph.enabled is True
    assert config.pinned_system_prompt.enabled is True
    assert config.dream.enabled is False
    assert "kinds: [user_preference, user_fact, project_convention]" in path.read_text(
        encoding="utf-8"
    )


def test_realistic_example_config_matches_live_embedding_and_reranker_config() -> None:
    path = CONFIG_DIR / "realistic.yaml"
    config = ContinuityConfig.from_mapping(_load_continuity(path))

    assert config.vector_enabled is True
    assert config.vector_backend == "sentence-transformers"
    assert config.embedding_model == "mixedbread-ai/mxbai-embed-large-v1"
    assert config.reranker_enabled is True
    assert config.reranker_backend == "sentence-transformers"
    assert config.reranker_model == "mixedbread-ai/mxbai-rerank-base-v2"
    assert config.reranker_min_score == 0.15
    assert config.association_graph.enabled is True
    assert config.pinned_system_prompt.enabled is True
    assert config.pinned_system_prompt.kinds == (
        "user_preference",
        "user_fact",
        "project_convention",
    )


def test_install_script_prints_example_configs() -> None:
    script = ROOT / "scripts" / "install.sh"
    for profile in ("conservative", "realistic"):
        result = subprocess.run(
            [str(script), "--print-config", profile],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )

        assert result.returncode == 0, result.stderr
        assert result.stdout == (CONFIG_DIR / f"{profile}.yaml").read_text(encoding="utf-8")


def test_install_script_rejects_unknown_config_profile() -> None:
    result = subprocess.run(
        [str(ROOT / "scripts" / "install.sh"), "--print-config", "bogus"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )

    assert result.returncode == 2
    assert "Unknown configuration profile" in result.stderr
