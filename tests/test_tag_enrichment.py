from __future__ import annotations

import json
import sys
from pathlib import Path

from continuity import _continuity_system_guidance
from continuity.models import ContextRecord
from continuity.quality_backfill import apply_quality_backfill, build_quality_backfill_report
from continuity.retrieval import ContinuityRetriever
from continuity.store import ContinuityStore
from continuity.tag_enrichment import (
    apply_tag_suggestions,
    build_tag_messages,
    filter_corpus_generic_suggestions,
    parse_llm_json_response,
    resolve_chat_settings,
    run_tag_enrichment,
    validate_tag_suggestions,
)
from continuity.tools import CONTINUITY_ADD_SCHEMA


def _record(record_id: str = "r_fact", **overrides: object) -> ContextRecord:
    values: dict[str, object] = {
        "id": record_id,
        "kind": "user_fact",
        "title": "User is a Byzantine Catholic",
        "summary": "User is a Byzantine Catholic.",
        "tags": [],
        "entities": ["Byzantine Catholic"],
        "confidence": 0.9,
        "importance": 0.75,
        "trust_level": "built_in_memory_mirror",
    }
    values.update(overrides)
    return ContextRecord.new(**values)


def _store(tmp_path: Path, records: list[ContextRecord]) -> ContinuityStore:
    store = ContinuityStore(tmp_path / "continuity.db")
    store.migrate()
    for record in records:
        store.upsert_record(record, create_associations=False)
    return store


def test_tag_guidance_is_present_in_prompt_and_add_schema() -> None:
    guidance = _continuity_system_guidance()
    assert "Record tagging:" in guidance
    assert "religion/faith" in guidance
    tags_schema = CONTINUITY_ADD_SCHEMA["parameters"]["properties"]["tags"]
    assert "future query" in tags_schema["description"]
    assert "religion/faith" in tags_schema["description"]


def test_validate_tag_suggestions_filters_generic_existing_and_caps() -> None:
    batch = [_record(tags=["vehicle"])]
    raw = {
        "r_fact": [
            "religion",
            "vehicle",
            "user",
            "faith",
            "christianity",
            "extra",
            7,
        ],
        "unknown_record": ["religion"],
    }

    validated = validate_tag_suggestions(raw, batch, max_tags=3)

    assert validated == {"r_fact": ["religion", "faith", "christianity"]}


def test_parse_llm_json_response_accepts_code_fences() -> None:
    parsed = parse_llm_json_response('```json\n{"r_fact": ["religion", "faith"]}\n```')

    assert parsed == {"r_fact": ["religion", "faith"]}


def test_frequency_guard_rejects_tags_that_would_become_corpus_generic(tmp_path: Path) -> None:
    records = [_record(f"r_{index}", tags=["common"] if index < 5 else []) for index in range(25)]
    store = _store(tmp_path, records)
    suggestions = {
        f"r_{index}": ["common", "rare"] if index == 5 else ["common"] for index in range(5, 25)
    }

    filtered, rejected = filter_corpus_generic_suggestions(store, suggestions)

    assert [item["tag"] for item in rejected] == ["common"]
    assert rejected[0]["existing_records"] == 5
    assert rejected[0]["suggested_records"] == 20
    assert filtered == {"r_5": ["rare"]}


def test_apply_tag_suggestions_updates_tags_provenance_and_search(tmp_path: Path) -> None:
    store = _store(tmp_path, [_record()])

    applied = apply_tag_suggestions(
        store,
        {"r_fact": ["religion", "faith"]},
        model="test-model",
    )

    assert applied[0]["tags_added"] == ["religion", "faith"]
    updated = store.get_record("r_fact")
    assert updated is not None
    assert "religion" in updated.tags
    assert "faith" in updated.tags
    assert "religion" in (updated.embedding_text or "")
    provenance = updated.quality["tag_enrichment"]
    assert provenance["source"] == "llm_tag_enrichment"
    assert provenance["model"] == "test-model"
    assert provenance["tags_added"] == ["religion", "faith"]

    hits = ContinuityRetriever(store).search("religion", limit=3)

    assert any(hit.record.id == "r_fact" for hit in hits)


def test_run_tag_enrichment_batches_and_is_idempotent(tmp_path: Path) -> None:
    store = _store(tmp_path, [_record("r_one"), _record("r_two")])
    calls: list[list[dict[str, str]]] = []

    def llm(messages: list[dict[str, str]]) -> dict[str, list[str]]:
        calls.append(messages)
        payload = json.loads(messages[1]["content"])
        return {item["id"]: ["religion", "faith"] for item in payload}

    first = run_tag_enrichment(
        store,
        llm=llm,
        model="test-model",
        limit=10,
        batch_size=1,
    )
    second = run_tag_enrichment(
        store,
        llm=llm,
        model="test-model",
        limit=10,
        batch_size=1,
    )

    assert first["selected_count"] == 2
    assert first["applied_count"] == 2
    assert first["batch_count"] == 2
    assert len(calls) == 2
    assert "religion" in build_tag_messages([_record()])[0]["content"]
    assert second["selected_count"] == 0
    assert second["applied_count"] == 0
    assert len(calls) == 2


def test_run_tag_enrichment_dry_run_does_not_mutate_or_mark_state(tmp_path: Path) -> None:
    store = _store(tmp_path, [_record()])

    result = run_tag_enrichment(
        store,
        llm=lambda messages: {"r_fact": ["religion"]},
        model="test-model",
        dry_run=True,
    )

    updated = store.get_record("r_fact")
    assert result["selected_count"] == 1
    assert result["applied_count"] == 1
    assert updated is not None
    assert "religion" not in updated.tags
    assert store.get_state("tag_enrichment:last_run_at") is None


def test_quality_backfill_preserves_tag_enrichment_provenance(tmp_path: Path) -> None:
    store = _store(tmp_path, [_record()])
    apply_tag_suggestions(store, {"r_fact": ["religion"]}, model="test-model")

    clean_report = build_quality_backfill_report(store)
    assert clean_report.drift_count == 0

    record = store.get_record("r_fact")
    assert record is not None
    stale_quality = dict(record.quality)
    stale_quality["warnings"] = ["stale_warning"]
    store.upsert_record(
        ContextRecord.from_dict({**record.to_dict(), "quality": stale_quality}),
        create_associations=False,
    )

    report = apply_quality_backfill(store)

    updated = store.get_record("r_fact")
    assert updated is not None
    assert report.updated_count == 1
    assert "stale_warning" not in updated.quality.get("warnings", [])
    assert updated.quality["tag_enrichment"]["tags_added"] == ["religion"]


def test_resolve_chat_settings_reads_config_and_env_file(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("TEST_TAG_SETTING", raising=False)
    (tmp_path / "config.yaml").write_text(
        "model:\n"
        "  default: test-model\n"
        "  provider: sglang\n"
        "providers:\n"
        "  sglang:\n"
        "    base_url: http://127.0.0.1:9999/v1\n"
        "    key_env: TEST_TAG_SETTING\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("TEST_TAG_SETTING=placeholder-value\n", encoding="utf-8")

    settings = resolve_chat_settings(hermes_home=tmp_path)

    assert settings["endpoint"] == "http://127.0.0.1:9999/v1/chat/completions"
    assert settings["model"] == "test-model"
    assert "placeholder-value" in settings.values()


def test_resolve_chat_settings_fallback_without_pyyaml(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "yaml", None)
    monkeypatch.delenv("TEST_TAG_SETTING", raising=False)
    (tmp_path / "config.yaml").write_text(
        "model:\n"
        "  default: test-model\n"
        "  provider: sglang\n"
        "providers:\n"
        "  sglang:\n"
        "    base_url: http://127.0.0.1:9999/v1\n"
        "    key_env: TEST_TAG_SETTING\n"
        "web:\n"
        "  search_backend: brave-free\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("TEST_TAG_SETTING=placeholder-value\n", encoding="utf-8")

    settings = resolve_chat_settings(hermes_home=tmp_path)

    assert settings["endpoint"] == "http://127.0.0.1:9999/v1/chat/completions"
    assert settings["model"] == "test-model"
    assert "placeholder-value" in settings.values()


def test_enrich_script_help_works_outside_repo() -> None:
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(repo_root / "scripts" / "enrich-tags.py"), "--help"],
        cwd=repo_root.parent,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "Enrich continuity records" in result.stdout
