from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from continuity import ContinuityProvider
from continuity.config import DreamConfig, RetrievalGateConfig
from continuity.dream import run_dream_cycle
from continuity.memory_mirror import build_mirrored_memory_record
from continuity.models import ContextRecord
from continuity.quality_backfill import apply_quality_backfill
from continuity.retrieval import ContinuityRetriever
from continuity.store import ContinuityStore
from continuity.tools import handle_prune_stale


def _record(record_id: str, **overrides) -> ContextRecord:
    values = {
        "id": record_id,
        "kind": "environment_fact",
        "title": record_id,
        "summary": f"{record_id} alpha durable memory with enough detail for retrieval.",
        "tags": ["alpha"],
        "confidence": 0.9,
        "importance": 0.8,
    }
    values.update(overrides)
    return ContextRecord.from_dict(values)


def _store(tmp_path: Path) -> ContinuityStore:
    store = ContinuityStore(tmp_path / "continuity.db")
    store.migrate()
    return store


def test_invalid_dry_run_fails_closed_without_deleting(tmp_path: Path) -> None:
    store = _store(tmp_path)
    record = _record("expired", expires_at="2020-01-01T00:00:00Z")
    store.upsert_record(record)

    result = handle_prune_stale(store, {"dry_run": "not-a-boolean", "mode": "delete"})

    assert result["success"] is False
    assert result["dry_run"] is True
    assert store.get_record("expired") is not None


def test_record_update_removes_obsolete_association_edges(tmp_path: Path) -> None:
    store = _store(tmp_path)
    first = _record("first", tags=["shared"])
    second = _record("second", tags=["shared"])
    store.upsert_record(first)
    store.upsert_record(second)
    assert store.list_association_edges("first")

    updated = ContextRecord.from_dict({**first.to_dict(), "tags": ["unrelated"]})
    store.upsert_record(updated)

    assert store.list_association_edges("first") == []


def test_missing_vector_metric_uses_active_records_and_current_model(tmp_path: Path) -> None:
    provider = ContinuityProvider()
    provider.initialize(
        session_id="vector-metrics",
        hermes_home=str(tmp_path),
        continuity_config={
            "vector": {
                "enabled": True,
                "backend": "sqlite-hash",
                "embedding_model": "current",
            }
        },
    )
    assert provider._store is not None
    active = _record("active")
    archived = replace(_record("archived"), status="archived")
    provider._store.upsert_record(active)
    provider._store.upsert_record(archived)
    provider._store.upsert_vector(record_id="active", model="old", dimensions=1, vector=[1.0])
    provider._store.upsert_vector(record_id="archived", model="current", dimensions=1, vector=[1.0])

    assert provider._records_missing_vectors() == 1


def test_report_dream_records_last_attempt_and_safe_modes_differ(tmp_path: Path) -> None:
    store = _store(tmp_path)
    old = _record(
        "old",
        importance=0.1,
        trust_level="session_extracted",
        updated_at="2025-01-01T00:00:00Z",
    )
    store.upsert_record(old)
    config = DreamConfig(enabled=True, mode="report")

    run_dream_cycle(store, config, mode="report", stale_after_days=1)
    assert store.get_state("dream:last_run_at") is not None

    safe = run_dream_cycle(store, config, mode="archive-safe", stale_after_days=1)
    assert safe["archived_ids"] == []
    assert store.get_record("old").status == "active"

    aggressive = run_dream_cycle(store, config, mode="archive-all-candidates", stale_after_days=1)
    assert aggressive["archived_ids"] == ["old"]
    assert store.get_record("old").status == "archived"


def test_retrieval_marks_access_without_changing_content_update_time(tmp_path: Path) -> None:
    store = _store(tmp_path)
    old_timestamp = "2025-01-01T00:00:00Z"
    record = replace(_record("old"), updated_at=old_timestamp)
    store.upsert_record(record)

    hits = ContinuityRetriever(
        store, gate_config=RetrievalGateConfig(min_base_relevance=0.01)
    ).search("alpha", limit=1)

    assert hits
    updated = store.get_record("old")
    assert updated is not None
    assert updated.last_accessed_at is not None
    assert updated.updated_at == old_timestamp


def test_quality_backfill_does_not_refresh_content_timestamp(tmp_path: Path) -> None:
    store = _store(tmp_path)
    old_timestamp = "2025-01-01T00:00:00Z"
    record = replace(_record("old"), updated_at=old_timestamp, quality={})
    store.upsert_record(record)

    apply_quality_backfill(store)

    updated = store.get_record("old")
    assert updated is not None
    assert updated.updated_at == old_timestamp


def test_explicit_add_rejects_secret_metadata(tmp_path: Path) -> None:
    provider = ContinuityProvider()
    provider.initialize(session_id="add-safety", hermes_home=str(tmp_path))

    result = json.loads(
        provider.handle_tool_call(
            "continuity_add",
            {
                "kind": "environment_fact",
                "title": "Safe title",
                "summary": "A safe durable fact.",
                "entities": ["api_key=xxxxxxxxxxxx"],
            },
        )
    )

    assert result["success"] is False
    assert provider._store is not None
    assert provider._store.count_records() == 0


def test_mirror_identity_includes_project_scope() -> None:
    first = build_mirrored_memory_record(
        action="add",
        target="memory",
        content="Decision: use alpha sequencing.",
        scope_project="one",
    )
    second = build_mirrored_memory_record(
        action="add",
        target="memory",
        content="Decision: use alpha sequencing.",
        scope_project="two",
    )

    assert first is not None and second is not None
    assert first.id != second.id
