from __future__ import annotations

import json
from pathlib import Path

from continuity import ContinuityProvider
from continuity.context_labels import ContextLabelSet, context_to_mapping
from continuity.models import ContextRecord


def _provider(tmp_path: Path) -> ContinuityProvider:
    provider = ContinuityProvider()
    provider.initialize(
        session_id="integration-session",
        hermes_home=str(tmp_path),
        cwd=str(tmp_path),
        agent_identity="test-profile",
        user_id="test-user",
        continuity_config={"retrieval_gates": {"min_base_relevance": 0.1}},
    )
    return provider


def _record(
    record_id: str,
    summary: str,
    *,
    scope_project: str | None = None,
    context: ContextLabelSet | None = None,
) -> ContextRecord:
    return ContextRecord.new(
        id=record_id,
        kind="artifact_summary",
        title="ifconfig alias syntax",
        summary=summary,
        scope_project=scope_project,
        tags=["ifconfig", "alias"],
        entities=["ifconfig"],
        confidence=0.9,
        importance=0.9,
        quality={"context": context_to_mapping(context)} if context else {},
    )


def _context(value: str) -> ContextLabelSet:
    return ContextLabelSet(
        labels={"os": value},
        partition_keys=frozenset({"os"}),
        collision_risk="high",
    )


def test_search_and_prefetch_honor_query_context(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    assert provider._store is not None
    provider._store.upsert_record(
        _record(
            "openbsd",
            "OpenBSD ifconfig alias syntax uses alias address.",
            context=_context("openbsd"),
        ),
        create_associations=False,
    )
    provider._store.upsert_record(
        _record(
            "linux",
            "Linux ifconfig alias syntax uses a colon-suffixed interface.",
            context=_context("linux"),
        ),
        create_associations=False,
    )
    context = {"labels": {"os": "openbsd"}, "partition_keys": ["os"]}

    search = json.loads(
        provider.handle_tool_call(
            "continuity_search",
            {"query": "ifconfig alias syntax", "query_context": context, "limit": 5},
        )
    )
    prefetch = provider.prefetch("ifconfig alias syntax", query_context=context)

    assert [item["id"] for item in search["results"]] == ["openbsd"]
    assert "OpenBSD" in prefetch
    assert "Linux" not in prefetch


def test_default_search_and_crud_enforce_project_scope(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    assert provider._store is not None
    current = provider._project.display_name
    for project, marker in ((current, "current"), ("other", "other")):
        provider._store.upsert_record(
            _record(marker, f"{marker} ifconfig alias syntax durable fact", scope_project=project),
            create_associations=False,
        )

    search = json.loads(
        provider.handle_tool_call(
            "continuity_search", {"query": "ifconfig alias syntax", "limit": 5}
        )
    )
    other_get = json.loads(provider.handle_tool_call("continuity_get", {"id": "other"}))
    current_get = json.loads(provider.handle_tool_call("continuity_get", {"id": "current"}))

    assert {item["id"] for item in search["results"]} == {"current"}
    assert other_get["success"] is False
    assert current_get["success"] is True


def test_precompress_extracts_durable_records_without_consolidating_observations(
    tmp_path: Path,
) -> None:
    provider = _provider(tmp_path)
    provider.sync_turn(
        "Remember: I prefer foundation-first sequencing.",
        "Noted.",
        session_id="integration-session",
    )

    result = provider.on_pre_compress(
        [
            {"role": "user", "content": "Remember: I prefer foundation-first sequencing."},
            {"role": "assistant", "content": "Noted."},
        ]
    )

    assert result == ""
    assert provider._store is not None
    assert any("foundation-first" in record.summary for record in provider._store.list_records())
    assert len(provider._store.list_unconsolidated_observations("integration-session")) == 1


def test_queue_prefetch_populates_next_turn_cache(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    assert provider._store is not None
    provider._store.upsert_record(
        _record("cached", "A durable cached memory with foundation-first sequencing."),
        create_associations=False,
    )

    provider.queue_prefetch("foundation-first", session_id="integration-session")
    key = ("integration-session", "foundation-first")
    assert key in provider._prefetch_cache
    output = provider.prefetch("foundation-first", session_id="integration-session")

    assert "foundation-first" in output
    assert key not in provider._prefetch_cache


def test_initialize_passes_embedding_batch_size(tmp_path: Path, monkeypatch) -> None:
    captured = {}

    def fake_index(backend, records, **kwargs):
        captured.update(kwargs)

    monkeypatch.setattr("continuity.index_records", fake_index)
    provider = ContinuityProvider()
    provider.initialize(
        session_id="batch-session",
        hermes_home=str(tmp_path),
        continuity_config={"vector": {"enabled": True, "backend": "sqlite-hash", "batch_size": 7}},
    )

    assert captured["batch_size"] == 7
