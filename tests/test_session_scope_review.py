from __future__ import annotations

import json
from pathlib import Path

from continuity import ContinuityProvider
from continuity.models import ContextRecord


def _provider(tmp_path: Path, *, min_turns: int = 1) -> ContinuityProvider:
    provider = ContinuityProvider()
    provider.initialize(
        session_id="old-session",
        hermes_home=str(tmp_path),
        continuity_config={"consolidate_min_turns": min_turns},
    )
    return provider


def test_initialize_honors_supplied_cwd(tmp_path: Path, monkeypatch) -> None:
    supplied = tmp_path / "supplied-project"
    environment = tmp_path / "environment-project"
    supplied.mkdir()
    environment.mkdir()
    monkeypatch.setenv("TERMINAL_CWD", str(environment))
    provider = ContinuityProvider()

    provider.initialize(session_id="s", hermes_home=str(tmp_path), cwd=str(supplied))

    assert provider._project is not None
    assert provider._project.root == supplied


def test_session_switch_rebinds_current_session(tmp_path: Path) -> None:
    provider = _provider(tmp_path)

    provider.on_session_switch("new-session")

    assert provider._session_id == "new-session"


def test_session_end_uses_stored_observations_when_messages_are_empty(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    provider.sync_turn(
        "Remember: I prefer foundation-first sequencing.",
        "Noted.",
        session_id="old-session",
    )

    provider.on_session_end([])

    assert provider._store is not None
    assert any("foundation-first" in record.summary for record in provider._store.list_records())
    assert provider._store.list_unconsolidated_observations("old-session") == []


def test_memory_replace_uses_previous_content(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    old = "I prefer alpha sequencing."
    new = "I prefer beta sequencing."
    provider.on_memory_write("add", "user", old)

    provider.on_memory_write("replace", "user", new, metadata={"previous_content": old})

    assert provider._store is not None
    summaries = [record.summary for record in provider._store.list_records()]
    assert any(new in summary for summary in summaries)
    assert not any(old in summary for summary in summaries)


def test_pinned_records_respect_current_project_scope(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    assert provider._store is not None
    current = "current-project"
    other = "other-project"
    for project, marker in ((current, "current-marker"), (other, "other-marker")):
        provider._store.upsert_record(
            ContextRecord.new(
                id=f"record-{project}",
                kind="user_preference",
                title=marker,
                summary=f"{marker} durable preference",
                scope_project=project,
                importance=0.95,
                confidence=0.95,
            )
        )
    provider._project = type(provider._project)(
        project_id=f"path:{current}",
        root=tmp_path,
        display_name=current,
    )

    prompt = provider.system_prompt_block()

    assert "current-marker" in prompt
    assert "other-marker" not in prompt


def test_records_from_previous_session_remain_searchable_after_switch(tmp_path: Path) -> None:
    provider = _provider(tmp_path)
    provider.sync_turn(
        "Remember: I prefer foundation-first sequencing.",
        "Noted.",
        session_id="old-session",
    )
    provider.on_session_end([])

    provider.on_session_switch("new-session")
    result = json.loads(
        provider.handle_tool_call("continuity_search", {"query": "foundation-first", "limit": 5})
    )

    assert result["success"] is True
    assert any("foundation-first" in item["summary"] for item in result["results"])
