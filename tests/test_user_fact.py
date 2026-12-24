from __future__ import annotations

import json
from pathlib import Path

from continuity import ContinuityProvider
from continuity.config import ContinuityConfig
from continuity.facets import facets_for_record
from continuity.memory_mirror import build_mirrored_memory_record
from continuity.models import ALLOWED_KINDS, ContextRecord
from continuity.project import ProjectContext, build_project_capsule
from continuity.retrieval import PERSONAL_KINDS, ContinuityRetriever
from continuity.staleness import find_stale_candidates
from continuity.store import ContinuityStore
from continuity.tools import CONTINUITY_ADD_SCHEMA


def make_record(
    record_id: str = "r_user_fact",
    *,
    kind: str = "user_fact",
    summary: str = "Joseph is a Byzantine Catholic.",
    **overrides: object,
) -> ContextRecord:
    values: dict[str, object] = {
        "id": record_id,
        "kind": kind,
        "title": "Biographical fact",
        "summary": summary,
        "importance": 0.95,
        "confidence": 0.95,
        "trust_level": "explicit_user",
    }
    values.update(overrides)
    return ContextRecord.from_dict(values)


def initialized_provider(tmp_path: Path) -> ContinuityProvider:
    provider = ContinuityProvider()
    provider.initialize(
        session_id="user-fact-test",
        hermes_home=str(tmp_path / "hermes"),
        continuity_config={},
    )
    return provider


def call(
    provider: ContinuityProvider, tool_name: str, args: dict[str, object]
) -> dict[str, object]:
    return json.loads(provider.handle_tool_call(tool_name, args))


def test_user_fact_is_allowed_and_advertised_by_the_add_tool() -> None:
    assert "user_fact" in ALLOWED_KINDS
    schema_kinds = CONTINUITY_ADD_SCHEMA["parameters"]["properties"]["kind"]["enum"]
    assert "user_fact" in schema_kinds
    assert sorted(ALLOWED_KINDS) == schema_kinds
    assert make_record().kind == "user_fact"


def test_personal_kinds_contain_only_allowed_personal_kinds() -> None:
    assert set(PERSONAL_KINDS) == {"user_preference", "user_fact"}
    assert PERSONAL_KINDS <= ALLOWED_KINDS


def test_user_fact_gets_personal_fact_facet() -> None:
    facets = facets_for_record(make_record())
    assert "personal_fact" in facets
    assert "personal_preference" not in facets


def test_memory_mirror_classifies_user_facts_and_preferences() -> None:
    fact = build_mirrored_memory_record(
        action="add",
        target="user",
        content="User is a Byzantine Catholic.",
        scope_project=None,
    )
    preference = build_mirrored_memory_record(
        action="add",
        target="user",
        content="Avery prefers foundation-first sequencing.",
        scope_project=None,
    )

    assert fact is not None
    assert fact.kind == "user_fact"
    assert "user-fact" in fact.tags
    assert fact.trust_level == "built_in_memory_mirror"
    assert preference is not None
    assert preference.kind == "user_preference"


def test_continuity_add_accepts_user_fact_and_rejects_dead_kind_names(tmp_path: Path) -> None:
    provider = initialized_provider(tmp_path)

    added = call(
        provider,
        "continuity_add",
        {
            "id": "r_added_user_fact",
            "kind": "user_fact",
            "title": "Vehicle",
            "summary": "Joseph bought a 2002 Porsche 911 Carrera coupe with 25,000 miles.",
            "importance": 0.9,
        },
    )
    rejected = call(
        provider,
        "continuity_add",
        {"kind": "vehicle_fact", "title": "Vehicle", "summary": "Duplicate kind name."},
    )

    assert added["success"] is True
    assert added["record"]["kind"] == "user_fact"
    assert rejected["success"] is False
    assert "kind" in str(rejected["error"])


def test_user_fact_is_pinned_by_default(tmp_path: Path) -> None:
    provider = initialized_provider(tmp_path)
    assert provider._store is not None
    provider._store.upsert_record(make_record(summary="User is a Byzantine Catholic."))

    block = provider.system_prompt_block()

    assert "CONTINUITY PINNED MEMORY" in block
    assert "- [user_fact] User is a Byzantine Catholic." in block


def test_config_default_pinned_kinds_include_user_fact() -> None:
    config = ContinuityConfig.from_mapping({})

    assert config.pinned_system_prompt.kinds == (
        "user_preference",
        "user_fact",
        "project_convention",
    )


def test_user_fact_is_protected_from_age_based_staleness() -> None:
    old_timestamps = {
        "created_at": "2020-01-01T00:00:00Z",
        "updated_at": "2020-01-01T00:00:00Z",
        "importance": 0.1,
        "trust_level": "agent_observed",
    }
    fact = make_record("r_old_fact", **old_timestamps)
    lesson = make_record(
        "r_old_lesson",
        kind="lesson_learned",
        summary="Old low-importance lesson about guard-proxy.",
        **old_timestamps,
    )

    candidates = find_stale_candidates([fact, lesson], stale_after_days=180, limit=10)

    assert [candidate.record_id for candidate in candidates] == ["r_old_lesson"]


def test_project_capsule_includes_user_facts_section() -> None:
    project = ProjectContext(project_id="git:repo", root=Path("/tmp/repo"), display_name="repo")
    capsule = build_project_capsule(
        project,
        [
            make_record(
                "r_project_fact",
                summary="Joseph operates the repo from a OpenBSD workstation.",
                scope_project="repo",
            )
        ],
    )

    assert "User facts:" in capsule.summary
    assert "OpenBSD workstation" in capsule.summary


def test_personal_query_boosts_user_fact_record(tmp_path: Path) -> None:
    store = ContinuityStore(tmp_path / "continuity.db")
    store.migrate()
    store.upsert_record(
        make_record(
            "r_faith",
            title="Faith: Byzantine Catholic",
            summary="Joseph is a Byzantine Catholic.",
            tags=["faith", "byzantine", "catholic"],
            entities=["Byzantine Catholic"],
        )
    )

    hits = ContinuityRetriever(store).search("what is my Byzantine Catholic faith", limit=3)

    assert [hit.record.id for hit in hits] == ["r_faith"]
    assert "personal_query" in hits[0].reasons
