from __future__ import annotations

from types import SimpleNamespace

from continuity.dynamic_expansion import propose_expansion_terms
from continuity.metadata_extraction import extract_metadata
from continuity.models import ContextRecord
from continuity.retrieval import (
    CandidateScore,
    ContinuityRetriever,
    _apply_metadata_score,
)
from continuity.store import ContinuityStore
from continuity.vocabulary import CorpusTermStats


def _record(
    record_id: str,
    *,
    kind: str,
    title: str,
    summary: str,
    tags: list[str],
    entities: list[str],
    trust_level: str = "built_in_memory_mirror",
) -> ContextRecord:
    return ContextRecord.new(
        id=record_id,
        kind=kind,
        title=title,
        summary=summary,
        tags=tags,
        entities=entities,
        confidence=0.9,
        importance=0.8,
        trust_level=trust_level,
    )


def _generic_user_store(tmp_path) -> ContinuityStore:
    store = ContinuityStore(tmp_path / "continuity.db")
    store.migrate()
    store.upsert_record(
        _record(
            "r_byzantine",
            kind="user_fact",
            title="User is a Byzantine Catholic",
            summary="User is a Byzantine Catholic.",
            tags=["built-in-memory", "memory-target:user", "user-fact"],
            entities=["Byzantine Catholic", "Byzantine Catholic User"],
        ),
        create_associations=False,
    )
    store.upsert_record(
        _record(
            "r_webui",
            kind="environment_fact",
            title="Hermes WebUI deployment note",
            summary=(
                "Hermes WebUI systemd USER unit runs bootstrap.py --foreground; "
                "server.py listens on port 8080."
            ),
            tags=["built-in-memory", "environment-fact", "memory-target:memory"],
            entities=["USER", "bootstrap.py", "server.py", "hermes-webui"],
        ),
        create_associations=False,
    )
    return store


def test_generic_user_token_no_longer_lets_webui_entity_noise_outrank_fact(tmp_path) -> None:
    store = _generic_user_store(tmp_path)
    debug = ContinuityRetriever(store, association_enabled=False).debug_search(
        "User is a Byzantine Catholic", limit=5
    )

    selected = debug["selected"]
    assert selected and selected[0].record.id == "r_byzantine"
    assert selected[0].entity_score > 0
    assert "entity" in selected[0].reasons
    webui = next(
        candidate
        for candidate in [*selected, *debug["rejected"]]
        if candidate.record.id == "r_webui"
    )
    assert webui.entity_score == 0
    assert "entity" not in webui.reasons
    expansion_terms = {term["term"] for term in debug["dynamic_expansion"]}
    assert "bootstrap.py" not in expansion_terms
    assert "server.py" not in expansion_terms


def test_propose_expansion_ignores_candidate_anchored_only_by_generic_user_entity(tmp_path) -> None:
    record = _record(
        "r_webui",
        kind="environment_fact",
        title="Hermes WebUI deployment note",
        summary="systemd USER unit runs bootstrap.py and server.py.",
        tags=["memory-target:memory"],
        entities=["USER", "bootstrap.py", "server.py", "hermes-webui"],
    )
    store = ContinuityStore(tmp_path / "continuity.db")
    store.migrate()
    candidate = SimpleNamespace(record=record, base_relevance=1.0, tag_score=0.0, entity_score=1.0)

    terms = propose_expansion_terms(
        {"user", "byzantine", "catholic"},
        [candidate],
        store,
        CorpusTermStats.from_records([record]),
    )

    assert terms == []


def test_metadata_scoring_matches_multiword_entities_but_ignores_generic_tokens(tmp_path) -> None:
    records = [
        _record(
            "r_byzantine",
            kind="user_fact",
            title="User is a Byzantine Catholic",
            summary="User is a Byzantine Catholic.",
            tags=["user-fact"],
            entities=["Byzantine Catholic"],
            trust_level="explicit_user",
        ),
        _record(
            "r_webui",
            kind="environment_fact",
            title="Hermes WebUI note",
            summary="systemd USER unit.",
            tags=["environment-fact"],
            entities=["USER"],
            trust_level="explicit_user",
        ),
    ]
    store = ContinuityStore(tmp_path / "continuity.db")
    store.migrate()
    for record in records:
        store.upsert_record(record, create_associations=False)
    stats = CorpusTermStats.from_records(records)

    fact_candidate = CandidateScore(records[0])
    _apply_metadata_score(fact_candidate, {"byzantine", "catholic", "user"}, stats)
    decoy_candidate = CandidateScore(records[1])
    _apply_metadata_score(decoy_candidate, {"user"}, stats)

    assert fact_candidate.entity_score > 0
    assert "entity" in fact_candidate.reasons
    assert decoy_candidate.entity_score == 0
    assert "entity" not in decoy_candidate.reasons


def test_capitalized_phrase_extraction_drops_sentence_start_junk() -> None:
    extracted = extract_metadata(
        "systemd USER unit uses Type=simple on Port 8080. "
        "NOTE: OpenBSD. Specific eval fixture behavior."
    )

    assert "OpenBSD" in extracted.entities
    for junk in ("USER", "Type", "Port", "NOTE", "Specific"):
        assert junk not in extracted.entities
