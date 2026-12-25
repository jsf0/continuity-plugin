from __future__ import annotations

import math
from pathlib import Path

import pytest

from continuity.config import RetrievalGateConfig
from continuity.embeddings import VectorHit
from continuity.models import ContextRecord
from continuity.reranking import SentenceTransformersRerankerBackend
from continuity.retrieval import ContinuityRetriever
from continuity.store import ContinuityStore


class StubVectorBackend:
    def __init__(self, hits: list[VectorHit]) -> None:
        self.hits = hits

    def is_available(self) -> bool:
        return True

    def upsert(self, record_id: str, text: str) -> None:
        return None

    def delete(self, record_id: str) -> None:
        return None

    def search(self, query: str, limit: int) -> list[VectorHit]:
        return self.hits[:limit]


def _record(
    record_id: str,
    title: str,
    summary: str,
    *,
    kind: str = "environment_fact",
    scope_project: str | None = None,
    tags: list[str] | None = None,
) -> ContextRecord:
    return ContextRecord.new(
        id=record_id,
        kind=kind,
        title=title,
        summary=summary,
        scope_project=scope_project,
        tags=tags or [],
        confidence=0.9,
        importance=0.8,
    )


def _store(tmp_path: Path, records: list[ContextRecord]) -> ContinuityStore:
    store = ContinuityStore(tmp_path / "continuity.db")
    store.migrate()
    for record in records:
        store.upsert_record(record)
    return store


def test_semantic_offer_does_not_displace_only_direct_hit(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        [
            _record("direct", "alpha exact", "alpha exact match"),
            _record("semantic", "semantic only", "no lexical overlap"),
        ],
    )
    retriever = ContinuityRetriever(
        store, vector_backend=StubVectorBackend([VectorHit("semantic", 0.7)])
    )

    hits = retriever.search("alpha", limit=1)

    assert [hit.record.id for hit in hits] == ["direct"]


def test_semantic_offer_does_not_seed_graph_noise(tmp_path: Path) -> None:
    direct = _record("direct", "alpha exact", "alpha exact match")
    semantic = _record("semantic", "semantic only", "no lexical overlap")
    neighbor = _record("neighbor", "unrelated", "unrelated neighbor")
    store = _store(tmp_path, [direct, semantic, neighbor])
    store.upsert_association_edge(
        "semantic", "neighbor", strength=1.0, edge_type="semantic_similarity"
    )
    retriever = ContinuityRetriever(
        store, vector_backend=StubVectorBackend([VectorHit("semantic", 0.7)])
    )

    hits = retriever.search("alpha", limit=5)

    assert "neighbor" not in {hit.record.id for hit in hits}


def test_wrong_scope_capsule_cannot_outrank_current_scope(tmp_path: Path) -> None:
    current = _record(
        "current",
        "alpha current",
        "alpha current record",
        scope_project="current",
        tags=["alpha"],
    )
    capsule = _record(
        "capsule",
        "alpha capsule",
        "alpha project capsule",
        kind="active_project_state",
        scope_project="other",
        tags=["alpha"],
    )
    store = _store(tmp_path, [current, capsule])

    hits = ContinuityRetriever(
        store, gate_config=RetrievalGateConfig(min_base_relevance=0.1)
    ).search("alpha", scope_project="current", limit=2)

    assert hits[0].record.id == "current"


def test_scope_predicate_filters_candidates(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        [
            _record("current", "alpha current", "alpha current", scope_project="current"),
            _record("other", "alpha other", "alpha other", scope_project="other"),
        ],
    )
    retriever = ContinuityRetriever(
        store,
        scope_predicate=lambda record: record.scope_project == "current",
        gate_config=RetrievalGateConfig(min_base_relevance=0.1),
    )

    hits = retriever.search("alpha", limit=5)

    assert [hit.record.id for hit in hits] == ["current"]


def test_project_scope_boost_is_configurable(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        [
            _record("current", "alpha current", "alpha current", scope_project="current"),
            _record("other", "alpha other", "alpha other", scope_project="other"),
        ],
    )

    hits = ContinuityRetriever(
        store,
        project_scope_boost=3.0,
        gate_config=RetrievalGateConfig(min_base_relevance=0.1),
    ).search("alpha", scope_project="current", limit=2)

    assert hits[0].record.id == "current"


def test_reranker_normalizes_raw_logits() -> None:
    class Model:
        def predict(self, pairs, show_progress_bar=False):
            return [0.0, 0.1, 0.9]

    backend = SentenceTransformersRerankerBackend()
    backend._load_model = lambda: Model()  # type: ignore[method-assign]
    records = [_record(str(index), "title", "summary") for index in range(3)]

    hits = backend.rerank("query", records)

    assert [hit.score for hit in hits] == pytest.approx(
        [1 / (1 + math.exp(-value)) for value in (0.0, 0.1, 0.9)]
    )


def test_reranker_failure_falls_back_to_lexical_hits(tmp_path: Path) -> None:
    class FailingReranker:
        def is_available(self) -> bool:
            return True

        def rerank(self, query, records):
            raise RuntimeError("reranker unavailable")

    store = _store(tmp_path, [_record("direct", "alpha exact", "alpha exact match")])
    retriever = ContinuityRetriever(store, reranker_backend=FailingReranker())

    hits = retriever.search("alpha", limit=1)

    assert [hit.record.id for hit in hits] == ["direct"]


def test_joined_and_split_identifier_forms_are_retrievable(tmp_path: Path) -> None:
    store = _store(
        tmp_path,
        [_record("acme_proxy", "acme-proxy", "acme-proxy current status")],
    )
    retriever = ContinuityRetriever(store)

    split_hits = retriever.search("acme proxy", limit=3)
    joined_hits = retriever.search("acmeproxy", limit=3)

    assert any(hit.record.id == "acme_proxy" for hit in split_hits)
    assert any(hit.record.id == "acme_proxy" for hit in joined_hits)
