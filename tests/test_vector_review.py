from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from continuity.embeddings import (
    SentenceTransformersVectorBackend,
    SQLiteHashVectorBackend,
    index_records,
)
from continuity.models import ContextRecord
from continuity.store import ContinuityStore


def _record(record_id: str, text: str) -> ContextRecord:
    return ContextRecord.new(
        id=record_id,
        kind="environment_fact",
        title=text,
        summary=text,
    )


class CountingBackend:
    def __init__(self) -> None:
        self.ids: list[str] = []

    def is_available(self) -> bool:
        return True

    def upsert(self, record_id: str, text: str) -> None:
        self.ids.append(record_id)

    def delete(self, record_id: str) -> None:
        return None

    def search(self, query: str, limit: int):
        return []


def test_index_records_skips_archived_records(tmp_path: Path) -> None:
    store = ContinuityStore(tmp_path / "continuity.db")
    store.migrate()
    active = _record("active", "active text")
    archived = replace(_record("archived", "archived text"), status="archived")
    store.upsert_record(active)
    store.upsert_record(archived)
    backend = CountingBackend()

    index_records(backend, [active, archived])

    assert backend.ids == ["active"]


def test_neural_indexing_uses_configured_batches(tmp_path: Path, monkeypatch) -> None:
    class Model:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def encode(self, texts, **kwargs):
            self.batch_sizes.append(len(texts))
            return [[1.0, 0.0] for _ in texts]

    store = ContinuityStore(tmp_path / "continuity.db")
    store.migrate()
    records = [_record(f"r{index}", f"text {index}") for index in range(5)]
    for record in records:
        store.upsert_record(record)
    backend = SentenceTransformersVectorBackend(store, model="fake")
    model = Model()
    backend._load_model = lambda: model  # type: ignore[method-assign]
    monkeypatch.setattr(backend, "is_available", lambda: True)

    index_records(backend, records, batch_size=2)

    assert model.batch_sizes == [2, 2, 1]


def test_model_load_failure_is_contained_and_reported(tmp_path: Path) -> None:
    store = ContinuityStore(tmp_path / "continuity.db")
    store.migrate()
    record = _record("r", "text")
    store.upsert_record(record)
    backend = SentenceTransformersVectorBackend(store, model="missing")

    def fail_load():
        raise RuntimeError("model missing")

    backend._load_model = fail_load  # type: ignore[method-assign]

    backend.upsert(record.id, record.embedding_text or "")
    assert backend.last_error is not None
    assert backend.is_available() is False
    assert backend.search("text", limit=1) == []


def test_normal_vector_search_excludes_archived_rows(tmp_path: Path) -> None:
    store = ContinuityStore(tmp_path / "continuity.db")
    store.migrate()
    active = _record("active", "shared vector text")
    archived = replace(_record("archived", "shared vector text"), status="archived")
    store.upsert_record(active)
    store.upsert_record(archived)
    backend = SQLiteHashVectorBackend(store)
    backend.upsert(active.id, active.embedding_text or "")
    backend.upsert(archived.id, archived.embedding_text or "")

    normal = backend.search("shared vector text", limit=5)
    stale = backend.search("shared vector text", limit=5, include_stale=True)

    assert {hit.record_id for hit in normal} == {"active"}
    assert {hit.record_id for hit in stale} == {"active", "archived"}
