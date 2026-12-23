from __future__ import annotations

from types import SimpleNamespace

from continuity.dynamic_expansion import propose_expansion_terms
from continuity.models import ContextRecord
from continuity.store import ContinuityStore
from continuity.vocabulary import CorpusTermStats


def test_generic_metadata_anchor_does_not_harvest_prose_terms(tmp_path) -> None:
    record = ContextRecord.new(
        id="browser-note",
        kind="lesson_learned",
        title="Browser note",
        summary="The phone appears only in prose; sync api and page wait for selector are entities.",
        tags=["use"],
        entities=["sync api", "page wait for selector"],
    )
    store = ContinuityStore(tmp_path / "continuity.db")
    store.migrate()
    candidate = SimpleNamespace(record=record, base_relevance=1.0, tag_score=1.0, entity_score=0.0)

    terms = propose_expansion_terms(
        {"phone", "use"},
        [candidate],
        store,
        CorpusTermStats.from_records([record]),
    )

    assert {term.term for term in terms}.isdisjoint({"sync api", "page wait for selector"})
