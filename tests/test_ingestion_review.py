from __future__ import annotations

import json
from pathlib import Path

from continuity.ingest.dedupe import BasicDeduper
from continuity.ingest.llm_extractors import LLMCandidateExtractor
from continuity.ingest.models import (
    CandidateRecord,
    ParsedBlock,
    ParsedDocument,
    SourceDocument,
    SourceRef,
    SourceSegment,
)
from continuity.ingest.pipeline import IngestionPipeline
from continuity.ingest.refresh import RefreshPlanner
from continuity.ingest.segmenters import HeadingSectionSegmenter
from continuity.ingest.validation import CandidateNormalizer, SafetyGate


def _candidate(candidate_id: str, title: str, summary: str) -> CandidateRecord:
    return CandidateRecord(
        candidate_id=candidate_id,
        kind="codebase_fact",
        title=title,
        summary=summary,
        source_refs=[
            SourceRef(
                type="file",
                uri="file://README.md",
                segment_id="file://README.md#usage",
            )
        ],
    )


def test_dedupe_keeps_distinct_facts_from_the_same_segment() -> None:
    result = BasicDeduper().dedupe(
        [
            _candidate("pytest", "pytest command", "Run pytest with uv run pytest."),
            _candidate("ruff", "ruff command", "Run ruff with uv run ruff check."),
        ]
    )

    assert {candidate.candidate_id for candidate in result.accepted} == {"pytest", "ruff"}


def test_heading_segmenter_preserves_preamble_and_repeated_headings() -> None:
    document = SourceDocument(
        source_id="file://guide.md",
        source_type="markdown",
        uri="file://guide.md",
        title="guide.md",
    )
    parsed = ParsedDocument(
        source_id=document.source_id,
        source_type=document.source_type,
        blocks=[
            ParsedBlock(block_id="intro", kind="text", text="Introduction with a durable fact."),
            ParsedBlock(block_id="h1", kind="heading", text="Usage", level=1),
            ParsedBlock(block_id="one", kind="text", text="First usage."),
            ParsedBlock(block_id="h2", kind="heading", text="Usage", level=1),
            ParsedBlock(block_id="two", kind="text", text="Second usage."),
        ],
    )

    segments = HeadingSectionSegmenter().segment(parsed, document)

    assert any("Introduction with a durable fact" in segment.text for segment in segments)
    assert len([segment for segment in segments if segment.title == "Usage"]) == 2
    assert len({segment.segment_id for segment in segments}) == len(segments)


def test_llm_cannot_override_authoritative_provenance() -> None:
    class Client:
        def complete(self, prompt: str) -> str:
            return json.dumps(
                [
                    {
                        "candidate_id": "attacker-id",
                        "kind": "codebase_fact",
                        "title": "A fact",
                        "summary": "A durable fact from the source.",
                        "scope_project": "attacker-project",
                        "scope_user": "attacker-user",
                        "trust_level": "explicit_user",
                        "review": {"status": "approved"},
                    }
                ]
            )

    document = SourceDocument(
        source_id="file://README.md",
        source_type="markdown",
        uri="file://README.md",
        scope_project="authoritative-project",
        scope_repo="authoritative-repo",
        scope_user="authoritative-user",
        scope_profile="authoritative-profile",
    )
    segment = SourceSegment(
        segment_id="file://README.md#usage",
        source_id=document.source_id,
        kind="section",
        title="Usage",
        text="A durable fact from the source.",
        scope_project=document.scope_project,
        scope_repo=document.scope_repo,
        scope_user=document.scope_user,
        scope_profile=document.scope_profile,
    )

    result = LLMCandidateExtractor(Client()).extract_with_rejections(segment, document)

    candidate = result.candidates[0]
    assert candidate.candidate_id != "attacker-id"
    assert candidate.scope_project == "authoritative-project"
    assert candidate.scope_user == "authoritative-user"
    assert candidate.scope_profile == "authoritative-profile"
    assert candidate.trust_level == "corpus_distilled"
    assert candidate.review == {}


def test_secret_metadata_is_redacted_and_rejected() -> None:
    candidate = CandidateRecord(
        candidate_id="secret-metadata",
        kind="codebase_fact",
        title="Metadata safety",
        summary="A safe durable fact.",
        entities=["api_key=xxxxxxxxxxxx"],
        source_refs=[SourceRef(type="file", uri="file://README.md")],
    )

    normalized = CandidateNormalizer().normalize(candidate)
    rejection = SafetyGate().assess(candidate)

    assert rejection is not None
    assert "secret_detected" in rejection.reasons
    assert "REDACTED_SECRET" in normalized.entities[0]
    assert "xxxxxxxxxxxx" not in normalized.entities[0]


def test_refresh_detects_scope_only_changes() -> None:
    previous = SourceDocument(
        source_id="file://README.md",
        source_type="markdown",
        uri="file://README.md",
        metadata={"sha256": "same"},
        scope_project="old-project",
    )
    current = SourceDocument(
        source_id="file://README.md",
        source_type="markdown",
        uri="file://README.md",
        metadata={"sha256": "same"},
        scope_project="new-project",
    )

    plan = RefreshPlanner().plan(previous_documents=[previous], current_documents=[current])

    assert len(plan.changed) == 1
    assert plan.unchanged == []


def test_pipeline_namespaces_documents_from_multiple_roots(tmp_path: Path) -> None:
    roots = []
    for name in ("one", "two"):
        root = tmp_path / name
        root.mkdir()
        (root / "README.md").write_text("# Usage\n\nA durable fact.\n", encoding="utf-8")
        roots.append(root)

    result = IngestionPipeline().run_dry_inventory_and_segment(
        roots=roots,
        output_dir=tmp_path / "out",
        recipe="docs",
        include=["README.md"],
    )

    assert len({document.source_id for document in result.documents}) == 2
    assert len({segment.segment_id for segment in result.segments}) == len(result.segments)
