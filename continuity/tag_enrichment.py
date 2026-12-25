"""LLM-assisted retrieval-tag enrichment for continuity records.

The memory provider itself stays LLM-free: this module is an opt-in batch tool
that reads pending records, asks the configured chat model for up to three
likely future query tags per record, validates the response, and persists the
accepted tags with provenance under ``quality["tag_enrichment"]``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

from .models import ALLOWED_KINDS, ContextRecord, utc_now
from .record_quality import enrich_record_metadata
from .security import is_safe_memory_text
from .store import ContinuityStore
from .vocabulary import (
    ANCHOR_MAX_DOCUMENT_FRACTION,
    MIN_DOCUMENTS_FOR_FREQUENCY_GENERIC,
    STRUCTURAL_GENERIC_TERMS,
)

TAG_ENRICHMENT_SOURCE = "llm_tag_enrichment"
DEFAULT_MAX_TAGS = 3
DEFAULT_LIMIT = 25
DEFAULT_BATCH_SIZE = 25
MAX_TAG_LENGTH = 48

_TAG_PATTERN = re.compile(r"^[a-z0-9][a-z0-9 -]{0,47}$")
_RESERVED_TAGS = frozenset(
    {
        "memory",
        "note",
        "notes",
        "personal",
        "project",
        "record",
        "records",
        "user",
        "users",
    }
)


def _tag_key(value: str) -> str:
    return " ".join(value.strip().lower().replace("_", "-").split())


_BLOCKED_TAGS = frozenset(
    _tag_key(term) for term in (*STRUCTURAL_GENERIC_TERMS, *ALLOWED_KINDS, *_RESERVED_TAGS)
)


def normalize_suggested_tag(value: object) -> str | None:
    """Validate and normalize one LLM-suggested tag, or return None."""

    if not isinstance(value, str):
        return None
    text = _tag_key(value).strip(" #\"'`.,;:")
    if not text or len(text) > MAX_TAG_LENGTH:
        return None
    if not _TAG_PATTERN.fullmatch(text):
        return None
    if text in _BLOCKED_TAGS:
        return None
    if not is_safe_memory_text(text):
        return None
    return text


def validate_tag_suggestions(
    raw: object,
    batch: Iterable[ContextRecord],
    *,
    max_tags: int = DEFAULT_MAX_TAGS,
) -> dict[str, list[str]]:
    """Normalize a model response into a bounded record-id -> tags mapping."""

    if not isinstance(raw, dict):
        raise ValueError("tag suggestions must be a JSON object mapping record ids to tag arrays")
    records_by_id = {record.id: record for record in batch}
    cap = max(1, int(max_tags))
    validated: dict[str, list[str]] = {}
    for record_id, value in raw.items():
        if not isinstance(record_id, str) or record_id not in records_by_id:
            continue
        if isinstance(value, str):
            candidates: list[object] = [value]
        elif isinstance(value, list):
            candidates = value
        else:
            continue
        existing = {_tag_key(tag) for tag in records_by_id[record_id].tags}
        tags: list[str] = []
        for candidate in candidates:
            tag = normalize_suggested_tag(candidate)
            if tag is None or tag in existing or tag in tags:
                continue
            tags.append(tag)
            if len(tags) >= cap:
                break
        if tags:
            validated[record_id] = tags
    return validated


def _record_prompt_payload(record: ContextRecord) -> dict[str, object]:
    return {
        "id": record.id,
        "kind": record.kind,
        "title": record.title,
        "summary": record.summary[:600],
        "tags": list(record.tags),
        "entities": list(record.entities[:10]),
    }


def build_tag_messages(
    records: list[ContextRecord],
    *,
    max_tags: int = DEFAULT_MAX_TAGS,
) -> list[dict[str, str]]:
    """Build the constrained chat prompt for one batch of records."""

    system = (
        "You assign retrieval tags to personal memory records. A future search may use "
        "different words than the record's wording, so propose category names and common "
        "synonyms a user would likely query. Examples: 'Avery is a marathon runner.' -> "
        "['fitness', 'running', 'sport']; '2019 Alder Ridge Ranger' -> "
        "['vehicle', 'car', 'automotive']; 'Staff Engineer at Acme Corp' -> "
        "['career', 'employment', 'job']. "
        f"Rules: return at most {max(1, int(max_tags))} tags per record; use lowercase "
        "words or short phrases; do not repeat tags already present on the record; do not "
        "return generic words such as user, memory, record, or project; if no useful tags "
        "exist return []. Output ONLY a JSON object mapping each record id to its tag "
        'array, for example {"r_abc": ["fitness", "running"]}. No prose, no code fences.'
    )
    payload = [_record_prompt_payload(record) for record in records]
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)},
    ]


def parse_llm_json_response(text: str) -> object:
    """Parse a model response that should contain one JSON object."""

    if not isinstance(text, str):
        raise ValueError("model response must be text")
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end < start:
        raise ValueError("model response did not contain a JSON object")
    return json.loads(cleaned[start : end + 1])


def call_chat_completion(
    messages: list[dict[str, str]],
    *,
    endpoint: str,
    model: str,
    api_key: str = "",
    timeout: int = 120,
) -> str:
    """Call an OpenAI-compatible chat completions endpoint and return message text."""

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "stream": False,
        "max_tokens": 4096,
    }
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"chat completion failed: HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"chat completion failed: {exc.reason}") from exc
    choices = data.get("choices") if isinstance(data, dict) else None
    if not isinstance(choices, list) or not choices:
        raise ValueError("chat completion response contained no choices")
    first = choices[0] if isinstance(choices[0], dict) else {}
    message = first.get("message") if isinstance(first.get("message"), dict) else {}
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content
        )
    if not isinstance(content, str) or not content.strip():
        raise ValueError("chat completion response contained no message content")
    return content


def has_tag_enrichment(record: ContextRecord) -> bool:
    """Return true once a record has persisted LLM tag-enrichment provenance."""

    quality = record.quality or {}
    return isinstance(quality.get("tag_enrichment"), dict)


def select_pending_records(
    store: ContinuityStore,
    *,
    ids: Iterable[str] | None = None,
    limit: int = DEFAULT_LIMIT,
    include_enriched: bool = False,
    trust_levels: Iterable[str] | None = None,
    kinds: Iterable[str] | None = None,
) -> list[ContextRecord]:
    """Select active records for enrichment, newest first by default."""

    if ids:
        selected: list[ContextRecord] = []
        seen: set[str] = set()
        for record_id in ids:
            if record_id in seen:
                continue
            seen.add(record_id)
            record = store.get_record(record_id)
            if record is not None and record.status == "active":
                selected.append(record)
        return selected[: max(0, limit)] if limit and limit > 0 else selected
    trust_filter = set(trust_levels or [])
    kind_filter = set(kinds or [])
    records: list[ContextRecord] = []
    for record in store.list_active_records():
        if trust_filter and record.trust_level not in trust_filter:
            continue
        if kind_filter and record.kind not in kind_filter:
            continue
        if not include_enriched and has_tag_enrichment(record):
            continue
        records.append(record)
    records.sort(key=lambda record: (record.updated_at or "", record.id), reverse=True)
    if limit and limit > 0:
        records = records[:limit]
    return records


def filter_corpus_generic_suggestions(
    store: ContinuityStore,
    suggestions: dict[str, list[str]],
    *,
    max_document_fraction: float = ANCHOR_MAX_DOCUMENT_FRACTION,
    min_documents: int = MIN_DOCUMENTS_FOR_FREQUENCY_GENERIC,
) -> tuple[dict[str, list[str]], list[dict[str, object]]]:
    """Reject suggestions that would make a tag corpus-generic.

    Uses the same distinctiveness rule as retrieval scoring: a tag present in
    more than ``max_document_fraction`` of active records after this pass earns
    no anchor credit, so adding it would only bloat FTS.  The frequency check is
    skipped for tiny corpora where the fraction is not meaningful.
    """

    active_records = store.list_active_records()
    if not suggestions or len(active_records) < min_documents:
        return suggestions, []
    existing_counts: Counter[str] = Counter()
    active_ids: set[str] = set()
    for record in active_records:
        active_ids.add(record.id)
        for tag in {_tag_key(tag) for tag in record.tags}:
            existing_counts[tag] += 1
    proposed_counts: Counter[str] = Counter()
    for record_id, tags in suggestions.items():
        if record_id not in active_ids:
            continue
        for tag in set(tags):
            proposed_counts[tag] += 1
    rejected_tags: set[str] = set()
    rejected: list[dict[str, object]] = []
    total = len(active_records)
    for tag, suggested in proposed_counts.items():
        existing = existing_counts.get(tag, 0)
        projected = existing + suggested
        fraction = projected / total
        if fraction > max_document_fraction:
            rejected_tags.add(tag)
            rejected.append(
                {
                    "tag": tag,
                    "existing_records": existing,
                    "suggested_records": suggested,
                    "projected_records": projected,
                    "projected_fraction": round(fraction, 4),
                }
            )
    if not rejected_tags:
        return suggestions, []
    filtered: dict[str, list[str]] = {}
    for record_id, tags in suggestions.items():
        kept = [tag for tag in tags if tag not in rejected_tags]
        if kept:
            filtered[record_id] = kept
    rejected.sort(key=lambda item: (-int(item["projected_records"]), str(item["tag"])))
    return filtered, rejected


def apply_tag_suggestions(
    store: ContinuityStore,
    suggestions: dict[str, list[str]],
    *,
    model: str,
    run_at: str | None = None,
    dry_run: bool = False,
) -> list[dict[str, object]]:
    """Persist validated tags onto records with provenance metadata."""

    timestamp = run_at or utc_now()
    applied: list[dict[str, object]] = []
    for record_id, suggested_tags in suggestions.items():
        record = store.get_record(record_id)
        if record is None or record.status != "active":
            continue
        existing = {_tag_key(tag) for tag in record.tags}
        new_tags = [tag for tag in suggested_tags if tag not in existing]
        if not new_tags:
            continue
        updated = replace(
            record,
            tags=[*record.tags, *new_tags],
            updated_at=utc_now(),
        )
        updated = updated.with_embedding_text()
        updated, assessment = enrich_record_metadata(updated)
        quality = dict(updated.quality or {})
        quality["tag_enrichment"] = {
            "source": TAG_ENRICHMENT_SOURCE,
            "model": model,
            "run_at": timestamp,
            "tags_added": list(new_tags),
            "suggested": list(suggested_tags),
        }
        updated = replace(updated, quality=quality)
        if not dry_run:
            store.upsert_record(updated)
        applied.append(
            {
                "id": record_id,
                "title": record.title,
                "tags_added": list(new_tags),
                "tags_after": list(updated.tags),
                "facets": list(assessment.facets),
            }
        )
    return applied


def run_tag_enrichment(
    store: ContinuityStore,
    *,
    llm: Callable[[list[dict[str, str]]], object],
    model: str,
    ids: Iterable[str] | None = None,
    limit: int = DEFAULT_LIMIT,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_tags: int = DEFAULT_MAX_TAGS,
    include_enriched: bool = False,
    trust_levels: Iterable[str] | None = None,
    kinds: Iterable[str] | None = None,
    dry_run: bool = False,
    max_tag_document_fraction: float = ANCHOR_MAX_DOCUMENT_FRACTION,
) -> dict[str, object]:
    """Run one batched enrichment pass and return a compact JSON-ready summary."""

    run_at = utc_now()
    records = select_pending_records(
        store,
        ids=ids,
        limit=limit,
        include_enriched=include_enriched,
        trust_levels=trust_levels,
        kinds=kinds,
    )
    collected: dict[str, list[str]] = {}
    batch_record_ids: list[list[str]] = []
    step = max(1, int(batch_size))
    for start in range(0, len(records), step):
        batch = records[start : start + step]
        raw_response = llm(build_tag_messages(batch, max_tags=max_tags))
        parsed = (
            parse_llm_json_response(raw_response) if isinstance(raw_response, str) else raw_response
        )
        suggestions = validate_tag_suggestions(parsed, batch, max_tags=max_tags)
        collected.update(suggestions)
        batch_record_ids.append([record.id for record in batch])
    filtered_suggestions, frequency_filtered_tags = filter_corpus_generic_suggestions(
        store,
        collected,
        max_document_fraction=max_tag_document_fraction,
    )
    applied = apply_tag_suggestions(
        store,
        filtered_suggestions,
        model=model,
        run_at=run_at,
        dry_run=dry_run,
    )
    applied_ids = {str(row["id"]) for row in applied}
    batches = [
        {
            "record_ids": record_ids,
            "suggested_records": sum(1 for record_id in record_ids if record_id in collected),
            "applied_records": sum(1 for record_id in record_ids if record_id in applied_ids),
        }
        for record_ids in batch_record_ids
    ]
    if not dry_run and records:
        store.set_state("tag_enrichment:last_run_at", run_at)
        store.set_state("tag_enrichment:last_model", model)
        store.set_state(
            "tag_enrichment:last_summary",
            json.dumps(
                {
                    "selected_count": len(records),
                    "applied_count": len(applied),
                    "batch_count": len(batches),
                    "frequency_filtered_tag_count": len(frequency_filtered_tags),
                },
                sort_keys=True,
            ),
        )
    return {
        "success": True,
        "model": model,
        "dry_run": dry_run,
        "selected_count": len(records),
        "applied_count": len(applied),
        "batch_count": len(batches),
        "batches": batches,
        "frequency_filtered_tags": frequency_filtered_tags,
        "records": applied,
    }


def _strip_yaml_scalar(value: str) -> str:
    text = value.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        return text[1:-1]
    if " #" in text:
        text = text.split(" #", 1)[0].rstrip()
    return text


def _parse_simple_yaml_mapping(text: str) -> dict[str, Any]:
    """Parse the indentation-based mapping subset used by Hermes config.

    PyYAML is not a package dependency, so a clean ``uv sync --dev`` install
    needs this fallback for ``model.*`` and ``providers.<name>.*``.  Lists and
    flow collections are ignored; only the scalar mapping keys used for chat
    endpoint resolution are needed here.
    """

    root: dict[str, Any] = {}
    stack: list[tuple[int, dict[str, Any]]] = [(-1, root)]
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("- "):
            continue
        if ":" not in stripped:
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        key, _, raw_value = stripped.partition(":")
        key = key.strip().strip("'\"")
        if not key:
            continue
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        value = raw_value.strip()
        if value:
            parent[key] = _strip_yaml_scalar(value)
        else:
            child: dict[str, Any] = {}
            parent[key] = child
            stack.append((indent, child))
    return root


def _load_config_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        import yaml
    except ImportError:
        return _parse_simple_yaml_mapping(path.read_text(encoding="utf-8"))
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _read_env_value(name: str, hermes_home: Path) -> str:
    if not name:
        return ""
    value = os.environ.get(name)
    if value:
        return value
    env_path = hermes_home / ".env"
    if not env_path.is_file():
        return ""
    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, raw_value = stripped.split("=", 1)
        if key.strip() == name:
            return raw_value.strip().strip('"').strip("'")
    return ""


def resolve_chat_settings(
    *,
    hermes_home: Path,
    config_path: Path | None = None,
    endpoint: str | None = None,
    model: str | None = None,
    key_env: str | None = None,
) -> dict[str, str]:
    """Resolve endpoint/model/key from CLI overrides and Hermes config."""

    data = _load_config_file(config_path or (hermes_home / "config.yaml"))
    model_section = data.get("model") if isinstance(data.get("model"), dict) else {}
    provider_name = str(model_section.get("provider") or "")
    providers = data.get("providers") if isinstance(data.get("providers"), dict) else {}
    provider_config = (
        providers.get(provider_name) if isinstance(providers.get(provider_name), dict) else {}
    )
    resolved_model = str(
        model or model_section.get("default") or provider_config.get("model") or ""
    )
    base_url = str(
        endpoint or model_section.get("base_url") or provider_config.get("base_url") or ""
    ).strip()
    key_name = str(key_env or model_section.get("key_env") or provider_config.get("key_env") or "")
    api_key = _read_env_value(key_name, hermes_home)
    if not api_key:
        api_key = str(model_section.get("api_key") or provider_config.get("api_key") or "")
    if not resolved_model:
        raise ValueError("no chat model configured; pass --model or set model.default")
    if not base_url:
        raise ValueError("no chat endpoint configured; pass --endpoint or set model.base_url")
    chat_endpoint = (
        base_url
        if base_url.rstrip("/").endswith("/chat/completions")
        else f"{base_url.rstrip('/')}/chat/completions"
    )
    return {
        "endpoint": chat_endpoint,
        "model": resolved_model,
        "api_key": api_key,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Enrich continuity records with LLM-suggested retrieval tags."
    )
    parser.add_argument(
        "--hermes-home",
        default=os.environ.get("HERMES_HOME", str(Path.home() / ".hermes")),
    )
    parser.add_argument("--db", help="Path to continuity.db; defaults to HERMES_HOME/continuity.")
    parser.add_argument("--config", help="Path to Hermes config.yaml.")
    parser.add_argument("--ids", nargs="+", help="Explicit record ids to enrich.")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-tags", type=int, default=DEFAULT_MAX_TAGS)
    parser.add_argument("--include-enriched", action="store_true")
    parser.add_argument("--trust-level", action="append", dest="trust_levels")
    parser.add_argument("--kind", action="append", dest="kinds")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--max-tag-document-fraction",
        type=float,
        default=ANCHOR_MAX_DOCUMENT_FRACTION,
        help=(
            "Reject suggested tags whose projected share of active records would "
            "exceed this fraction (default 0.20)."
        ),
    )
    parser.add_argument(
        "--no-frequency-guard",
        action="store_true",
        help="Disable the corpus-generic tag frequency guard.",
    )
    parser.add_argument("--endpoint", help="OpenAI-compatible chat completions endpoint.")
    parser.add_argument("--model", help="Model id for tag suggestions.")
    parser.add_argument("--key-env", help="Environment variable holding the API key.")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args(argv)

    hermes_home = Path(args.hermes_home).expanduser()
    db_path = (
        Path(args.db).expanduser() if args.db else hermes_home / "continuity" / "continuity.db"
    )
    config_path = Path(args.config).expanduser() if args.config else hermes_home / "config.yaml"
    settings = resolve_chat_settings(
        hermes_home=hermes_home,
        config_path=config_path,
        endpoint=args.endpoint,
        model=args.model,
        key_env=args.key_env,
    )

    def llm(messages: list[dict[str, str]]) -> str:
        return call_chat_completion(
            messages,
            endpoint=settings["endpoint"],
            model=settings["model"],
            api_key=settings["api_key"],
            timeout=args.timeout,
        )

    store = ContinuityStore(db_path)
    store.migrate()
    summary = run_tag_enrichment(
        store,
        llm=llm,
        model=settings["model"],
        ids=args.ids,
        limit=args.limit,
        batch_size=args.batch_size,
        max_tags=args.max_tags,
        include_enriched=args.include_enriched,
        trust_levels=args.trust_levels,
        kinds=args.kinds,
        dry_run=args.dry_run,
        max_tag_document_fraction=(
            1.0 if args.no_frequency_guard else args.max_tag_document_fraction
        ),
    )
    summary["db"] = str(db_path)
    summary["endpoint"] = settings["endpoint"]
    print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
