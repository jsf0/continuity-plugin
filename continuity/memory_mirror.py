"""Mirror Hermes built-in memory writes into continuity records."""

from __future__ import annotations

import hashlib
import re

from .metadata_extraction import extract_metadata
from .models import ContextRecord, SourceRef, utc_now
from .record_quality import enrich_record_metadata
from .security import is_safe_memory_text, redact_sensitive_text, truncate_text

MIRROR_MAX_CHARS = 1200

_LESSON_TERMS = frozenset({"lesson", "gotcha", "pitfall", "beware", "workaround", "quirk"})
_DECISION_TERMS = frozenset({"decided", "declined", "chose", "decision"})
_PROJECT_TERMS = frozenset(
    {"uses", "project", "repo", "convention", "test", "verify", "build", "verification"}
)
_USER_PREFERENCE_TERMS = frozenset(
    {
        "prefer",
        "likes",
        "liked",
        "dislikes",
        "favorite",
        "favourite",
        "wants",
        "wanted",
        "avoid",
        "prohibit",
        "require",
        "work style",
        "work_style",
        "call them",
        "timezone",
    }
)


def build_mirrored_memory_record(
    *,
    action: str,
    target: str,
    content: str,
    scope_project: str | None,
    scope_user: str | None = None,
    scope_repo: str | None = None,
    scope_profile: str | None = None,
) -> ContextRecord | None:
    """Build a continuity record from a Hermes built-in memory write.

    Returns ``None`` when the target/action/content should not be mirrored or
    when sanitized text still contains obvious prompt-injection content.
    """

    normalized_target = target.strip().lower()
    normalized_action = action.strip().lower()
    if normalized_target not in {"user", "memory"}:
        return None
    if normalized_action not in {"add", "replace"}:
        return None
    sanitized = sanitize_memory_write_content(content)
    if not sanitized:
        return None
    if not is_safe_memory_text(sanitized):
        return None
    kind = classify_memory_write(normalized_target, sanitized, scope_project=scope_project)
    record_scope = _record_scope(normalized_target, sanitized, kind, scope_project)
    source = SourceRef(
        type="built_in_memory",
        id=normalized_target,
        label=f"Hermes memory {normalized_action}",
        created_at=utc_now(),
    )
    extracted = extract_metadata(sanitized)
    record = ContextRecord.new(
        id=mirrored_memory_record_id(
            normalized_target,
            content,
            scope_project=record_scope,
            scope_user=scope_user,
            scope_repo=scope_repo,
            scope_profile=scope_profile,
        ),
        kind=kind,
        title=semantic_memory_title(sanitized),
        summary=sanitized,
        scope_user=scope_user,
        scope_project=record_scope,
        scope_repo=scope_repo,
        scope_profile=scope_profile,
        tags=_tags_for_record(normalized_target, kind, extracted.tags),
        entities=list(extracted.entities),
        sources=[source],
        confidence=0.9,
        importance=0.75,
        trust_level="built_in_memory_mirror",
    )
    record, _assessment = enrich_record_metadata(record)
    return record


def mirrored_memory_record_id(
    target: str,
    content: str,
    *,
    scope_project: str | None = None,
    scope_user: str | None = None,
    scope_repo: str | None = None,
    scope_profile: str | None = None,
) -> str:
    """Return stable mirror id for a target/content/scope tuple."""

    normalized_target = target.strip().lower()
    sanitized = sanitize_memory_write_content(content)
    normalized = normalize_memory_write_content(sanitized)
    scope = "\0".join(
        scope or "" for scope in (scope_user, scope_project, scope_repo, scope_profile)
    )
    if scope:
        digest = hashlib.sha256(f"{normalized_target}\0{scope}\0{normalized}".encode()).hexdigest()[
            :16
        ]
    else:
        # Preserve IDs used by pre-scope mirror records.
        digest = hashlib.sha256(f"{normalized_target}\0{normalized}".encode()).hexdigest()[:16]
    return f"mirror_{normalized_target}_{digest}"


def sanitize_memory_write_content(content: str) -> str:
    """Redact and truncate a built-in memory write before mirroring."""

    return truncate_text(redact_sensitive_text(content.strip()), max_chars=MIRROR_MAX_CHARS)


def normalize_memory_write_content(content: str) -> str:
    """Normalize memory content for stable hashing."""

    return re.sub(r"\s+", " ", content.strip().lower())


def classify_memory_write(target: str, content: str, *, scope_project: str | None) -> str:
    """Conservatively classify a built-in memory write into an allowed record kind."""

    normalized = content.lower()
    if target == "user":
        if _contains_any(normalized, _USER_PREFERENCE_TERMS):
            return "user_preference"
        return "user_fact"
    if _contains_any(normalized, _LESSON_TERMS):
        return "lesson_learned"
    if _contains_any(normalized, _DECISION_TERMS):
        return "decision"
    if scope_project and _contains_any(normalized, _PROJECT_TERMS):
        return "project_convention"
    return "environment_fact"


def _record_scope(target: str, content: str, kind: str, scope_project: str | None) -> str | None:
    if target != "memory" or not scope_project:
        return None
    normalized = content.lower()
    if scope_project.lower() in normalized or kind in {
        "lesson_learned",
        "decision",
        "project_convention",
    }:
        return scope_project
    return None


def semantic_memory_title(content: str, *, max_chars: int = 80) -> str:
    """Return a compact semantic title for mirrored memory content."""

    text = re.sub(r"\s+", " ", content.strip())
    text = re.sub(
        r"^(?:user(?:'s)?\s+)?(?:preference|memory|lesson learned|decision|gotcha)\s*[:\-]\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    first_clause = re.split(r"[.;\n]", text, maxsplit=1)[0].strip()
    title = first_clause or text
    title = re.sub(r"\s+", " ", title).strip(" -:;.,")
    if len(title) > max_chars:
        title = title[:max_chars].rsplit(" ", 1)[0].strip(" -:;.,") or title[:max_chars].strip()
    return title or "Continuity memory record"


def _tags_for_record(target: str, kind: str, extracted_tags: tuple[str, ...]) -> list[str]:
    tags = {"built_in_memory", f"memory_target:{target}", kind}
    tags.update(extracted_tags)
    return sorted(tags)


def _contains_any(text: str, terms: frozenset[str]) -> bool:
    return any(term in text for term in terms)
