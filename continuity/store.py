"""SQLite storage for continuity memory records."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path

from .association import association_strength
from .models import AssociationEdge, ContextRecord, SkillLink, SourceRef, utc_now
from .security import sanitize_observation_text
from .vocabulary import normalize_phrase, tokenize_text

SCHEMA_VERSION = 8


@dataclass(frozen=True)
class FtsHit:
    """A raw FTS search hit."""

    record: ContextRecord
    rank: float


class ContinuityStore:
    """SQLite-backed continuity memory store."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path).expanduser()

    def connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def migrate(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                  version INTEGER PRIMARY KEY,
                  applied_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS context_records (
                  id TEXT PRIMARY KEY,
                  kind TEXT NOT NULL,
                  scope_user TEXT,
                  scope_project TEXT,
                  scope_repo TEXT,
                  scope_profile TEXT,
                  title TEXT NOT NULL,
                  summary TEXT NOT NULL,
                  details TEXT,
                  tags_json TEXT NOT NULL DEFAULT '[]',
                  entities_json TEXT NOT NULL DEFAULT '[]',
                  sources_json TEXT NOT NULL DEFAULT '[]',
                  confidence REAL NOT NULL DEFAULT 0.5,
                  importance REAL NOT NULL DEFAULT 0.5,
                  trust_level TEXT NOT NULL DEFAULT 'session_extracted',
                  created_at TEXT NOT NULL,
                  updated_at TEXT NOT NULL,
                  last_accessed_at TEXT,
                  last_confirmed_at TEXT,
                  expires_at TEXT,
                  source_hash TEXT,
                  embedding_text TEXT,
                  quality_json TEXT NOT NULL DEFAULT '{}',
                  status TEXT NOT NULL DEFAULT 'active',
                  superseded_by TEXT,
                  stale_reason TEXT,
                  archived_at TEXT
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS context_records_fts USING fts5(
                  id UNINDEXED,
                  title,
                  summary,
                  details,
                  tags,
                  entities,
                  tokenize = "unicode61 tokenchars '_-:'"
                );

                CREATE TABLE IF NOT EXISTS session_observations (
                  id TEXT PRIMARY KEY,
                  session_id TEXT NOT NULL,
                  turn_index INTEGER,
                  user_content TEXT,
                  assistant_content TEXT,
                  created_at TEXT NOT NULL,
                  consolidated INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS retrieval_events (
                  id TEXT PRIMARY KEY,
                  query TEXT NOT NULL,
                  selected_ids_json TEXT NOT NULL,
                  skipped_ids_json TEXT NOT NULL DEFAULT '[]',
                  scores_json TEXT NOT NULL DEFAULT '{}',
                  max_chars INTEGER,
                  created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS context_record_vectors (
                  record_id TEXT NOT NULL,
                  model TEXT NOT NULL,
                  dimensions INTEGER NOT NULL,
                  vector_json TEXT NOT NULL,
                  updated_at TEXT NOT NULL,
                  PRIMARY KEY(record_id, model),
                  FOREIGN KEY(record_id) REFERENCES context_records(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS context_record_skill_links (
                  record_id TEXT NOT NULL,
                  skill_name TEXT NOT NULL,
                  reason TEXT,
                  confidence REAL NOT NULL DEFAULT 0.5,
                  source TEXT NOT NULL DEFAULT 'agent_observed',
                  created_at TEXT NOT NULL,
                  last_used_at TEXT,
                  PRIMARY KEY(record_id, skill_name),
                  FOREIGN KEY(record_id) REFERENCES context_records(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS context_record_association_edges (
                  memory_id_a TEXT NOT NULL,
                  memory_id_b TEXT NOT NULL,
                  strength REAL NOT NULL,
                  edge_type TEXT NOT NULL,
                  last_reinforced_at TEXT NOT NULL,
                  reinforcement_count INTEGER NOT NULL DEFAULT 0,
                  PRIMARY KEY(memory_id_a, memory_id_b),
                  FOREIGN KEY(memory_id_a) REFERENCES context_records(id) ON DELETE CASCADE,
                  FOREIGN KEY(memory_id_b) REFERENCES context_records(id) ON DELETE CASCADE,
                  CHECK(memory_id_a < memory_id_b),
                  CHECK(strength >= 0.0 AND strength <= 1.0)
                );

                CREATE TABLE IF NOT EXISTS context_record_association_terms (
                  record_id TEXT NOT NULL,
                  term TEXT NOT NULL,
                  term_kind TEXT NOT NULL,
                  weight REAL NOT NULL DEFAULT 1.0,
                  PRIMARY KEY(record_id, term, term_kind),
                  FOREIGN KEY(record_id) REFERENCES context_records(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_context_record_association_terms_lookup
                  ON context_record_association_terms(term, term_kind, weight DESC, record_id);

                CREATE INDEX IF NOT EXISTS idx_context_record_association_terms_record
                  ON context_record_association_terms(record_id);

                CREATE TABLE IF NOT EXISTS continuity_state (
                  key TEXT PRIMARY KEY,
                  value TEXT NOT NULL,
                  updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS corpus_documents (
                  id TEXT PRIMARY KEY,
                  uri TEXT NOT NULL,
                  source_type TEXT NOT NULL,
                  title TEXT,
                  collection TEXT,
                  scope_user TEXT,
                  scope_project TEXT,
                  scope_repo TEXT,
                  scope_profile TEXT,
                  content_hash TEXT NOT NULL,
                  raw_text TEXT,
                  rendered_text TEXT,
                  metadata_json TEXT NOT NULL DEFAULT '{}',
                  created_at TEXT NOT NULL,
                  updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS corpus_segments (
                  id TEXT PRIMARY KEY,
                  document_id TEXT NOT NULL,
                  kind TEXT NOT NULL,
                  title TEXT,
                  text TEXT NOT NULL,
                  rendered_text TEXT,
                  uri TEXT,
                  line_start INTEGER,
                  line_end INTEGER,
                  page_start INTEGER,
                  page_end INTEGER,
                  content_hash TEXT NOT NULL,
                  token_count INTEGER NOT NULL DEFAULT 0,
                  metadata_json TEXT NOT NULL DEFAULT '{}',
                  scope_user TEXT,
                  scope_project TEXT,
                  scope_repo TEXT,
                  scope_profile TEXT,
                  created_at TEXT NOT NULL,
                  updated_at TEXT NOT NULL,
                  FOREIGN KEY(document_id) REFERENCES corpus_documents(id) ON DELETE CASCADE
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS corpus_segments_fts USING fts5(
                  id UNINDEXED,
                  document_id UNINDEXED,
                  title,
                  text,
                  tokenize = "unicode61 tokenchars '_-:'"
                );
                """
            )
            _ensure_context_record_columns(
                conn,
                {
                    "status": "TEXT NOT NULL DEFAULT 'active'",
                    "superseded_by": "TEXT",
                    "stale_reason": "TEXT",
                    "archived_at": "TEXT",
                    "quality_json": "TEXT NOT NULL DEFAULT '{}'",
                },
            )
            _ensure_context_vector_columns(conn, {"text_hash": "TEXT"})
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                (1, utc_now()),
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                (2, utc_now()),
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                (3, utc_now()),
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                (4, utc_now()),
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                (6, utc_now()),
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                (7, utc_now()),
            )
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations(version, applied_at) VALUES (?, ?)",
                (SCHEMA_VERSION, utc_now()),
            )

    def schema_versions(self) -> list[int]:
        with self.connect() as conn:
            rows = conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
        return [int(row["version"]) for row in rows]

    def get_state(self, key: str) -> str | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT value FROM continuity_state WHERE key = ?", (key,)
            ).fetchone()
        return str(row["value"]) if row else None

    def set_state(self, key: str, value: str) -> None:
        now = utc_now()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO continuity_state(key, value, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
                """,
                (key, value, now),
            )

    def upsert_corpus_sources(self, documents: list[object], segments: list[object]) -> None:
        """Store durable snapshots of ingested corpus documents and segments."""

        now = utc_now()
        with self.connect() as conn:
            for document in documents:
                payload = _model_dict(document)
                document_id = str(payload.get("source_id") or payload.get("id") or "").strip()
                uri = str(payload.get("uri") or "").strip()
                source_type = str(payload.get("source_type") or "unknown")
                if not document_id or not uri:
                    continue
                metadata = _object_dict(payload.get("metadata"))
                raw_text = _optional_str(payload.get("raw_text") or payload.get("text"))
                rendered_text = _optional_str(payload.get("rendered_text"))
                content_hash = _sha256_text(
                    raw_text or rendered_text or json.dumps(payload, sort_keys=True)
                )
                conn.execute(
                    """
                    INSERT INTO corpus_documents(
                      id, uri, source_type, title, collection, scope_user, scope_project,
                      scope_repo, scope_profile, content_hash, raw_text, rendered_text,
                      metadata_json, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                      uri=excluded.uri,
                      source_type=excluded.source_type,
                      title=excluded.title,
                      collection=excluded.collection,
                      scope_user=excluded.scope_user,
                      scope_project=excluded.scope_project,
                      scope_repo=excluded.scope_repo,
                      scope_profile=excluded.scope_profile,
                      content_hash=excluded.content_hash,
                      raw_text=excluded.raw_text,
                      rendered_text=excluded.rendered_text,
                      metadata_json=excluded.metadata_json,
                      updated_at=excluded.updated_at
                    """,
                    (
                        document_id,
                        uri,
                        source_type,
                        _optional_str(payload.get("title")),
                        _optional_str(payload.get("collection")),
                        _optional_str(payload.get("scope_user")),
                        _optional_str(payload.get("scope_project")),
                        _optional_str(payload.get("scope_repo")),
                        _optional_str(payload.get("scope_profile")),
                        content_hash,
                        raw_text,
                        rendered_text,
                        json.dumps(metadata, sort_keys=True),
                        now,
                        now,
                    ),
                )
            for segment in segments:
                payload = _model_dict(segment)
                segment_id = str(payload.get("segment_id") or payload.get("id") or "").strip()
                document_id = str(
                    payload.get("source_id") or payload.get("document_id") or ""
                ).strip()
                text = str(payload.get("text") or "")
                kind = str(payload.get("kind") or "unknown")
                if not segment_id or not document_id:
                    continue
                location = _object_dict(payload.get("location"))
                metadata = _object_dict(payload.get("metadata"))
                rendered_text = _optional_str(payload.get("rendered_text"))
                content_hash = _sha256_text(text)
                conn.execute(
                    """
                    INSERT INTO corpus_segments(
                      id, document_id, kind, title, text, rendered_text, uri, line_start,
                      line_end, page_start, page_end, content_hash, token_count,
                      metadata_json, scope_user, scope_project, scope_repo, scope_profile,
                      created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                      document_id=excluded.document_id,
                      kind=excluded.kind,
                      title=excluded.title,
                      text=excluded.text,
                      rendered_text=excluded.rendered_text,
                      uri=excluded.uri,
                      line_start=excluded.line_start,
                      line_end=excluded.line_end,
                      page_start=excluded.page_start,
                      page_end=excluded.page_end,
                      content_hash=excluded.content_hash,
                      token_count=excluded.token_count,
                      metadata_json=excluded.metadata_json,
                      scope_user=excluded.scope_user,
                      scope_project=excluded.scope_project,
                      scope_repo=excluded.scope_repo,
                      scope_profile=excluded.scope_profile,
                      updated_at=excluded.updated_at
                    """,
                    (
                        segment_id,
                        document_id,
                        kind,
                        _optional_str(payload.get("title")),
                        text,
                        rendered_text,
                        _optional_str(location.get("uri")),
                        _optional_int(location.get("line_start")),
                        _optional_int(location.get("line_end")),
                        _optional_int(location.get("page_start")),
                        _optional_int(location.get("page_end")),
                        content_hash,
                        len(text.split()),
                        json.dumps(metadata, sort_keys=True),
                        _optional_str(payload.get("scope_user")),
                        _optional_str(payload.get("scope_project")),
                        _optional_str(payload.get("scope_repo")),
                        _optional_str(payload.get("scope_profile")),
                        now,
                        now,
                    ),
                )
                conn.execute("DELETE FROM corpus_segments_fts WHERE id = ?", (segment_id,))
                conn.execute(
                    "INSERT INTO corpus_segments_fts(id, document_id, title, text) VALUES (?, ?, ?, ?)",
                    (segment_id, document_id, _optional_str(payload.get("title")) or "", text),
                )

    def get_corpus_segment(self, segment_id: str) -> dict[str, object] | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT s.*, d.uri AS document_uri, d.title AS document_title,
                       d.source_type AS document_source_type, d.collection AS document_collection
                FROM corpus_segments s
                JOIN corpus_documents d ON d.id = s.document_id
                WHERE s.id = ?
                """,
                (segment_id,),
            ).fetchone()
        return _corpus_segment_row_to_dict(row) if row else None

    def hydrate_record_sources(
        self, record_id: str, *, max_chars: int = 8000
    ) -> list[dict[str, object]]:
        record = self.get_record(record_id)
        if record is None:
            return []
        hydrated: list[dict[str, object]] = []
        remaining = max(0, max_chars)
        for index, source in enumerate(record.sources):
            segment_id = source.segment_id or source.id
            if not segment_id:
                continue
            segment = self.get_corpus_segment(segment_id)
            if segment is None:
                continue
            text = str(segment.get("text") or "")
            truncated = len(text) > remaining if remaining >= 0 else False
            segment["text"] = text[:remaining]
            segment["truncated"] = truncated
            segment["source_index"] = index
            segment["record_source"] = source.to_dict()
            hydrated.append(segment)
            remaining -= len(str(segment["text"]))
            if remaining <= 0:
                break
        return hydrated

    def upsert_record(
        self,
        record: ContextRecord,
        *,
        create_associations: bool = True,
        edge_creation_threshold: float = 0.25,
        out_degree_cap: int = 20,
        candidate_limit: int = 250,
    ) -> None:
        existing_records = (
            self.find_association_candidates(record, limit=candidate_limit)
            if create_associations
            else []
        )
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO context_records (
                  id, kind, scope_user, scope_project, scope_repo, scope_profile,
                  title, summary, details, tags_json, entities_json, sources_json,
                  confidence, importance, trust_level, created_at, updated_at,
                  last_accessed_at, last_confirmed_at, expires_at, source_hash,
                  embedding_text, quality_json, status, superseded_by, stale_reason, archived_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                  kind=excluded.kind,
                  scope_user=excluded.scope_user,
                  scope_project=excluded.scope_project,
                  scope_repo=excluded.scope_repo,
                  scope_profile=excluded.scope_profile,
                  title=excluded.title,
                  summary=excluded.summary,
                  details=excluded.details,
                  tags_json=excluded.tags_json,
                  entities_json=excluded.entities_json,
                  sources_json=excluded.sources_json,
                  confidence=excluded.confidence,
                  importance=excluded.importance,
                  trust_level=excluded.trust_level,
                  created_at=excluded.created_at,
                  updated_at=excluded.updated_at,
                  last_accessed_at=excluded.last_accessed_at,
                  last_confirmed_at=excluded.last_confirmed_at,
                  expires_at=excluded.expires_at,
                  source_hash=excluded.source_hash,
                  embedding_text=excluded.embedding_text,
                  quality_json=excluded.quality_json,
                  status=excluded.status,
                  superseded_by=excluded.superseded_by,
                  stale_reason=excluded.stale_reason,
                  archived_at=excluded.archived_at
                """,
                _record_row(record),
            )
            self._replace_fts_row(conn, record)
            self._replace_association_terms(conn, record)
        if create_associations:
            self._create_candidate_association_edges(
                record,
                existing_records,
                threshold=edge_creation_threshold,
                out_degree_cap=out_degree_cap,
            )
            self._reconcile_association_edges(
                record,
                threshold=edge_creation_threshold,
                out_degree_cap=out_degree_cap,
            )

    def get_record(self, record_id: str) -> ContextRecord | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM context_records WHERE id = ?", (record_id,)
            ).fetchone()
        return _record_from_row(row) if row else None

    def list_records(self) -> list[ContextRecord]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM context_records ORDER BY id").fetchall()
        return [_record_from_row(row) for row in rows]

    def list_active_records(self) -> list[ContextRecord]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM context_records WHERE status = 'active' ORDER BY id"
            ).fetchall()
        return [_record_from_row(row) for row in rows]

    def touch_record_access(self, record_ids: list[str], *, confirmed: bool = False) -> None:
        """Record real use without changing the content-update timestamp."""

        unique_ids = sorted({record_id for record_id in record_ids if record_id})
        if not unique_ids:
            return
        now = utc_now()
        with self.connect() as conn:
            for record_id in unique_ids:
                if confirmed:
                    conn.execute(
                        """
                        UPDATE context_records
                        SET last_accessed_at = ?, last_confirmed_at = ?
                        WHERE id = ?
                        """,
                        (now, now, record_id),
                    )
                else:
                    conn.execute(
                        "UPDATE context_records SET last_accessed_at = ? WHERE id = ?",
                        (now, record_id),
                    )

    def find_association_candidates(
        self, record: ContextRecord, *, limit: int = 250
    ) -> list[ContextRecord]:
        terms = _association_index_terms(record)
        if not terms:
            return []
        bounded_limit = max(1, int(limit))
        values_sql = ", ".join(["(?, ?, ?)"] * len(terms))
        params: list[object] = []
        for term, term_kind, weight in terms:
            params.extend([term, term_kind, weight])
        params.extend([record.id, bounded_limit])
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                WITH input_terms(term, term_kind, input_weight) AS (
                  VALUES {values_sql}
                ), candidate_scores AS (
                  SELECT t.record_id,
                         SUM(t.weight * input_terms.input_weight) AS candidate_score,
                         COUNT(*) AS overlap_count
                  FROM context_record_association_terms t
                  JOIN input_terms ON input_terms.term = t.term
                  GROUP BY t.record_id
                )
                SELECT r.*
                FROM candidate_scores c
                JOIN context_records r ON r.id = c.record_id
                WHERE r.status = 'active' AND r.id != ?
                ORDER BY c.candidate_score DESC, c.overlap_count DESC,
                         r.importance DESC, r.updated_at DESC, r.id
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [_record_from_row(row) for row in rows]

    def count_records(self) -> int:
        with self.connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS count FROM context_records").fetchone()
        return int(row["count"])

    def delete_record(self, record_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM context_records WHERE id = ?", (record_id,))
            conn.execute("DELETE FROM context_records_fts WHERE id = ?", (record_id,))
            conn.execute("DELETE FROM context_record_vectors WHERE record_id = ?", (record_id,))
            conn.execute(
                "DELETE FROM context_record_association_terms WHERE record_id = ?",
                (record_id,),
            )
            conn.execute(
                "DELETE FROM context_record_skill_links WHERE record_id = ?",
                (record_id,),
            )
            conn.execute(
                "DELETE FROM context_record_association_edges WHERE memory_id_a = ? OR memory_id_b = ?",
                (record_id, record_id),
            )

    def archive_record(
        self,
        record_id: str,
        *,
        reason: str | None = None,
        superseded_by: str | None = None,
    ) -> bool:
        now = utc_now()
        with self.connect() as conn:
            cursor = conn.execute(
                """
                UPDATE context_records
                SET status = 'archived', stale_reason = ?, superseded_by = ?, archived_at = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (reason, superseded_by, now, now, record_id),
            )
        return cursor.rowcount > 0

    def restore_record(self, record_id: str) -> bool:
        now = utc_now()
        with self.connect() as conn:
            cursor = conn.execute(
                """
                UPDATE context_records
                SET status = 'active', stale_reason = NULL, superseded_by = NULL,
                    archived_at = NULL, updated_at = ?
                WHERE id = ?
                """,
                (now, record_id),
            )
        return cursor.rowcount > 0

    def retract_record(self, record_id: str, *, reason: str | None = None) -> bool:
        now = utc_now()
        with self.connect() as conn:
            cursor = conn.execute(
                """
                UPDATE context_records
                SET status = 'retracted', stale_reason = ?, archived_at = ?, updated_at = ?
                WHERE id = ?
                """,
                (reason, now, now, record_id),
            )
        return cursor.rowcount > 0

    def upsert_skill_link(self, link: SkillLink) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO context_record_skill_links(
                  record_id, skill_name, reason, confidence, source, created_at, last_used_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(record_id, skill_name) DO UPDATE SET
                  reason=excluded.reason,
                  confidence=excluded.confidence,
                  source=excluded.source,
                  created_at=excluded.created_at,
                  last_used_at=excluded.last_used_at
                """,
                _skill_link_row(link),
            )

    def list_skill_links(self, record_id: str) -> list[SkillLink]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM context_record_skill_links
                WHERE record_id = ?
                ORDER BY confidence DESC, skill_name
                """,
                (record_id,),
            ).fetchall()
        return [_skill_link_from_row(row) for row in rows]

    def replace_skill_links(self, record_id: str, links: list[SkillLink]) -> None:
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM context_record_skill_links WHERE record_id = ?",
                (record_id,),
            )
            for link in links:
                conn.execute(
                    """
                    INSERT INTO context_record_skill_links(
                      record_id, skill_name, reason, confidence, source, created_at, last_used_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(record_id, skill_name) DO UPDATE SET
                      reason=excluded.reason,
                      confidence=excluded.confidence,
                      source=excluded.source,
                      created_at=excluded.created_at,
                      last_used_at=excluded.last_used_at
                    """,
                    _skill_link_row(link),
                )

    def delete_skill_link(self, record_id: str, skill_name: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM context_record_skill_links WHERE record_id = ? AND skill_name = ?",
                (record_id, skill_name),
            )

    def upsert_association_edge(
        self,
        memory_id_a: str,
        memory_id_b: str,
        *,
        strength: float,
        edge_type: str,
        out_degree_cap: int = 20,
    ) -> None:
        """Create or reinforce an undirected association edge between records."""
        if memory_id_a == memory_id_b:
            return
        left, right = sorted((memory_id_a, memory_id_b))
        bounded_strength = min(1.0, max(0.0, float(strength)))
        now = utc_now()
        with self.connect() as conn:
            existing = conn.execute(
                """
                SELECT strength, reinforcement_count FROM context_record_association_edges
                WHERE memory_id_a = ? AND memory_id_b = ?
                """,
                (left, right),
            ).fetchone()
            if existing:
                bounded_strength = max(bounded_strength, float(existing["strength"]))
                reinforcement_count = int(existing["reinforcement_count"]) + 1
            else:
                reinforcement_count = 1
            conn.execute(
                """
                INSERT INTO context_record_association_edges(
                  memory_id_a, memory_id_b, strength, edge_type,
                  last_reinforced_at, reinforcement_count
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(memory_id_a, memory_id_b) DO UPDATE SET
                  strength=excluded.strength,
                  edge_type=excluded.edge_type,
                  last_reinforced_at=excluded.last_reinforced_at,
                  reinforcement_count=excluded.reinforcement_count
                """,
                (left, right, bounded_strength, edge_type, now, reinforcement_count),
            )
        self._enforce_association_out_degree(left, out_degree_cap)
        self._enforce_association_out_degree(right, out_degree_cap)

    def list_association_edges(self, record_id: str) -> list[AssociationEdge]:
        """Return edges adjacent to record_id ordered strongest first.

        The returned edge is oriented from record_id to its neighbor to simplify
        graph traversal and debug output.
        """
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT e.* FROM context_record_association_edges e
                JOIN context_records a ON a.id = e.memory_id_a
                JOIN context_records b ON b.id = e.memory_id_b
                WHERE (e.memory_id_a = ? OR e.memory_id_b = ?)
                  AND a.status = 'active'
                  AND b.status = 'active'
                ORDER BY e.strength DESC, e.memory_id_a, e.memory_id_b
                """,
                (record_id, record_id),
            ).fetchall()
        edges: list[AssociationEdge] = []
        for row in rows:
            left = str(row["memory_id_a"])
            right = str(row["memory_id_b"])
            neighbor = right if left == record_id else left
            edges.append(
                AssociationEdge(
                    memory_id_a=record_id,
                    memory_id_b=neighbor,
                    strength=float(row["strength"]),
                    edge_type=str(row["edge_type"]),
                    last_reinforced_at=str(row["last_reinforced_at"]),
                    reinforcement_count=int(row["reinforcement_count"]),
                )
            )
        return edges

    def list_association_edge_inventory(
        self, *, record_id: str | None = None, limit: int = 50
    ) -> list[dict[str, object]]:
        """List association edges with endpoint titles for debugging/pruning."""
        bounded_limit = max(1, min(500, int(limit)))
        if record_id:
            where = "WHERE (e.memory_id_a = ? OR e.memory_id_b = ?) AND a.status = 'active' AND b.status = 'active'"
            params: tuple[object, ...] = (record_id, record_id, bounded_limit)
        else:
            where = "WHERE a.status = 'active' AND b.status = 'active'"
            params = (bounded_limit,)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT e.*, a.title AS title_a, a.kind AS kind_a,
                       b.title AS title_b, b.kind AS kind_b
                FROM context_record_association_edges e
                JOIN context_records a ON a.id = e.memory_id_a
                JOIN context_records b ON b.id = e.memory_id_b
                {where}
                ORDER BY e.strength DESC, e.memory_id_a, e.memory_id_b
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [
            {
                "memory_id_a": str(row["memory_id_a"]),
                "memory_id_b": str(row["memory_id_b"]),
                "title_a": str(row["title_a"]),
                "title_b": str(row["title_b"]),
                "kind_a": str(row["kind_a"]),
                "kind_b": str(row["kind_b"]),
                "strength": float(row["strength"]),
                "edge_type": str(row["edge_type"]),
                "last_reinforced_at": str(row["last_reinforced_at"]),
                "reinforcement_count": int(row["reinforcement_count"]),
            }
            for row in rows
        ]

    def reinforce_associations(self, record_ids: list[str]) -> None:
        """Reinforce existing edges between records co-retrieved into context."""
        unique_ids = sorted(set(record_ids))
        for index, left in enumerate(unique_ids):
            for right in unique_ids[index + 1 :]:
                with self.connect() as conn:
                    row = conn.execute(
                        """
                        SELECT strength, edge_type FROM context_record_association_edges
                        WHERE memory_id_a = ? AND memory_id_b = ?
                        """,
                        tuple(sorted((left, right))),
                    ).fetchone()
                if row is not None:
                    self.upsert_association_edge(
                        left,
                        right,
                        strength=min(1.0, float(row["strength"]) + 0.02),
                        edge_type=str(row["edge_type"]),
                    )

    def rebuild_association_edges(
        self,
        *,
        edge_creation_threshold: float = 0.25,
        out_degree_cap: int = 20,
        candidate_limit: int = 250,
    ) -> dict[str, int]:
        """Drop and recreate all association edges with the current formula.

        Needed after changing edge-scoring rules: existing edges in the
        database were created by the previous formula (and may have been
        inflated by co-retrieval reinforcement), so a rules change is not
        effective until edges are rebuilt.  Idempotent: records are simply
        re-upserted, which recreates their edges under current rules.
        """
        with self.connect() as conn:
            conn.execute("DELETE FROM context_record_association_edges")
        records = [
            record
            for record in self.list_records()
            if record.status == "active" and _record_allows_association_edges(record)
        ]
        for record in records:
            self.upsert_record(
                record,
                create_associations=True,
                edge_creation_threshold=edge_creation_threshold,
                out_degree_cap=out_degree_cap,
                candidate_limit=candidate_limit,
            )
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS count FROM context_record_association_edges"
            ).fetchone()
        return {"records": len(records), "edges": int(row["count"])}

    def _create_candidate_association_edges(
        self,
        record: ContextRecord,
        existing_records: list[ContextRecord],
        *,
        threshold: float,
        out_degree_cap: int,
    ) -> None:
        from .vocabulary import CorpusTermStats

        # Corpus-global statistics, not candidate-local: IDF must reflect how
        # rare a term is across the whole store, otherwise candidate-pool
        # bias distorts which overlaps count as association evidence.
        stats = CorpusTermStats.from_records(self.list_records())
        for other in existing_records:
            if other.id == record.id:
                continue
            strength, edge_type = association_strength(record, other, stats=stats)
            if edge_type != "source_reference" and not (
                _record_allows_association_edges(record) and _record_allows_association_edges(other)
            ):
                continue
            if strength >= threshold:
                self.upsert_association_edge(
                    record.id,
                    other.id,
                    strength=strength,
                    edge_type=edge_type,
                    out_degree_cap=out_degree_cap,
                )

    def _reconcile_association_edges(
        self,
        record: ContextRecord,
        *,
        threshold: float,
        out_degree_cap: int,
    ) -> None:
        """Remove or weaken incident edges that no longer have evidence."""

        from .vocabulary import CorpusTermStats

        stats = CorpusTermStats.from_records(self.list_records())
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT memory_id_a, memory_id_b, strength
                FROM context_record_association_edges
                WHERE memory_id_a = ? OR memory_id_b = ?
                """,
                (record.id, record.id),
            ).fetchall()
            for row in rows:
                left = str(row["memory_id_a"])
                right = str(row["memory_id_b"])
                other_id = right if left == record.id else left
                other = self.get_record(other_id)
                delete = other is None or record.status != "active" or other.status != "active"
                if not delete and other is not None:
                    strength, edge_type = association_strength(record, other, stats=stats)
                    allowed = edge_type == "source_reference" or (
                        _record_allows_association_edges(record)
                        and _record_allows_association_edges(other)
                    )
                    delete = not allowed or strength < threshold
                    if not delete and strength < float(row["strength"]):
                        conn.execute(
                            """
                            UPDATE context_record_association_edges
                            SET strength = ?, edge_type = ?
                            WHERE memory_id_a = ? AND memory_id_b = ?
                            """,
                            (strength, edge_type, left, right),
                        )
                if delete:
                    conn.execute(
                        """
                        DELETE FROM context_record_association_edges
                        WHERE memory_id_a = ? AND memory_id_b = ?
                        """,
                        (left, right),
                    )
        self._enforce_association_out_degree(record.id, out_degree_cap)

    def _enforce_association_out_degree(self, record_id: str, out_degree_cap: int) -> None:
        cap = max(1, int(out_degree_cap))
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT memory_id_a, memory_id_b, strength FROM context_record_association_edges
                WHERE memory_id_a = ? OR memory_id_b = ?
                ORDER BY strength DESC, memory_id_a, memory_id_b
                """,
                (record_id, record_id),
            ).fetchall()
            for row in rows[cap:]:
                conn.execute(
                    """
                    DELETE FROM context_record_association_edges
                    WHERE memory_id_a = ? AND memory_id_b = ?
                    """,
                    (row["memory_id_a"], row["memory_id_b"]),
                )

    def list_quality_inventory(self, *, limit: int = 100) -> list[dict[str, object]]:
        """Return records with write-time quality warnings or review requirements."""
        rows: list[dict[str, object]] = []
        for record in self.list_records():
            quality = record.quality or {}
            warnings = quality.get("warnings", [])
            review_required = bool(quality.get("review_required"))
            if not warnings and not review_required:
                continue
            rows.append(
                {
                    "id": record.id,
                    "kind": record.kind,
                    "title": record.title,
                    "status": record.status,
                    "trust_level": record.trust_level,
                    "scope_project": record.scope_project,
                    "warnings": list(warnings) if isinstance(warnings, list) else [],
                    "review_required": review_required,
                    "score": float(quality.get("score", 1.0) or 0.0),
                    "updated_at": record.updated_at,
                }
            )
        rows.sort(key=lambda item: (float(item["score"]), str(item["updated_at"])), reverse=False)
        return rows[: max(1, int(limit))]

    def upsert_vector(
        self,
        *,
        record_id: str,
        model: str,
        dimensions: int,
        vector: list[float],
        text_hash: str | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO context_record_vectors(record_id, model, dimensions, vector_json, updated_at, text_hash)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(record_id, model) DO UPDATE SET
                  dimensions=excluded.dimensions,
                  vector_json=excluded.vector_json,
                  updated_at=excluded.updated_at,
                  text_hash=excluded.text_hash
                """,
                (
                    record_id,
                    model,
                    dimensions,
                    json.dumps(vector, separators=(",", ":")),
                    utc_now(),
                    text_hash,
                ),
            )

    def vector_text_hash(self, record_id: str, *, model: str) -> str | None:
        """Return the stored embedding-text hash for one vector, if any."""
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT text_hash FROM context_record_vectors
                WHERE record_id = ? AND model = ?
                """,
                (record_id, model),
            ).fetchone()
        return str(row["text_hash"]) if row and row["text_hash"] else None

    def delete_vector(self, record_id: str, *, model: str | None = None) -> None:
        with self.connect() as conn:
            if model is None:
                conn.execute(
                    "DELETE FROM context_record_vectors WHERE record_id = ?",
                    (record_id,),
                )
            else:
                conn.execute(
                    "DELETE FROM context_record_vectors WHERE record_id = ? AND model = ?",
                    (record_id, model),
                )

    def list_vectors(self, *, model: str, active_only: bool = False) -> list[dict[str, object]]:
        with self.connect() as conn:
            if active_only:
                rows = conn.execute(
                    """
                    SELECT v.record_id, v.model, v.dimensions, v.vector_json, v.updated_at
                    FROM context_record_vectors v
                    JOIN context_records r ON r.id = v.record_id
                    WHERE v.model = ? AND r.status = 'active'
                    ORDER BY v.record_id
                    """,
                    (model,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT record_id, model, dimensions, vector_json, updated_at
                    FROM context_record_vectors
                    WHERE model = ?
                    ORDER BY record_id
                    """,
                    (model,),
                ).fetchall()
        return [dict(row) for row in rows]

    def count_vectors(self, *, model: str | None = None, active_only: bool = False) -> int:
        with self.connect() as conn:
            if active_only:
                if model is None:
                    row = conn.execute(
                        """
                        SELECT COUNT(*) AS count FROM context_record_vectors v
                        JOIN context_records r ON r.id = v.record_id
                        WHERE r.status = 'active'
                        """
                    ).fetchone()
                else:
                    row = conn.execute(
                        """
                        SELECT COUNT(*) AS count FROM context_record_vectors v
                        JOIN context_records r ON r.id = v.record_id
                        WHERE r.status = 'active' AND v.model = ?
                        """,
                        (model,),
                    ).fetchone()
            elif model is None:
                row = conn.execute(
                    "SELECT COUNT(*) AS count FROM context_record_vectors"
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT COUNT(*) AS count FROM context_record_vectors WHERE model = ?",
                    (model,),
                ).fetchone()
        return int(row["count"])

    def fts_search(self, query: str, *, limit: int) -> list[FtsHit]:
        fts_query = _fts_query(query)
        if not fts_query:
            return []
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT r.*, bm25(context_records_fts) AS rank
                FROM context_records_fts
                JOIN context_records r ON r.id = context_records_fts.id
                WHERE context_records_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()
        return [FtsHit(record=_record_from_row(row), rank=float(row["rank"])) for row in rows]

    def log_retrieval_event(
        self,
        *,
        query: str,
        selected_ids: list[str],
        skipped_ids: list[str] | None = None,
        scores: dict[str, float] | None = None,
        max_chars: int | None = None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO retrieval_events(
                  id, query, selected_ids_json, skipped_ids_json, scores_json, max_chars, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uuid.uuid4().hex,
                    query,
                    json.dumps(selected_ids, ensure_ascii=False),
                    json.dumps(skipped_ids or [], ensure_ascii=False),
                    json.dumps(scores or {}, ensure_ascii=False),
                    max_chars,
                    utc_now(),
                ),
            )

    def last_retrieval_event(self) -> dict[str, object] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM retrieval_events ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
        return dict(row) if row else None

    def list_retrieval_events(self, *, limit: int = 10) -> list[dict[str, object]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM retrieval_events
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (max(1, min(100, int(limit))),),
            ).fetchall()
        return [dict(row) for row in rows]

    def add_session_observation(
        self,
        *,
        session_id: str,
        turn_index: int,
        user_content: str,
        assistant_content: str,
        max_chars: int,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO session_observations(
                  id, session_id, turn_index, user_content, assistant_content, created_at, consolidated
                ) VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    uuid.uuid4().hex,
                    session_id,
                    turn_index,
                    sanitize_observation_text(user_content, max_chars=max_chars),
                    sanitize_observation_text(assistant_content, max_chars=max_chars),
                    utc_now(),
                ),
            )

    def list_unconsolidated_observations(self, session_id: str) -> list[dict[str, object]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM session_observations
                WHERE session_id = ? AND consolidated = 0
                ORDER BY turn_index, created_at
                """,
                (session_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def mark_session_observations_consolidated(self, session_id: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "UPDATE session_observations SET consolidated = 1 WHERE session_id = ?",
                (session_id,),
            )

    def _replace_fts_row(self, conn: sqlite3.Connection, record: ContextRecord) -> None:
        conn.execute("DELETE FROM context_records_fts WHERE id = ?", (record.id,))
        conn.execute(
            """
            INSERT INTO context_records_fts(id, title, summary, details, tags, entities)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                record.id,
                record.title,
                record.summary,
                record.details or "",
                _index_text(record.tags),
                _index_text(record.entities),
            ),
        )

    def _replace_association_terms(self, conn: sqlite3.Connection, record: ContextRecord) -> None:
        conn.execute(
            "DELETE FROM context_record_association_terms WHERE record_id = ?", (record.id,)
        )
        for term, term_kind, weight in _association_index_terms(record):
            conn.execute(
                """
                INSERT INTO context_record_association_terms(record_id, term, term_kind, weight)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(record_id, term, term_kind) DO UPDATE SET
                  weight=excluded.weight
                """,
                (record.id, term, term_kind, weight),
            )


def _model_dict(value: object) -> dict[str, object]:
    if hasattr(value, "to_dict"):
        result = value.to_dict()  # type: ignore[attr-defined]
        return dict(result) if isinstance(result, dict) else {}
    return dict(value) if isinstance(value, dict) else {}


def _object_dict(value: object) -> dict[str, object]:
    return dict(value) if isinstance(value, dict) else {}


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _corpus_segment_row_to_dict(row: sqlite3.Row) -> dict[str, object]:
    return {
        "segment_id": row["id"],
        "document_id": row["document_id"],
        "kind": row["kind"],
        "title": row["title"],
        "text": row["text"],
        "rendered_text": row["rendered_text"],
        "uri": row["uri"] or row["document_uri"],
        "line_start": row["line_start"],
        "line_end": row["line_end"],
        "page_start": row["page_start"],
        "page_end": row["page_end"],
        "content_hash": row["content_hash"],
        "token_count": row["token_count"],
        "metadata": _json_object(row["metadata_json"]),
        "scope_user": row["scope_user"],
        "scope_project": row["scope_project"],
        "scope_repo": row["scope_repo"],
        "scope_profile": row["scope_profile"],
        "document": {
            "uri": row["document_uri"],
            "title": row["document_title"],
            "source_type": row["document_source_type"],
            "collection": row["document_collection"],
        },
    }


def _ensure_context_record_columns(conn: sqlite3.Connection, columns: dict[str, str]) -> None:
    existing = {
        str(row["name"]) for row in conn.execute("PRAGMA table_info(context_records)").fetchall()
    }
    for name, definition in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE context_records ADD COLUMN {name} {definition}")


def _ensure_context_vector_columns(conn: sqlite3.Connection, columns: dict[str, str]) -> None:
    existing = {
        str(row["name"])
        for row in conn.execute("PRAGMA table_info(context_record_vectors)").fetchall()
    }
    for name, definition in columns.items():
        if name not in existing:
            conn.execute(f"ALTER TABLE context_record_vectors ADD COLUMN {name} {definition}")


def _record_row(record: ContextRecord) -> tuple[object, ...]:
    return (
        record.id,
        record.kind,
        record.scope_user,
        record.scope_project,
        record.scope_repo,
        record.scope_profile,
        record.title,
        record.summary,
        record.details,
        json.dumps(record.tags, ensure_ascii=False),
        json.dumps(record.entities, ensure_ascii=False),
        json.dumps([source.to_dict() for source in record.sources], ensure_ascii=False),
        record.confidence,
        record.importance,
        record.trust_level,
        record.created_at,
        record.updated_at,
        record.last_accessed_at,
        record.last_confirmed_at,
        record.expires_at,
        record.source_hash,
        record.embedding_text,
        json.dumps(record.quality, ensure_ascii=False),
        record.status,
        record.superseded_by,
        record.stale_reason,
        record.archived_at,
    )


def _record_from_row(row: sqlite3.Row) -> ContextRecord:
    return ContextRecord.from_dict(
        {
            "id": row["id"],
            "kind": row["kind"],
            "scope_user": row["scope_user"],
            "scope_project": row["scope_project"],
            "scope_repo": row["scope_repo"],
            "scope_profile": row["scope_profile"],
            "title": row["title"],
            "summary": row["summary"],
            "details": row["details"],
            "tags": json.loads(row["tags_json"]),
            "entities": json.loads(row["entities_json"]),
            "sources": [
                SourceRef.from_dict(item).to_dict() for item in json.loads(row["sources_json"])
            ],
            "confidence": row["confidence"],
            "importance": row["importance"],
            "trust_level": row["trust_level"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "last_accessed_at": row["last_accessed_at"],
            "last_confirmed_at": row["last_confirmed_at"],
            "expires_at": row["expires_at"],
            "source_hash": row["source_hash"],
            "embedding_text": row["embedding_text"],
            "quality": _json_object(row["quality_json"]),
            "status": row["status"],
            "superseded_by": row["superseded_by"],
            "stale_reason": row["stale_reason"],
            "archived_at": row["archived_at"],
        }
    )


def _json_object(value: object) -> dict[str, object]:
    if value is None:
        return {}
    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _record_allows_association_edges(record: ContextRecord) -> bool:
    from .record_quality import record_allows_association_edges

    return record_allows_association_edges(record)


def _skill_link_row(link: SkillLink) -> tuple[object, ...]:
    return (
        link.record_id,
        link.skill_name,
        link.reason,
        link.confidence,
        link.source,
        link.created_at,
        link.last_used_at,
    )


def _skill_link_from_row(row: sqlite3.Row) -> SkillLink:
    return SkillLink.from_dict(
        {
            "record_id": row["record_id"],
            "skill_name": row["skill_name"],
            "reason": row["reason"],
            "confidence": row["confidence"],
            "source": row["source"],
            "created_at": row["created_at"],
            "last_used_at": row["last_used_at"],
        }
    )


def _index_text(values: list[str]) -> str:
    import re

    expanded: list[str] = []
    for value in values:
        expanded.append(value)
        expanded.append(re.sub(r"[^\w]+", " ", value))
        expanded.append(value.replace("_", " ").replace("-", " ").replace(":", " "))
    return " ".join(expanded)


def _association_index_terms(record: ContextRecord) -> list[tuple[str, str, float]]:
    terms: dict[tuple[str, str], float] = {}

    def add(term: str, term_kind: str, weight: float) -> None:
        normalized = normalize_phrase(term)
        if not normalized or len(normalized) <= 2:
            return
        key = (normalized, term_kind)
        terms[key] = max(weight, terms.get(key, 0.0))

    for entity in record.entities:
        add(entity, "entity", 3.0)
        add(entity, "identity", 3.0)
    add(record.title, "identity", 2.5)
    for source in record.sources:
        metadata = source.metadata or {}
        references = metadata.get("outbound_references")
        if isinstance(references, list):
            for reference in references:
                if not isinstance(reference, dict):
                    continue
                target = str(reference.get("target") or "")
                raw = str(reference.get("raw") or "")
                section = str(reference.get("section") or "")
                reference_term = raw or target
                add(reference_term, "source_ref", 3.5)
                add(reference_term, "identity", 4.0)
                if target and section:
                    reference_section_term = f"{target} {section}"
                    add(reference_section_term, "source_ref", 3.5)
                    add(reference_section_term, "identity", 4.0)
        context = metadata.get("context")
        if isinstance(context, dict):
            labels = context.get("labels")
            if isinstance(labels, dict):
                context_values = {}
                for key, value in labels.items():
                    label = str(value or "")
                    add(label, "identity", 2.5)
                    context_values[normalize_phrase(str(key or ""))] = label
                command = context_values.get("command")
                manual_section = context_values.get("manual_section") or context_values.get(
                    "manual section"
                )
                if command and manual_section:
                    add(f"{command} {manual_section}", "identity", 3.0)
    quality_context = record.quality.get("context") if isinstance(record.quality, dict) else None
    if isinstance(quality_context, dict):
        labels = quality_context.get("labels")
        if isinstance(labels, dict):
            context_values = {}
            for key, value in labels.items():
                label = str(value or "")
                add(label, "identity", 2.5)
                context_values[normalize_phrase(str(key or ""))] = label
            command = context_values.get("command")
            manual_section = context_values.get("manual_section") or context_values.get(
                "manual section"
            )
            if command and manual_section:
                add(f"{command} {manual_section}", "identity", 3.0)
    for tag in record.tags:
        add(tag, "tag", 2.0)
    for token in tokenize_text(
        " ".join(
            [record.title, record.summary, record.details or "", *record.tags, *record.entities]
        )
    ):
        add(token, "text", 1.0)
    return [(term, term_kind, weight) for (term, term_kind), weight in sorted(terms.items())]


def _fts_query(query: str) -> str:
    import re

    tokens = re.findall(r"[\w:-]+", query.lower())
    return " OR ".join(f'"{token}"' for token in tokens[:20])
