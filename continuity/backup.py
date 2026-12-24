"""Portable backup and restore for the continuity memory database.

A backup is a single gzip-compressed tar archive containing:

* ``continuity.db`` — a transactionally consistent SQLite snapshot taken with
  SQLite's online backup API, so it is safe while Hermes is running.
* ``manifest.json`` — provenance and verification metadata: format version,
  plugin/schema versions, timestamps, database SHA-256 and byte size, table
  counts, and vector-model inventory.
* ``config.memory.yaml`` — the verbatim ``memory:`` block from Hermes
  ``config.yaml`` when present (never the rest of the config, so API keys are
  not copied).

Restore verifies the archive before touching the target, snapshots any existing
database to ``continuity.db.pre-restore-<timestamp>``, replaces the target
atomically, runs the plugin's schema migration, and re-verifies the result.
Restore in place while Hermes is stopped; a fresh install can restore before
its first session and inherit the entire previous memory.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import socket
import sqlite3
import sys
import tarfile
import tempfile
import time
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .store import SCHEMA_VERSION, ContinuityStore

ARCHIVE_FORMAT_VERSION = 1
ARCHIVE_KIND = "continuity-memory-backup"
DB_MEMBER = "continuity.db"
MANIFEST_MEMBER = "manifest.json"
CONFIG_MEMBER = "config.memory.yaml"
ARCHIVE_SUFFIX = ".tar.gz"
BACKUP_FILENAME_PREFIX = "continuity-backup-"
MAX_MANIFEST_BYTES = 1 << 20
MAX_CONFIG_BYTES = 1 << 20
MAX_DATABASE_BYTES = 8 << 30
_CHUNK_SIZE = 1 << 20

_ALLOWED_MEMBERS = frozenset({DB_MEMBER, MANIFEST_MEMBER, CONFIG_MEMBER})
_COUNTED_TABLES = (
    "context_records",
    "context_record_vectors",
    "context_records_fts",
    "context_record_skill_links",
    "context_record_association_edges",
    "context_record_association_terms",
    "corpus_documents",
    "corpus_segments",
    "retrieval_events",
    "session_observations",
)
_SQLITE_SIDECAR_SUFFIXES = ("-journal", "-wal", "-shm")

_MEMORY_BLOCK_HEADER_RE = re.compile(r"^memory:\s*(?:#.*)?$")

_USAGE = """usage: continuity-backup [options]
       continuity-restore ARCHIVE [options]
       python -m continuity.backup {backup,restore} [options]

Create or restore a portable continuity memory archive.

  continuity-backup     snapshot the continuity database into continuity-backup-<UTC>.tar.gz
  continuity-restore    verify an archive and restore it into a Hermes install

Run ``continuity-backup --help`` or ``continuity-restore --help`` for options.
"""


class BackupError(RuntimeError):
    """Raised when a backup archive cannot be created, verified, or restored."""


def _utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _utc_stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def _plugin_version() -> str:
    manifest_path = Path(__file__).with_name("plugin.yaml")
    try:
        text = manifest_path.read_text(encoding="utf-8")
    except OSError:
        return "unknown"
    match = re.search(r"^version:\s*(\S+)\s*$", text, re.MULTILINE)
    return match.group(1) if match else "unknown"


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_file(source: Path, destination: Path) -> None:
    with source.open("rb") as src, destination.open("wb") as dst:
        while chunk := src.read(_CHUNK_SIZE):
            dst.write(chunk)
        dst.flush()
        os.fsync(dst.fileno())


def _fsync_directory(path: Path) -> None:
    with suppress(OSError):
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def _quote_identifier(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _table_names(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
    return {str(row[0]) for row in rows}


def _count_rows(conn: sqlite3.Connection, table: str) -> int:
    row = conn.execute(f"SELECT COUNT(*) FROM {_quote_identifier(table)}").fetchone()
    return int(row[0])


def _schema_versions(conn: sqlite3.Connection, tables: set[str]) -> list[int]:
    if "schema_migrations" not in tables:
        return []
    rows = conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
    return [int(row[0]) for row in rows]


def _fts_integrity(conn: sqlite3.Connection, tables: set[str]) -> str:
    if "context_records_fts" not in tables:
        return "missing"
    try:
        conn.execute(
            "INSERT INTO context_records_fts(context_records_fts) VALUES('integrity-check')"
        )
    except sqlite3.DatabaseError as exc:
        return f"error: {exc}"[:500]
    return "ok"


def _collect_counts(conn: sqlite3.Connection, tables: set[str]) -> dict[str, Any]:
    table_counts: dict[str, int] = {}
    for table in _COUNTED_TABLES:
        if table in tables:
            table_counts[table] = _count_rows(conn, table)
    counts: dict[str, Any] = {"tables": table_counts}
    if "context_records" in tables:
        with suppress(sqlite3.OperationalError):
            row = conn.execute(
                "SELECT COUNT(*) FROM context_records WHERE status = 'active'"
            ).fetchone()
            counts["context_records_active"] = int(row[0])
    vector_models: dict[str, int] = {}
    if "context_record_vectors" in tables:
        vector_models = {
            str(row[0]): int(row[1])
            for row in conn.execute(
                "SELECT model, COUNT(*) FROM context_record_vectors GROUP BY model ORDER BY model"
            )
        }
    counts["vector_models"] = vector_models
    return counts


def _inspect_database(db_path: Path) -> dict[str, Any]:
    """Run integrity, schema, and count checks against a continuity database."""

    try:
        conn = _connect(db_path)
    except sqlite3.Error as exc:
        raise BackupError(f"cannot open continuity database {db_path}: {exc}") from exc
    try:
        tables = _table_names(conn)
        if "context_records" not in tables:
            raise BackupError(
                f"{db_path} does not contain continuity tables (missing context_records); "
                "is this the right database?"
            )
        integrity_rows = [str(row[0]) for row in conn.execute("PRAGMA integrity_check")]
        integrity = "ok" if integrity_rows == ["ok"] else "; ".join(integrity_rows)[:1000]
        try:
            foreign_key_violations = len(conn.execute("PRAGMA foreign_key_check").fetchall())
        except sqlite3.DatabaseError as exc:
            foreign_key_violations = -1
            integrity_note = f"foreign_key_check failed: {exc}"
        else:
            integrity_note = ""
        schema_versions = _schema_versions(conn, tables)
        counts = _collect_counts(conn, tables)
        checks: dict[str, Any] = {
            "integrity": integrity,
            "foreign_key_violations": foreign_key_violations,
            "fts_integrity": _fts_integrity(conn, tables),
        }
        if integrity_note:
            checks["foreign_key_note"] = integrity_note
        return {
            "schema_versions": schema_versions,
            "schema_version": max(schema_versions, default=0),
            "counts": counts,
            "checks": checks,
        }
    except sqlite3.Error as exc:
        raise BackupError(f"cannot read continuity database {db_path}: {exc}") from exc
    finally:
        conn.close()


def _snapshot_database(source: Path, destination: Path) -> None:
    """Take a consistent SQLite snapshot using the online backup API."""

    try:
        source_conn = _connect(source)
    except sqlite3.Error as exc:
        raise BackupError(f"cannot open continuity database {source}: {exc}") from exc
    try:
        destination_conn = sqlite3.connect(str(destination))
        try:
            source_conn.backup(destination_conn)
        finally:
            destination_conn.close()
    except sqlite3.Error as exc:
        raise BackupError(f"could not snapshot {source}: {exc}") from exc
    finally:
        source_conn.close()


def extract_memory_config_block(text: str) -> str | None:
    """Return the verbatim top-level ``memory:`` block from a Hermes config.

    Only the ``memory`` section is copied so API keys or provider credentials
    elsewhere in ``config.yaml`` never enter a memory archive.
    """

    header_index: int | None = None
    for index, line in enumerate(text.splitlines()):
        if _MEMORY_BLOCK_HEADER_RE.match(line):
            header_index = index
            break
        if line.startswith("memory:") and line.strip() != "memory:":
            return line.rstrip() + "\n"
    if header_index is None:
        return None
    lines = text.splitlines()
    block = [lines[header_index].rstrip()]
    for line in lines[header_index + 1 :]:
        if not line.strip():
            block.append("")
            continue
        if not line[0].isspace():
            break
        block.append(line.rstrip())
    while block and not block[-1]:
        block.pop()
    return "\n".join(block) + "\n"


def _read_config_block(config_path: Path) -> str | None:
    try:
        text = config_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return extract_memory_config_block(text)


def _resolve_backup_output(output: str | Path | None, hermes_home: Path) -> Path:
    default_name = f"{BACKUP_FILENAME_PREFIX}{_utc_stamp()}{ARCHIVE_SUFFIX}"
    if output is None:
        return hermes_home / "backups" / "continuity" / default_name
    raw = str(output)
    path = Path(output).expanduser()
    if (path.exists() and path.is_dir()) or raw.endswith(("/", os.sep)) or path.suffix == "":
        return path / default_name
    return path


def _tar_info(name: str, size: int, mtime: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name=name)
    info.size = size
    info.mtime = mtime
    info.mode = 0o600
    info.type = tarfile.REGTYPE
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    return info


def _add_archive_member(archive: tarfile.TarFile, name: str, data: bytes, mtime: int) -> None:
    archive.addfile(_tar_info(name, len(data), mtime), io.BytesIO(data))


def _write_archive(
    archive_path: Path,
    snapshot: Path,
    manifest: dict[str, Any],
    config_text: str | None,
) -> None:
    manifest_bytes = (
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    mtime = int(time.time())
    with tarfile.open(archive_path, "w:gz", compresslevel=6) as archive:
        _add_archive_member(archive, MANIFEST_MEMBER, manifest_bytes, mtime)
        if config_text is not None:
            _add_archive_member(archive, CONFIG_MEMBER, config_text.encode("utf-8"), mtime)
        with snapshot.open("rb") as handle:
            archive.addfile(_tar_info(DB_MEMBER, snapshot.stat().st_size, mtime), handle)


def _read_manifest(archive: tarfile.TarFile, member: tarfile.TarInfo) -> dict[str, Any]:
    if member.size > MAX_MANIFEST_BYTES:
        raise BackupError("archive manifest is too large")
    handle = archive.extractfile(member)
    if handle is None:
        raise BackupError("archive manifest is unreadable")
    with handle:
        raw = handle.read(MAX_MANIFEST_BYTES + 1)
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BackupError(f"archive manifest is not valid JSON: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("kind") != ARCHIVE_KIND:
        raise BackupError("archive is not a continuity memory backup")
    format_version = manifest.get("format_version")
    if not isinstance(format_version, int):
        raise BackupError("archive manifest has no valid format_version")
    if format_version > ARCHIVE_FORMAT_VERSION:
        raise BackupError(
            f"archive format v{format_version} is newer than supported "
            f"v{ARCHIVE_FORMAT_VERSION}; upgrade the plugin"
        )
    if format_version < 1:
        raise BackupError(f"unsupported archive format version: {format_version}")
    database = manifest.get("database")
    if not isinstance(database, dict):
        raise BackupError("archive manifest is missing database metadata")
    sha256 = database.get("sha256")
    size_bytes = database.get("size_bytes")
    if not isinstance(sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise BackupError("archive manifest has an invalid database sha256")
    if not isinstance(size_bytes, int) or size_bytes < 0 or size_bytes > MAX_DATABASE_BYTES:
        raise BackupError("archive manifest has an invalid database size")
    return manifest


def _extract_archive(archive_path: Path, workdir: Path) -> dict[str, Any]:
    """Safely extract an archive into ``workdir`` and verify its checksum.

    Members are allowlisted by exact name and streamed to fixed paths, so
    crafted member names, links, or duplicates can never escape ``workdir``.
    """

    if not archive_path.is_file():
        raise BackupError(f"backup archive not found: {archive_path}")
    try:
        with tarfile.open(archive_path, "r:gz") as archive:
            files: dict[str, tarfile.TarInfo] = {}
            for member in archive.getmembers():
                if member.name not in _ALLOWED_MEMBERS:
                    raise BackupError(f"unexpected archive member: {member.name!r}")
                if not member.isfile() or member.issym() or member.islnk():
                    raise BackupError(f"unsupported archive member type: {member.name!r}")
                if member.name in files:
                    raise BackupError(f"duplicate archive member: {member.name!r}")
                files[member.name] = member
            if MANIFEST_MEMBER not in files:
                raise BackupError("archive is missing manifest.json")
            if DB_MEMBER not in files:
                raise BackupError("archive is missing continuity.db")
            manifest = _read_manifest(archive, files[MANIFEST_MEMBER])
            database = manifest["database"]
            sha256 = str(database["sha256"])
            size_bytes = int(database["size_bytes"])
            db_member = files[DB_MEMBER]
            if db_member.size != size_bytes:
                raise BackupError(
                    f"database size mismatch: manifest says {size_bytes} bytes, "
                    f"archive member has {db_member.size}"
                )
            db_target = workdir / DB_MEMBER
            digest = hashlib.sha256()
            written = 0
            db_handle = archive.extractfile(db_member)
            if db_handle is None:
                raise BackupError("archive database member is unreadable")
            with db_handle, db_target.open("wb") as out:
                while chunk := db_handle.read(_CHUNK_SIZE):
                    written += len(chunk)
                    if written > size_bytes:
                        raise BackupError("database member is larger than its declared size")
                    digest.update(chunk)
                    out.write(chunk)
            if written != size_bytes:
                raise BackupError(
                    f"database size mismatch: expected {size_bytes} bytes, read {written}"
                )
            if digest.hexdigest() != sha256:
                raise BackupError("database sha256 mismatch: archive is corrupt or was modified")
            config_text: str | None = None
            config_member: str | None = None
            config_meta = manifest.get("config")
            if (
                isinstance(config_meta, dict)
                and config_meta.get("included")
                and (CONFIG_MEMBER not in files)
            ):
                raise BackupError(f"archive is missing {CONFIG_MEMBER} declared in manifest")
            if CONFIG_MEMBER in files:
                member = files[CONFIG_MEMBER]
                if member.size > MAX_CONFIG_BYTES:
                    raise BackupError("archived config block is too large")
                config_handle = archive.extractfile(member)
                if config_handle is None:
                    raise BackupError("archived config block is unreadable")
                with config_handle:
                    config_text = config_handle.read(MAX_CONFIG_BYTES + 1).decode(
                        "utf-8", errors="replace"
                    )
                config_member = CONFIG_MEMBER
    except BackupError:
        raise
    except (tarfile.TarError, OSError, EOFError) as exc:
        raise BackupError(f"cannot read backup archive {archive_path}: {exc}") from exc
    return {
        "manifest": manifest,
        "database_path": db_target,
        "config_text": config_text,
        "config_member": config_member,
    }


def _check_against_manifest(manifest: dict[str, Any], inspection: dict[str, Any]) -> None:
    integrity = inspection["checks"]["integrity"]
    if integrity != "ok":
        raise BackupError(f"archived database failed SQLite integrity check: {integrity}")
    expected_counts = manifest.get("counts")
    if not isinstance(expected_counts, dict):
        return
    actual_counts = inspection["counts"]
    expected_tables = expected_counts.get("tables")
    if isinstance(expected_tables, dict):
        actual_tables = actual_counts["tables"]
        for table, expected in expected_tables.items():
            if not isinstance(expected, int):
                continue
            actual = actual_tables.get(table)
            if actual is None:
                raise BackupError(
                    f"archived database is missing table {table!r} listed in its manifest"
                )
            if actual != expected:
                raise BackupError(
                    f"table {table!r} count mismatch: manifest says {expected}, database has {actual}"
                )
    expected_active = expected_counts.get("context_records_active")
    actual_active = actual_counts.get("context_records_active")
    if (
        isinstance(expected_active, int)
        and isinstance(actual_active, int)
        and actual_active != expected_active
    ):
        raise BackupError(
            f"active record count mismatch: manifest says {expected_active}, "
            f"database has {actual_active}"
        )
    expected_models = expected_counts.get("vector_models")
    if isinstance(expected_models, dict) and expected_models != actual_counts["vector_models"]:
        raise BackupError(
            "vector model inventory mismatch: manifest says "
            f"{expected_models}, database has {actual_counts['vector_models']}"
        )


def _inspection_warnings(inspection: dict[str, Any]) -> list[str]:
    warnings: list[str] = []
    checks = inspection["checks"]
    if checks["fts_integrity"] != "ok":
        warnings.append(f"full-text index check: {checks['fts_integrity']}")
    violations = checks["foreign_key_violations"]
    if isinstance(violations, int) and violations > 0:
        warnings.append(f"foreign key violations: {violations}")
    note = checks.get("foreign_key_note")
    if note:
        warnings.append(str(note))
    return warnings


def create_backup(
    db_path: str | Path,
    output: str | Path | None = None,
    *,
    config_path: str | Path | None = None,
    hermes_home: str | Path | None = None,
    verify: bool = True,
) -> dict[str, Any]:
    """Create a verified ``.tar.gz`` backup of a continuity database.

    ``output`` may be an archive file path (ending in ``.tar.gz``/``.tgz``/
    ``.tar``), a directory (any other path), or ``None`` for the default
    ``<hermes_home>/backups/continuity/continuity-backup-<UTC>.tar.gz``.
    """

    source = Path(db_path).expanduser()
    if not source.is_file():
        raise BackupError(f"continuity database not found: {source}")
    home = Path(hermes_home).expanduser() if hermes_home is not None else source.parent.parent
    output_file = _resolve_backup_output(output, home)
    resolved_output = output_file.expanduser()
    if resolved_output.exists() and not resolved_output.is_dir():
        raise BackupError(
            f"output already exists: {resolved_output} (choose another path or remove it)"
        )
    if resolved_output.resolve() == source.resolve():
        raise BackupError("output path must differ from the source database")
    resolved_output.parent.mkdir(parents=True, exist_ok=True)
    config_file = Path(config_path).expanduser() if config_path is not None else None

    with tempfile.TemporaryDirectory(prefix="continuity-backup-") as tmp:
        snapshot = Path(tmp) / DB_MEMBER
        _snapshot_database(source, snapshot)
        inspection = _inspect_database(snapshot)
        integrity = inspection["checks"]["integrity"]
        if integrity != "ok":
            raise BackupError(f"source database failed SQLite integrity check: {integrity}")
        config_text = _read_config_block(config_file) if config_file is not None else None
        manifest: dict[str, Any] = {
            "format_version": ARCHIVE_FORMAT_VERSION,
            "kind": ARCHIVE_KIND,
            "created_at": _utc_now_iso(),
            "generator": {"name": "continuity-backup", "plugin_version": _plugin_version()},
            "source": {
                "hostname": socket.gethostname(),
                "database_path": str(source),
                "config_path": (
                    str(config_file)
                    if config_text is not None and config_file is not None
                    else None
                ),
            },
            "database": {
                "member": DB_MEMBER,
                "size_bytes": snapshot.stat().st_size,
                "sha256": _sha256_file(snapshot),
                "schema_version": inspection["schema_version"],
                "schema_versions": inspection["schema_versions"],
                "integrity": integrity,
                "foreign_key_violations": inspection["checks"]["foreign_key_violations"],
                "fts_integrity": inspection["checks"]["fts_integrity"],
            },
            "config": {
                "member": CONFIG_MEMBER if config_text is not None else None,
                "included": config_text is not None,
            },
            "counts": inspection["counts"],
        }
        partial = resolved_output.with_name(resolved_output.name + ".partial")
        try:
            _write_archive(partial, snapshot, manifest, config_text)
            partial.chmod(0o600)
            if verify:
                verify_archive(partial)
            partial.replace(resolved_output)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
    _fsync_directory(resolved_output.parent)
    return {
        "archive": str(resolved_output.resolve()),
        "archive_bytes": resolved_output.stat().st_size,
        "archive_sha256": _sha256_file(resolved_output),
        "verified": bool(verify),
        "created_at": manifest["created_at"],
        "plugin_version": manifest["generator"]["plugin_version"],
        "database": {
            "schema_version": manifest["database"]["schema_version"],
            "sha256": manifest["database"]["sha256"],
            "size_bytes": manifest["database"]["size_bytes"],
        },
        "counts": manifest["counts"],
        "config_included": config_text is not None,
        "warnings": _inspection_warnings(inspection),
    }


def verify_archive(archive_path: str | Path) -> dict[str, Any]:
    """Verify a backup archive without writing to any Hermes install."""

    archive = Path(archive_path).expanduser()
    with tempfile.TemporaryDirectory(prefix="continuity-verify-") as tmp:
        extracted = _extract_archive(archive, Path(tmp))
        inspection = _inspect_database(extracted["database_path"])
        _check_against_manifest(extracted["manifest"], inspection)
    return {
        "ok": True,
        "archive": str(archive.resolve()),
        "archive_size_bytes": archive.stat().st_size,
        "manifest": extracted["manifest"],
        "checks": {
            **inspection["checks"],
            "sha256": "ok",
            "counts": "ok",
        },
        "warnings": _inspection_warnings(inspection),
        "config_member": extracted["config_member"],
        "config_text": extracted["config_text"],
    }


def _sidecar_paths(target: Path) -> list[Path]:
    return [
        target,
        *(target.with_name(target.name + suffix) for suffix in _SQLITE_SIDECAR_SUFFIXES),
    ]


def _processes_with_open_file(paths: list[Path]) -> list[dict[str, object]]:
    """Return other processes holding open handles on any path (Linux only)."""

    proc = Path("/proc")
    if not proc.is_dir():
        return []
    targets = {str(path.resolve()) for path in paths}
    current_pid = os.getpid()
    holders: list[dict[str, object]] = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == current_pid:
            continue
        try:
            open_targets = []
            for descriptor in (entry / "fd").iterdir():
                try:
                    open_targets.append(str(descriptor.readlink()).removesuffix(" (deleted)"))
                except OSError:
                    continue
        except OSError:
            continue
        if any(open_target in targets for open_target in open_targets):
            name = "unknown"
            with suppress(OSError):
                name = (entry / "comm").read_text(encoding="utf-8").strip() or "unknown"
            holders.append({"pid": int(entry.name), "process": name})
    return holders


def _snapshot_existing_database(target: Path) -> Path | None:
    if not target.exists():
        return None
    stamp = _utc_stamp()
    candidate = target.with_name(f"{target.name}.pre-restore-{stamp}")
    suffix = 1
    while candidate.exists():
        candidate = target.with_name(f"{target.name}.pre-restore-{stamp}-{suffix}")
        suffix += 1
    try:
        _snapshot_database(target, candidate)
    except BackupError:
        candidate.unlink(missing_ok=True)
        _copy_file(target, candidate)
    candidate.chmod(0o600)
    return candidate


def restore_backup(
    archive_path: str | Path,
    db_path: str | Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Restore a verified archive into ``db_path``.

    In-place restores should be run with Hermes stopped. The existing database
    (when present) is snapshotted to ``continuity.db.pre-restore-<UTC>`` before
    replacement, and the restored file is migrated and re-verified.
    """

    archive = Path(archive_path).expanduser()
    target = Path(db_path).expanduser()
    if target.exists() and not target.is_file():
        raise BackupError(f"restore target is not a file path: {target}")
    with tempfile.TemporaryDirectory(prefix="continuity-restore-") as tmp:
        extracted = _extract_archive(archive, Path(tmp))
        manifest = extracted["manifest"]
        inspection = _inspect_database(extracted["database_path"])
        _check_against_manifest(manifest, inspection)
        database = manifest["database"]
        backup_schema = database.get("schema_version")
        if not isinstance(backup_schema, int):
            backup_schema = inspection["schema_version"]
        if backup_schema > SCHEMA_VERSION and not force:
            raise BackupError(
                f"backup uses continuity schema v{backup_schema}, but this plugin supports "
                f"up to v{SCHEMA_VERSION}; upgrade the plugin or pass --force to restore anyway"
            )
        warnings = _inspection_warnings(inspection)
        holders = _processes_with_open_file(_sidecar_paths(target))
        if holders and not force:
            names = ", ".join(f"{holder['process']}({holder['pid']})" for holder in holders)
            raise BackupError(
                f"target database is open by another process: {names}; stop Hermes before "
                "restoring in place, or pass --force"
            )
        if holders:
            names = ", ".join(f"{holder['process']}({holder['pid']})" for holder in holders)
            warnings.append(f"target was open by {names}; restored anyway (--force)")
        target.parent.mkdir(parents=True, exist_ok=True)
        pre_restore = _snapshot_existing_database(target)
        staging = target.with_name(f".{target.name}.restore-{os.getpid()}-{os.urandom(4).hex()}")
        try:
            _copy_file(extracted["database_path"], staging)
            staging.chmod(0o600)
            for sidecar in _sidecar_paths(target)[1:]:
                sidecar.unlink(missing_ok=True)
            staging.replace(target)
        finally:
            staging.unlink(missing_ok=True)
        _fsync_directory(target.parent)
        try:
            ContinuityStore(target).migrate()
        except sqlite3.Error as exc:
            raise BackupError(
                f"restored database could not be migrated: {exc}; "
                f"previous database preserved at {pre_restore}"
            ) from exc
        final = _inspect_database(target)
        if final["checks"]["integrity"] != "ok":
            raise BackupError(
                f"restored database failed SQLite integrity check: "
                f"{final['checks']['integrity']}; previous database preserved at {pre_restore}"
            )
        warnings.extend(
            warning for warning in _inspection_warnings(final) if warning not in warnings
        )
        return {
            "archive": str(archive.resolve()),
            "restored_to": str(target.resolve()),
            "database_sha256": str(database["sha256"]),
            "database_bytes": target.stat().st_size,
            "backup_created_at": manifest.get("created_at"),
            "backup_hostname": (
                manifest.get("source", {}).get("hostname")
                if isinstance(manifest.get("source"), dict)
                else None
            ),
            "backup_plugin_version": (
                manifest.get("generator", {}).get("plugin_version")
                if isinstance(manifest.get("generator"), dict)
                else None
            ),
            "schema": {
                "backup": backup_schema,
                "current": SCHEMA_VERSION,
                "migrated": backup_schema != SCHEMA_VERSION,
            },
            "counts": final["counts"],
            "checks": final["checks"],
            "pre_restore_backup": str(pre_restore) if pre_restore is not None else None,
            "config_member": extracted["config_member"],
            "config_text": extracted["config_text"],
            "warnings": warnings,
        }


def _summarize_counts(counts: dict[str, Any]) -> tuple[int, int, int, dict[str, int]]:
    tables = counts.get("tables") if isinstance(counts.get("tables"), dict) else {}
    records = int(tables.get("context_records", 0))
    active_value = counts.get("context_records_active", records)
    active = int(active_value) if isinstance(active_value, int) else records
    vectors = int(tables.get("context_record_vectors", 0))
    raw_models = counts.get("vector_models")
    models = (
        {str(name): int(count) for name, count in raw_models.items()}
        if isinstance(raw_models, dict)
        else {}
    )
    return records, active, vectors, models


def _format_vector_models(models: dict[str, int]) -> str:
    if not models:
        return ""
    parts = ", ".join(f"{name}={count}" for name, count in sorted(models.items()))
    return f" [{parts}]"


def _print_backup_summary(summary: dict[str, Any]) -> None:
    records, active, vectors, models = _summarize_counts(summary["counts"])
    header = "Continuity backup created" + (" (verified)" if summary.get("verified") else "")
    lines = [
        header,
        f"  archive: {summary['archive']}",
        f"  size: {_format_bytes(int(summary['archive_bytes']))}",
        f"  records: {records} total ({active} active)",
        f"  vectors: {vectors}{_format_vector_models(models)}",
        f"  schema: v{summary['database']['schema_version']}",
        "  config: "
        + (
            "memory: config block included"
            if summary.get("config_included")
            else "no memory: config block found"
        ),
        f"  sha256: {summary['archive_sha256']}",
    ]
    for warning in summary.get("warnings") or []:
        lines.append(f"  warning: {warning}")
    print("\n".join(lines))


def _print_verify_summary(report: dict[str, Any], target: Path) -> None:
    manifest = report["manifest"]
    counts = manifest.get("counts") if isinstance(manifest.get("counts"), dict) else {}
    records, active, vectors, models = _summarize_counts(counts)
    database = manifest.get("database") if isinstance(manifest.get("database"), dict) else {}
    lines = [
        "Continuity backup archive is valid (dry run; nothing written)",
        f"  archive: {report['archive']}",
        f"  target would be: {target}",
        f"  created: {manifest.get('created_at', 'unknown')}",
        f"  records: {records} total ({active} active)",
        f"  vectors: {vectors}{_format_vector_models(models)}",
        f"  schema: v{database.get('schema_version', 'unknown')}",
    ]
    for warning in report.get("warnings") or []:
        lines.append(f"  warning: {warning}")
    print("\n".join(lines))


def _print_restore_summary(summary: dict[str, Any]) -> None:
    records, active, vectors, models = _summarize_counts(summary["counts"])
    schema = summary["schema"]
    created = summary.get("backup_created_at") or "unknown"
    hostname = summary.get("backup_hostname")
    lines = [
        "Continuity memory restored",
        f"  archive: {summary['archive']}",
        f"  target: {summary['restored_to']}",
        f"  records: {records} total ({active} active)",
        f"  vectors: {vectors}{_format_vector_models(models)}",
        f"  backup created: {created}" + (f" on {hostname}" if hostname else ""),
        f"  schema: backup v{schema['backup']} -> plugin v{schema['current']}"
        + (" (migrated)" if schema.get("migrated") else ""),
    ]
    if summary.get("pre_restore_backup"):
        lines.append(f"  previous database saved to: {summary['pre_restore_backup']}")
    for warning in summary.get("warnings") or []:
        lines.append(f"  warning: {warning}")
    lines.append(
        f"  next: start a Hermes session and run continuity_status; expect record_count={records}"
    )
    if summary.get("config_member"):
        lines.append(
            "  config: archive carries a memory: block; use --show-config to print it "
            "for manual merge"
        )
    print("\n".join(lines))


def backup_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="continuity-backup",
        description="Back up the continuity memory database into a portable archive.",
    )
    parser.add_argument(
        "--hermes-home",
        default=os.environ.get("HERMES_HOME", str(Path.home() / ".hermes")),
        help="Hermes home; defaults to HERMES_HOME or ~/.hermes.",
    )
    parser.add_argument(
        "--db", help="Path to continuity.db; defaults to HERMES_HOME/continuity/continuity.db."
    )
    parser.add_argument(
        "-o",
        "--output",
        help=(
            "Archive file path, or a directory for continuity-backup-<UTC>.tar.gz. "
            "Defaults to HERMES_HOME/backups/continuity/."
        ),
    )
    parser.add_argument(
        "--config", help="Path to Hermes config.yaml; defaults to HERMES_HOME/config.yaml."
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args(argv)
    hermes_home = Path(args.hermes_home).expanduser()
    db_path = (
        Path(args.db).expanduser() if args.db else hermes_home / "continuity" / "continuity.db"
    )
    config_path = Path(args.config).expanduser() if args.config else hermes_home / "config.yaml"
    try:
        summary = create_backup(
            db_path,
            args.output,
            config_path=config_path,
            hermes_home=hermes_home,
        )
    except (BackupError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        _print_backup_summary(summary)
    return 0


def restore_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="continuity-restore",
        description="Restore a continuity memory backup into a Hermes install.",
    )
    parser.add_argument("archive", help="Path to a continuity-backup-*.tar.gz archive.")
    parser.add_argument(
        "--hermes-home",
        default=os.environ.get("HERMES_HOME", str(Path.home() / ".hermes")),
        help="Hermes home; defaults to HERMES_HOME or ~/.hermes.",
    )
    parser.add_argument(
        "--db", help="Target continuity.db; defaults to HERMES_HOME/continuity/continuity.db."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Restore even if the target is open in another process or the backup schema is newer.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify the archive and report what would be restored; write nothing.",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="Print the archived memory: config block after verifying or restoring.",
    )
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    args = parser.parse_args(argv)
    hermes_home = Path(args.hermes_home).expanduser()
    db_path = (
        Path(args.db).expanduser() if args.db else hermes_home / "continuity" / "continuity.db"
    )
    archive_path = Path(args.archive).expanduser()
    try:
        if args.dry_run:
            report = verify_archive(archive_path)
            if args.json:
                summary = {
                    "dry_run": True,
                    "ok": True,
                    "archive": report["archive"],
                    "target": str(db_path),
                    "manifest": report["manifest"],
                    "checks": report["checks"],
                    "warnings": report["warnings"],
                    "config_member": report["config_member"],
                }
                print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
            else:
                _print_verify_summary(report, db_path)
                if args.show_config and report["config_text"]:
                    print("\n--- archived memory: config block ---")
                    print(report["config_text"].rstrip())
            return 0
        summary = restore_backup(archive_path, db_path, force=args.force)
    except (BackupError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    config_text = summary.pop("config_text", None)
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        _print_restore_summary(summary)
    if args.show_config and config_text:
        print("\n--- archived memory: config block ---")
        print(config_text.rstrip())
    return 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch ``backup``/``restore`` subcommands for ``python -m`` use."""

    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(_USAGE, file=sys.stderr)
        return 2
    command, *rest = args
    if command in {"-h", "--help"}:
        print(_USAGE)
        return 0
    if command == "backup":
        return backup_main(rest)
    if command == "restore":
        return restore_main(rest)
    print(f"error: unknown command {command!r}\n{_USAGE}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
