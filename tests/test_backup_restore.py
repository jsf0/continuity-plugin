from __future__ import annotations

import hashlib
import io
import json
import os
import sqlite3
import subprocess
import sys
import tarfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from continuity.backup import (
    ARCHIVE_FORMAT_VERSION,
    CONFIG_MEMBER,
    DB_MEMBER,
    MANIFEST_MEMBER,
    BackupError,
    backup_main,
    create_backup,
    extract_memory_config_block,
    restore_backup,
    restore_main,
    verify_archive,
)
from continuity.models import ContextRecord, SkillLink
from continuity.store import SCHEMA_VERSION, ContinuityStore

ROOT = Path(__file__).resolve().parents[1]


def _seed_store(db_path: Path) -> None:
    store = ContinuityStore(db_path)
    store.migrate()
    store.upsert_record(
        ContextRecord.new(
            id="r_pref",
            kind="user_preference",
            title="Editor choice",
            summary="Joseph uses Neovim for all source editing.",
            tags=["editor", "neovim"],
        ),
        create_associations=False,
    )
    store.upsert_record(
        ContextRecord.new(
            id="r_fact",
            kind="user_fact",
            title="Faith",
            summary="Joseph is a Byzantine Catholic.",
            tags=["religion", "faith"],
        ),
        create_associations=False,
    )
    store.upsert_vector(
        record_id="r_pref", model="test-embed-v1", dimensions=3, vector=[0.1, 0.2, 0.3]
    )
    store.upsert_vector(
        record_id="r_fact", model="test-embed-v1", dimensions=3, vector=[0.4, 0.5, 0.6]
    )
    store.upsert_association_edge("r_fact", "r_pref", strength=0.6, edge_type="term_overlap")
    store.upsert_skill_link(
        SkillLink(record_id="r_pref", skill_name="editor-setup", source="explicit_user")
    )
    store.set_state("dream:last_run_at", "2026-12-24T00:00:00Z")
    store.add_session_observation(
        session_id="sess-1",
        turn_index=1,
        user_content="remember editor preference",
        assistant_content="noted",
        max_chars=200,
    )


def _backup_seeded(tmp_path: Path) -> tuple[Path, Path]:
    db_path = tmp_path / "source" / "continuity" / "continuity.db"
    _seed_store(db_path)
    archive = tmp_path / "continuity-backup-test.tar.gz"
    create_backup(db_path, archive, hermes_home=tmp_path / "source")
    return db_path, archive


def _rewrite_archive(
    archive_path: Path,
    *,
    manifest_mutator: Callable[[dict[str, Any]], None] | None = None,
    extra_member: tuple[str, bytes] | None = None,
    replace_db_with_link: str | None = None,
) -> None:
    with tarfile.open(archive_path, "r:gz") as source:
        contents = {
            member.name: source.extractfile(member).read()
            for member in source.getmembers()
            if member.isfile()
        }
    if manifest_mutator is not None:
        manifest = json.loads(contents[MANIFEST_MEMBER])
        manifest_mutator(manifest)
        contents[MANIFEST_MEMBER] = (json.dumps(manifest) + "\n").encode("utf-8")
    with tarfile.open(archive_path, "w:gz") as destination:
        for name, data in contents.items():
            if replace_db_with_link is not None and name == DB_MEMBER:
                link = tarfile.TarInfo(name)
                link.type = tarfile.SYMTYPE
                link.linkname = replace_db_with_link
                destination.addfile(link)
                continue
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o600
            destination.addfile(info, io.BytesIO(data))
        if extra_member is not None:
            name, data = extra_member
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o600
            destination.addfile(info, io.BytesIO(data))


def test_backup_creates_verified_archive_with_manifest_and_config(tmp_path: Path) -> None:
    home = tmp_path / "hermes"
    db_path = home / "continuity" / "continuity.db"
    _seed_store(db_path)
    config_path = home / "config.yaml"
    config_path.write_text(
        "model:\n"
        "  default: some-model\n"
        "memory:\n"
        "  provider: continuity\n"
        "  continuity:\n"
        "    vector:\n"
        "      enabled: true\n"
        "skills:\n"
        "  auto_load: []\n",
        encoding="utf-8",
    )
    summary = create_backup(
        db_path,
        tmp_path / "out" / "mem.tar.gz",
        config_path=config_path,
        hermes_home=home,
    )
    archive = Path(summary["archive"])
    assert archive.is_file()
    assert archive.stat().st_mode & 0o777 == 0o600
    assert summary["verified"] is True
    assert summary["config_included"] is True
    assert summary["counts"]["tables"]["context_records"] == 2
    assert summary["counts"]["tables"]["context_record_vectors"] == 2
    assert summary["counts"]["tables"]["context_record_association_edges"] == 1
    assert summary["counts"]["tables"]["context_record_skill_links"] == 1
    assert summary["counts"]["tables"]["session_observations"] == 1
    assert summary["counts"]["context_records_active"] == 2
    assert summary["counts"]["vector_models"] == {"test-embed-v1": 2}
    assert summary["database"]["schema_version"] == SCHEMA_VERSION
    assert summary["warnings"] == []
    assert summary["archive_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    with tarfile.open(archive, "r:gz") as stored:
        assert sorted(stored.getnames()) == sorted([MANIFEST_MEMBER, CONFIG_MEMBER, DB_MEMBER])
        manifest = json.loads(stored.extractfile(MANIFEST_MEMBER).read())
        db_bytes = stored.extractfile(DB_MEMBER).read()
        config_text = stored.extractfile(CONFIG_MEMBER).read().decode("utf-8")
    assert manifest["kind"] == "continuity-memory-backup"
    assert manifest["format_version"] == ARCHIVE_FORMAT_VERSION
    assert manifest["generator"]["plugin_version"] == "0.6.0"
    assert manifest["database"]["size_bytes"] == len(db_bytes)
    assert manifest["database"]["sha256"] == hashlib.sha256(db_bytes).hexdigest()
    assert manifest["config"] == {"member": CONFIG_MEMBER, "included": True}
    assert "memory:\n" in config_text
    assert "provider: continuity" in config_text
    assert "some-model" not in config_text


def test_backup_default_path_is_timestamped_under_hermes_home(tmp_path: Path) -> None:
    home = tmp_path / "hermes"
    db_path = home / "continuity" / "continuity.db"
    _seed_store(db_path)
    summary = create_backup(db_path, hermes_home=home)
    archive = Path(summary["archive"])
    assert archive.parent == (home / "backups" / "continuity").resolve()
    assert archive.name.startswith("continuity-backup-")
    assert archive.name.endswith(".tar.gz")
    assert summary["config_included"] is False

    output_dir = tmp_path / "archives"
    output_dir.mkdir()
    second = create_backup(db_path, output_dir, hermes_home=home)
    assert Path(second["archive"]).parent == output_dir.resolve()
    assert Path(second["archive"]).name.startswith("continuity-backup-")


def test_backup_refuses_to_overwrite_existing_archive(tmp_path: Path) -> None:
    home = tmp_path / "hermes"
    db_path = home / "continuity" / "continuity.db"
    _seed_store(db_path)
    archive = tmp_path / "fixed.tar.gz"
    create_backup(db_path, archive, hermes_home=home)
    with pytest.raises(BackupError, match="already exists"):
        create_backup(db_path, archive, hermes_home=home)


def test_restore_into_fresh_install_round_trips_entire_memory(tmp_path: Path) -> None:
    _, archive = _backup_seeded(tmp_path)
    new_home = tmp_path / "new-hermes"
    target = new_home / "continuity" / "continuity.db"
    summary = restore_backup(archive, target)
    assert summary["restored_to"] == str(target.resolve())
    assert summary["pre_restore_backup"] is None
    assert summary["schema"] == {
        "backup": SCHEMA_VERSION,
        "current": SCHEMA_VERSION,
        "migrated": False,
    }
    assert target.stat().st_mode & 0o777 == 0o600
    store = ContinuityStore(target)
    records = {record.id: record for record in store.list_records()}
    assert set(records) == {"r_pref", "r_fact"}
    assert records["r_fact"].title == "Faith"
    assert records["r_pref"].tags == ["editor", "neovim"]
    assert store.count_vectors(model="test-embed-v1") == 2
    edges = store.list_association_edges("r_pref")
    assert [(edge.edge_type, edge.strength) for edge in edges] == [("term_overlap", 0.6)]
    links = store.list_skill_links("r_pref")
    assert [(link.skill_name, link.source) for link in links] == [("editor-setup", "explicit_user")]
    assert store.get_state("dream:last_run_at") == "2026-12-24T00:00:00Z"
    observations = store.list_unconsolidated_observations("sess-1")
    assert len(observations) == 1
    assert observations[0]["user_content"] == "remember editor preference"
    hits = store.fts_search("Byzantine", limit=5)
    assert hits and hits[0].record.id == "r_fact"
    assert summary["counts"]["tables"]["context_records"] == 2
    assert summary["counts"]["tables"]["context_record_vectors"] == 2
    assert summary["counts"]["vector_models"] == {"test-embed-v1": 2}
    assert summary["checks"]["integrity"] == "ok"


def test_restore_replaces_existing_database_and_keeps_pre_restore_snapshot(
    tmp_path: Path,
) -> None:
    _, archive = _backup_seeded(tmp_path)
    target = tmp_path / "existing" / "continuity" / "continuity.db"
    old_store = ContinuityStore(target)
    old_store.migrate()
    old_store.upsert_record(
        ContextRecord.new(
            id="r_old",
            kind="lesson_learned",
            title="Old memory",
            summary="This record should survive only in the pre-restore snapshot.",
        ),
        create_associations=False,
    )
    summary = restore_backup(archive, target)
    pre_restore = summary["pre_restore_backup"]
    assert pre_restore is not None
    pre_path = Path(pre_restore)
    assert pre_path.is_file()
    assert pre_path.name.startswith("continuity.db.pre-restore-")
    assert pre_path.stat().st_mode & 0o777 == 0o600
    assert {record.id for record in ContinuityStore(pre_path).list_records()} == {"r_old"}
    assert {record.id for record in ContinuityStore(target).list_records()} == {
        "r_pref",
        "r_fact",
    }


def test_restore_of_empty_migrated_database_round_trips(tmp_path: Path) -> None:
    db_path = tmp_path / "empty" / "continuity" / "continuity.db"
    ContinuityStore(db_path).migrate()
    archive = tmp_path / "empty.tar.gz"
    summary = create_backup(db_path, archive)
    assert summary["counts"]["tables"]["context_records"] == 0
    assert verify_archive(archive)["ok"] is True
    target = tmp_path / "target" / "continuity" / "continuity.db"
    restored = restore_backup(archive, target)
    assert restored["counts"]["tables"]["context_records"] == 0
    assert ContinuityStore(target).list_records() == []


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="requires Linux /proc")
def test_restore_refuses_target_open_by_another_process(tmp_path: Path) -> None:
    _, archive = _backup_seeded(tmp_path)
    target = tmp_path / "target" / "continuity" / "continuity.db"
    target.parent.mkdir(parents=True)
    target.touch()
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import sys, time; f = open(sys.argv[1], 'rb'); "
                "print('ready', flush=True); time.sleep(60)"
            ),
            str(target),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "ready"
        with pytest.raises(BackupError, match="open by another process"):
            restore_backup(archive, target)
        assert target.stat().st_size == 0
        summary = restore_backup(archive, target, force=True)
        assert any("--force" in warning for warning in summary["warnings"])
        assert len(ContinuityStore(target).list_records()) == 2
    finally:
        holder.terminate()
        holder.wait(timeout=10)


def test_verify_rejects_tampered_manifest_checksum(tmp_path: Path) -> None:
    _, archive = _backup_seeded(tmp_path)
    _rewrite_archive(
        archive,
        manifest_mutator=lambda manifest: manifest["database"].__setitem__("sha256", "0" * 64),
    )
    with pytest.raises(BackupError, match="sha256 mismatch"):
        verify_archive(archive)
    with pytest.raises(BackupError, match="sha256 mismatch"):
        restore_backup(archive, tmp_path / "target" / "continuity.db")


def test_verify_rejects_manifest_count_mismatch(tmp_path: Path) -> None:
    _, archive = _backup_seeded(tmp_path)
    _rewrite_archive(
        archive,
        manifest_mutator=lambda manifest: manifest["counts"]["tables"].__setitem__(
            "context_records", 99
        ),
    )
    with pytest.raises(BackupError, match="count mismatch"):
        verify_archive(archive)


def test_verify_rejects_unexpected_members_and_links(tmp_path: Path) -> None:
    _, archive = _backup_seeded(tmp_path)
    _rewrite_archive(archive, extra_member=("../escape.txt", b"nope"))
    with pytest.raises(BackupError, match="unexpected archive member"):
        verify_archive(archive)

    archive.unlink()
    _, archive = _backup_seeded(tmp_path)
    _rewrite_archive(archive, replace_db_with_link="/etc/passwd")
    with pytest.raises(BackupError, match="unsupported archive member type"):
        verify_archive(archive)


def test_restore_refuses_newer_schema_unless_forced(tmp_path: Path) -> None:
    _, archive = _backup_seeded(tmp_path)
    _rewrite_archive(
        archive,
        manifest_mutator=lambda manifest: manifest["database"].__setitem__(
            "schema_version", SCHEMA_VERSION + 1
        ),
    )
    target = tmp_path / "new" / "continuity" / "continuity.db"
    with pytest.raises(BackupError, match="backup uses continuity schema"):
        restore_backup(archive, target)
    assert not target.exists()
    summary = restore_backup(archive, target, force=True)
    assert summary["schema"] == {
        "backup": SCHEMA_VERSION + 1,
        "current": SCHEMA_VERSION,
        "migrated": True,
    }
    assert len(ContinuityStore(target).list_records()) == 2


def test_backup_rejects_database_without_continuity_tables(tmp_path: Path) -> None:
    bogus = tmp_path / "other.db"
    conn = sqlite3.connect(bogus)
    conn.execute("CREATE TABLE unrelated (id INTEGER)")
    conn.commit()
    conn.close()
    with pytest.raises(BackupError, match="does not contain continuity tables"):
        create_backup(bogus, tmp_path / "out.tar.gz")
    with pytest.raises(BackupError, match="not found"):
        create_backup(tmp_path / "missing.db", tmp_path / "out.tar.gz")


def test_extract_memory_config_block_returns_only_memory_section() -> None:
    text = (
        "model:\n"
        "  default: x\n"
        "\n"
        "memory:\n"
        "  provider: continuity\n"
        "  continuity:\n"
        "    max_records: 5\n"
        "    vector:\n"
        "      enabled: true\n"
        "\n"
        "skills:\n"
        "  auto_load: []\n"
    )
    block = extract_memory_config_block(text)
    assert block is not None
    assert block.startswith("memory:\n")
    assert "provider: continuity" in block
    assert "max_records: 5" in block
    assert "model:" not in block
    assert "skills:" not in block
    assert "auto_load" not in block
    assert extract_memory_config_block("model:\n  default: x\n") is None
    assert extract_memory_config_block("memory: {}\n") == "memory: {}\n"


def test_backup_cli_human_and_json_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "hermes"
    db_path = home / "continuity" / "continuity.db"
    _seed_store(db_path)
    assert backup_main(["--hermes-home", str(home)]) == 0
    output = capsys.readouterr().out
    assert "Continuity backup created (verified)" in output
    assert "records: 2 total (2 active)" in output
    assert "no memory: config block found" in output
    archive_line = next(line for line in output.splitlines() if line.strip().startswith("archive:"))
    archive = Path(archive_line.split("archive:", 1)[1].strip())
    assert archive.is_file()
    assert (
        backup_main(["--hermes-home", str(home), "-o", str(tmp_path / "second.tar.gz"), "--json"])
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["verified"] is True
    assert payload["counts"]["tables"]["context_records"] == 2
    assert payload["archive"].endswith("second.tar.gz")


def test_restore_cli_prints_summary_and_optional_config(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    home = tmp_path / "hermes"
    db_path = home / "continuity" / "continuity.db"
    _seed_store(db_path)
    config_path = home / "config.yaml"
    config_path.write_text(
        "memory:\n  provider: continuity\n  continuity:\n    max_records: 5\n",
        encoding="utf-8",
    )
    archive = tmp_path / "memory.tar.gz"
    create_backup(db_path, archive, config_path=config_path, hermes_home=home)
    new_home = tmp_path / "new-hermes"
    target = new_home / "continuity" / "continuity.db"
    assert restore_main([str(archive), "--hermes-home", str(new_home), "--show-config"]) == 0
    output = capsys.readouterr().out
    assert "Continuity memory restored" in output
    assert "records: 2 total (2 active)" in output
    assert "--- archived memory: config block ---" in output
    assert "provider: continuity" in output
    assert target.is_file()
    assert restore_main([str(archive), "--hermes-home", str(new_home), "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["restored_to"] == str(target.resolve())
    assert payload["pre_restore_backup"] is not None
    assert payload["config_member"] == CONFIG_MEMBER
    assert "config_text" not in payload


def test_restore_cli_dry_run_verifies_without_writing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, archive = _backup_seeded(tmp_path)
    new_home = tmp_path / "new-hermes"
    target = new_home / "continuity" / "continuity.db"
    assert restore_main([str(archive), "--hermes-home", str(new_home), "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "archive is valid" in output
    assert "records: 2 total (2 active)" in output
    assert not target.exists()
    assert restore_main([str(archive), "--hermes-home", str(new_home), "--dry-run", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["target"] == str(target)
    assert payload["manifest"]["format_version"] == ARCHIVE_FORMAT_VERSION
    assert not target.exists()


@pytest.mark.parametrize(
    ("script_name", "expected"),
    [
        ("backup.py", "Back up the continuity memory database"),
        ("restore.py", "Restore a continuity memory backup"),
    ],
)
def test_wrapper_scripts_show_help_outside_repo(
    tmp_path: Path, script_name: str, expected: str
) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = ""
    result = subprocess.run(
        [sys.executable, "-S", str(ROOT / "scripts" / script_name), "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert expected in result.stdout


def test_module_execution_dispatches_subcommands(tmp_path: Path) -> None:
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(ROOT)
    backup_help = subprocess.run(
        [sys.executable, "-m", "continuity.backup", "backup", "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert backup_help.returncode == 0, backup_help.stderr
    assert "--output" in backup_help.stdout
    restore_help = subprocess.run(
        [sys.executable, "-m", "continuity.backup", "restore", "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert restore_help.returncode == 0, restore_help.stderr
    assert "--dry-run" in restore_help.stdout
    root_help = subprocess.run(
        [sys.executable, "-m", "continuity.backup", "--help"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert root_help.returncode == 0, root_help.stderr
    assert "continuity-restore" in root_help.stdout
    unknown = subprocess.run(
        [sys.executable, "-m", "continuity.backup", "bogus"],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert unknown.returncode == 2
    assert "unknown command" in unknown.stderr
