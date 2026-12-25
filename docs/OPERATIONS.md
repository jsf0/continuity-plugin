# Operations guide

This guide covers day-to-day operation after the plugin is installed.

## Runtime locations

Plugin code:

```text
${HERMES_HOME:-$HOME/.hermes}/plugins/continuity/
```

Runtime data:

```text
${HERMES_HOME:-$HOME/.hermes}/continuity/continuity.db
```

The database is local SQLite. The plugin does not encrypt it.

## Inspect provider status

Use:

```text
continuity_status
```

Useful fields include:

- `initialized` — whether Hermes initialized the provider.
- `record_count` — number of stored records.
- `db_path` — SQLite path in use.
- `current_project_display_name` — detected project scope.
- `vector_enabled`, `vector_available`, `vector_error`, `vector_count`, `records_missing_vectors`.
- `reranker_enabled`, `reranker_available`, `reranker_error`.
- `retrieval_gates` — live effective gate settings.
- `pinned_system_prompt_enabled` and pinned memory settings.
- `dream_enabled` and `dream_last_run_at`.

## Add explicit memory

Use `continuity_add` for structured records. Keep summaries compact and durable.

Example shape:

```json
{
  "kind": "decision",
  "title": "Demo dashboard API framework",
  "summary": "The demo-dashboard project should use FastAPI for its small Python API.",
  "scope_project": "demo-dashboard",
  "tags": ["demo-dashboard", "api"],
  "entities": ["FastAPI"],
  "confidence": 0.9,
  "importance": 0.7
}
```

Do not store secrets, credentials, regulated data, or raw logs.

## Search memory manually

Use:

```text
continuity_search(query="what API framework should demo-dashboard use?", limit=5)
```

Manual search answers “is a matching record in the store?” It does not prove the provider would inject that record for every turn.

## Debug automatic retrieval

Use:

```text
continuity_debug_retrieval(query="the exact user wording", limit=5)
```

Debug retrieval explains:

- first-stage candidates;
- scores and score components;
- selected records;
- rejected candidates and rejection reasons;
- graph activation behavior;
- stale/lifecycle filtering;
- tuning advice for relevant gates.

Use this before changing tuning settings.

## Hydrate corpus-backed records

If a record cites source corpus segments, use:

```text
continuity_hydrate(id="record_id")
```

Hydration returns the continuity record plus source text snippets when available. Use it before quoting or relying on detailed source claims.

## Archive, restore, and delete

Prefer archiving over deleting for ordinary stale records:

```text
continuity_archive(id="record_id", reason="superseded by newer project state")
continuity_restore(id="record_id")
```

Hard delete only when the record is clearly wrong, sensitive, or should not exist:

```text
continuity_delete(id="record_id")
```

Normal retrieval excludes archived, retracted, and expired records by default.

## Stale-memory maintenance

Start with a dry run:

```text
continuity_prune_stale(dry_run=true)
```

If the candidates look safe, archive rather than delete:

```text
continuity_prune_stale(dry_run=false, mode="archive")
```

The provider also exposes a maintenance cycle:

```text
continuity_dream(mode="report")
```

Safer modes:

- `report` — inspect only.
- `archive-safe` — archive only explicit expiry or supersession evidence.
- `archive-all-candidates` — also archive age and heuristic candidates; use with care.

## Vector maintenance

If you enable vector retrieval after records already exist, reindex:

```text
continuity_reindex_vectors
```

Then inspect:

```text
continuity_status
```

Look for:

```json
{
  "vector_enabled": true,
  "vector_available": true,
  "records_missing_vectors": 0
}
```

If vectors are unavailable, confirm the configured backend and optional dependencies.

## Quality warnings

Use:

```text
continuity_quality_report
```

This reports quality warnings such as weak summaries, questionable metadata, or records that may need review. Quality reports are advisory; inspect before mutating records.

## Tag enrichment

Explicit `continuity_add` records receive tag guidance from the main model at
write time. Existing, mirrored, or extracted records can receive LLM-assigned
retrieval tags through an opt-in batch pass:

```bash
# From a development checkout:
uv run continuity-enrich-tags --limit 25 --batch-size 25

# Without uv:
python scripts/enrich-tags.py --limit 25 --batch-size 25

# Preview only / target specific records / process all pending:
uv run continuity-enrich-tags --limit 10 --dry-run
uv run continuity-enrich-tags --ids RECORD_ID --dry-run
uv run continuity-enrich-tags --limit 0 --batch-size 40
```

The pass selects active records without `quality.tag_enrichment` provenance,
newest-first, sends bounded batches to the configured main chat model
(`model.provider` / `providers.<provider>` in Hermes config, or `--endpoint`,
`--model`, `--key-env`), and stores accepted tags plus provenance under
`quality.tag_enrichment`. Suggestions are normalized, capped at three per
record, and rejected when they duplicate existing tags or are generic/reserved/
unsafe. Tags whose projected share of active records would exceed 20% are
dropped (`--no-frequency-guard` disables this; `--max-tag-document-fraction`
changes the threshold; the guard skips corpora under 20 records). Already
enriched records are skipped unless `--include-enriched` is passed.

The provider remains LLM-free and never sends records during normal retrieval.
After applying tags, run `continuity_reindex_vectors` (or restart Hermes) so
vectors reflect changed embedding text.

## Backup

Create one portable, verified archive of the entire continuity memory store:

```bash
# From a development checkout:
uv run continuity-backup

# Without uv:
python scripts/backup.py

# Without a checkout, from the installed plugin:
PYTHONPATH="${HERMES_HOME:-$HOME/.hermes}/plugins" python3 -m continuity.backup backup
```

The default output is
`${HERMES_HOME:-$HOME/.hermes}/backups/continuity/continuity-backup-<UTC>.tar.gz`.
Pass `-o PATH` to choose an archive file (`*.tar.gz`) or a directory. Other
options: `--db PATH` for a non-default database, `--hermes-home DIR`, and
`--json` for machine-readable output.

The archive contains:

- `continuity.db` — a transactionally consistent snapshot taken with SQLite's
  online backup API, so it is safe to run while Hermes is active. It includes
  records, vectors, FTS indexes, association edges, skill links, corpus
  documents/segments, retrieval events, session observations, and provider
  state.
- `manifest.json` — archive format version, plugin and schema versions,
  creation time, source host, database SHA-256/size, table counts, and vector
  model inventory.
- `config.memory.yaml` — the verbatim top-level `memory:` block from
  `${HERMES_HOME:-$HOME/.hermes}/config.yaml` when present. Other config
  sections (including API keys) are never copied.

Before the archive is accepted it is re-read and verified: member allowlist,
database SHA-256 and size, SQLite `integrity_check`, manifest count
comparison, foreign-key check, and FTS5 integrity check. The archive and
database snapshot are written with mode `0600`. An existing output file is
never overwritten — pick another path or remove it first.

## Restore

Restore on a new Hermes install to carry over the previous memory:

1. Install the continuity plugin (`./scripts/install.sh` from a plugin checkout,
   or copy the plugin directory into
   `${HERMES_HOME:-$HOME/.hermes}/plugins/continuity/`), but do not start a
   Hermes session yet.
2. Copy the archive to the new machine.
3. Verify it without writing anything.

   From a plugin checkout:

   ```bash
   uv run continuity-restore /path/to/continuity-backup-<UTC>.tar.gz --dry-run
   ```

   Without a checkout, from the installed plugin:

   ```bash
   PYTHONPATH="${HERMES_HOME:-$HOME/.hermes}/plugins" \
     python3 -m continuity.backup restore /path/to/continuity-backup-<UTC>.tar.gz --dry-run
   ```

4. Restore it into the new install.

   From a plugin checkout:

   ```bash
   uv run continuity-restore /path/to/continuity-backup-<UTC>.tar.gz
   ```

   Without a checkout, from the installed plugin:

   ```bash
   PYTHONPATH="${HERMES_HOME:-$HOME/.hermes}/plugins" \
     python3 -m continuity.backup restore /path/to/continuity-backup-<UTC>.tar.gz
   ```

   Without `uv` in a checkout, use `python scripts/restore.py ...` with the same
   arguments. Use `--hermes-home DIR` or `--db PATH` for non-default locations.

5. Start a new Hermes session and call `continuity_status`; expect
   `record_count` to match the restored count and `records_missing_vectors` to
   be `0` when the embedding model is configured. If the new install uses a
   different embedding model, the plugin re-embeds records on first
   initialization; archived vectors remain keyed by their original model.

Restore behavior:

- before touching an existing database, it is snapshotted to
  `continuity.db.pre-restore-<UTC>` in the same directory (mode `0600`);
- the restored file is staged next to the target, `fsync`ed, and atomically
  renamed into place; stale `-journal`/`-wal`/`-shm` sidecars are removed;
- older backup schemas are migrated immediately; a backup from a newer schema
  than the plugin supports is refused unless `--force` is passed;
- an in-place restore is refused if another process holds the target database
  open (the PIDs are shown) unless `--force` is passed; stop Hermes before
  restoring in place;
- after restoring, SQLite integrity, table counts, and FTS checks run again.

`--show-config` prints the archived `memory:` block so you can merge the
original retrieval/vector settings into the new install's `config.yaml`.
Restore never edits `config.yaml` itself.

Both commands exit `0` on success and `1` on any verification or restore error,
and accept `--json` for scripted use.

## Wipe all continuity data

Warning: this removes stored continuity memory.

```bash
rm -rf "${HERMES_HOME:-$HOME/.hermes}/continuity"
```

This does not uninstall the plugin code.

## Upgrade plugin code

From the repository root:

```bash
git pull
./scripts/install.sh
```

Then restart Hermes or start a new session.

The installer copies code only. It does not edit your Hermes config and does not remove the runtime database.

## Roll back plugin code

Check out a previous commit or tag and reinstall:

```bash
git checkout <previous-tag-or-commit>
./scripts/install.sh
```

Restart Hermes or start a new session.

Keep database backups before rolling across schema changes.

## Suggested maintenance cadence

For normal local use:

- occasionally run `continuity_status` to confirm provider/vector health;
- use `continuity_debug_retrieval` when a memory surprises you;
- run `continuity_prune_stale(dry_run=true)` before large cleanup;
- archive stale records before deleting them;
- back up the database with `continuity-backup` before upgrades or bulk imports;
- keep real memory databases out of public repositories.
