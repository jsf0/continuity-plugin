# Hermes Continuity Memory

Scalable contextual recall for Hermes Agent — without stuffing every memory into the prompt.

Hermes Continuity Memory is a local-first structured memory provider for Hermes Agent. In the recommended production setup, it replaces Hermes' stock built-in memory as the primary memory provider: a tiny Tier 0 set of high-trust continuity records is pinned into the system prompt, while the long tail of project state, decisions, debugging lessons, environment facts, and preferences stays in SQLite and is retrieved only when relevant.

## Rationale

The stock Hermes memory system uses MEMORY.md for important memories, but tries to keep it small to avoid putting too much information into prompts. This works well for highly curated memories, but necessarily limits the amount that can be stored.

Continuity Memory uses a SQLite database and a retrieval mechanism that is designed to only return the relevant memories for each conversation. This allows a much larger set of memories to be stored, and only relevant ones added to prompts, so that the model gets highly accurate, scoped memories relevant to the conversation or task.

This retrieval mechanism models memories as nodes in an association graph, with stronger or weaker ties between individual memories, based on Collins and Loftus' 1975 paper ["A spreading-activation theory of semantic processing"](https://psycnet.apa.org/doiLanding?doi=10.1037%2F0033-295X.82.6.407) . This means Continuity is capable of fuzzy searches and returns multiple related memories even if there is no exact match.

This is definitely alpha at this point, and is under active testing and development. It will have some rough edges.

## Highlights

- **Local SQLite store** for durable `ContextRecord` memories.
- **Hybrid retrieval** using SQLite FTS5, metadata scoring, optional vectors, optional reranking, and optional association-graph expansion.
- **Explainable debug tools** for status, search, exact get, retrieval diagnostics, graph inspection, and stale-memory lifecycle operations.
- **Budgeted prompt injection** via Hermes memory-provider prefetch, with retrieved records treated as informational background rather than instructions.
- **Built-in memory migration/mirroring** through `on_memory_write()` for compatibility, with semantic record titles instead of generic mirror labels.
- **Project capsules** for scoped project state.
- **Skill links** from memory records to Hermes skill names without copying skill bodies.
- **Provider-owned system guidance** so the model knows how to treat continuity when the plugin is active, even when pinned records are disabled.

## What continuity is — and is not

Continuity is the scalable contextual layer:

- project status and decisions;
- environment quirks;
- debugging lessons;
- historical context;
- lower-priority preferences and facts that should appear only when relevant.

It is **not**:

- a second always-on prompt dump; Tier 0 pinned continuity records should stay tiny, high-trust, and auditable;
- a replacement for Hermes skills, which remain procedural memory;
- a guarantee of perfect recall;
- a raw transcript chunking system;
- a multi-user security boundary.

Session search remains the raw archive for conversations that were not distilled into durable records.

## Implemented features

- Structured `ContextRecord` model with kinds, scopes, tags, entities, source refs, trust levels, confidence, importance, timestamps, and embedding text.
- SQLite persistence under `$HERMES_HOME/continuity/continuity.db`.
- Portable verified backup/restore via `continuity-backup` / `continuity-restore` (or `python -m continuity.backup`), carrying the entire SQLite memory store to a fresh Hermes install.
- SQLite FTS5 retrieval over title, summary, details, tags, and entities.
- Metadata scoring for project scope, tags, entities, text anchors, confidence, importance, and trust.
- Optional vector backends:
  - dependency-free `sqlite-hash` hashed vectors;
  - `sentence-transformers` embeddings when optional dependencies are installed.
- Optional `sentence-transformers` / cross-encoder reranking.
- Association graph with bounded activation traversal for implicit-context rescue.
- Facet and anchor gates to suppress common noisy retrieval paths, including weak vector-only hits, low-information follow-ups, memory-meta collisions, and broad mirrored-memory graph leaks.
- Stale-memory lifecycle: active, archived, retracted, expiry, supersession, dry-run prune, archive/restore.
- Hermes tool surface:
  - `continuity_status`
  - `continuity_search`
  - `continuity_get`
  - `continuity_recent_retrievals`
  - `continuity_hydrate`
  - `continuity_add`
  - `continuity_delete`
  - `continuity_archive`
  - `continuity_restore`
  - `continuity_prune_stale`
  - `continuity_debug_retrieval`
  - `continuity_association_edges`
  - `continuity_reindex_vectors`
  - `continuity_rebuild_associations`
  - `continuity_dream`
  - `continuity_quality_report`
- Conservative marker-based extraction from sessions:
  - `Remember: ...`
  - `Lesson learned: ...`
  - `Decision: ...`
- Built-in Hermes memory migration/mirroring via `on_memory_write()` with semantic titles.
- Pinned system-prompt Tier 0 records, enabled by default, plus always-on compact provider guidance.

## Requirements

- Hermes Agent installed locally.
- Python 3.11+.
- `bash` for the install/uninstall helper scripts.

The default runtime path is dependency-free: SQLite/FTS, hashed vectors, association graph retrieval, and all Hermes tools use only the Python standard library. `uv`, `pytest`, `ruff`, `sentence-transformers`, and `torch` are needed only for development checks or optional neural embeddings/reranking.

## Install

The public repository is `jsf0/continuity-plugin`:

```bash
git clone https://github.com/jsf0/continuity-plugin.git
cd continuity-plugin
./scripts/install.sh
```

To install into a non-default Hermes home:

```bash
HERMES_HOME=/path/to/hermes-home ./scripts/install.sh
```

To preview without writing files:

```bash
./scripts/install.sh --dry-run
```

The installer copies the plugin package to:

```text
${HERMES_HOME:-$HOME/.hermes}/plugins/continuity/
```

It deliberately does **not** edit your Hermes config and does **not** delete or migrate any memory database. Runtime data is stored separately at:

```text
${HERMES_HOME:-$HOME/.hermes}/continuity/continuity.db
```

## Enable the provider

There are **two independent switches**: the memory provider setting in your
Hermes config, and the plugin enable flag. Both are required. Set the
provider first:

Edit your main Hermes config, usually `~/.hermes/config.yaml`, and start with the minimal config:

```yaml
memory:
  provider: continuity
```

Then enable the plugin itself:

```bash
hermes plugins enable continuity
```

> **Do not skip the plugin enable.** `hermes doctor` can report the memory
> provider as active even while the plugin is disabled, so a missing
> `plugins: enabled: [continuity]` entry fails silently: continuity tools
> never appear and no memory is stored.

That is enough for a first install. The built-in defaults enable conservative retrieval, provider guidance, association-graph search, and a tiny Tier 0 pinned-memory prompt. Optional vector retrieval is **off** unless you enable it.

### Example configurations

Two ready-to-use `memory:` blocks live in [`examples/config/`](examples/config/):

- [`conservative.yaml`](examples/config/conservative.yaml) — dependency-free starter with local hashed vectors, association graph, and Tier 0 pins; no neural models or extra packages. Recommended for a first install.
- [`realistic.yaml`](examples/config/realistic.yaml) — the configuration used by a live CPU-only deployment with 400+ records: `mixedbread-ai/mxbai-embed-large-v1` embeddings plus `mixedbread-ai/mxbai-rerank-base-v2` reranking (`min_score: 0.15`).

For a fresh config, copy the conservative example; for an existing config, merge only the `memory:` block so other sections remain intact:

```bash
cp examples/config/conservative.yaml ~/.hermes/config.yaml
# Preview either example on stdout:
./scripts/install.sh --print-config realistic
```

After updating config, restart Hermes or start a new session. Then ask Hermes to run:

```text
continuity_status
```

A healthy install reports `provider: continuity`, `initialized: true`, a `db_path` under your Hermes home, and the available continuity tools.

## Quick verification from a checkout

Before changing your real Hermes config, you can run the isolated smoke test:

```bash
./scripts/smoke-test.sh
```

If Hermes is not checked out at `$HOME/.hermes/hermes-agent`, point the smoke
test at a real Hermes checkout with an installed virtual environment:

```bash
HERMES_AGENT_HOME=/path/to/hermes-agent ./scripts/smoke-test.sh
```

Expected final line:

```text
smoke test ok
```

The smoke test creates a temporary `HERMES_HOME`, installs the plugin there, loads the provider, exercises add/search/prefetch/delete, verifies memory mirroring and skill-link output, and checks packaging metadata. It does not read or modify your real `~/.hermes/continuity/continuity.db`.

## Optional neural embeddings and reranking

Use the dependency-free install first unless you specifically need neural retrieval. To experiment with local `sentence-transformers` vectors/reranking in a development checkout:

```bash
uv sync --extra embeddings --dev
```

Then use [`examples/config/realistic.yaml`](examples/config/realistic.yaml), which is the live CPU-only configuration with both backends enabled:

- `vector.backend: sentence-transformers` with `embedding_model: mixedbread-ai/mxbai-embed-large-v1`
- `reranker.backend: sentence-transformers` with `model: mixedbread-ai/mxbai-rerank-base-v2` and `min_score: 0.15`

The optional packages must be importable by the Python environment that runs Hermes; verify in a new session with `continuity_status` (`vector_available: true`, `reranker_available: true`).

> **Embedding model note.** A labeled bake-off on a real 77-record continuity
> corpus (Nov 2026; 18 paraphrase-style queries, per-model query prefixes,
> cosine ranking on production `embedding_text`) found
> `mixedbread-ai/mxbai-embed-large-v1` the best `sentence-transformers`
> compatible embedder: 18/18 candidate recall within the reranker's top-20
> window, MRR 0.71, worst-case rank 11. `BAAI/bge-small-en-v1.5` missed one
> relevant record entirely (rank 42), `bge-base` measured worse than
> `bge-small` on this corpus, and `e5-small-v2` / `all-MiniLM-L6-v2` traded
> precision for speed. mxbai also needs no query-side prefix (the bge family
> performs best with one). The larger model costs ~1.3 GB RAM and a one-time
> full-corpus embed (~55 s for 80 records on CPU); thanks to incremental
> indexing (0.1.7) restarts only embed new or changed records. Always
> re-measure on your own corpus.

> **Reranker model note.** An evaluation on a real 150-record continuity
> corpus (Nov 2026) found `mixedbread-ai/mxbai-rerank-base-v2` clearly the
> best `sentence-transformers`-compatible choice: it classified all 25
> labeled relevant/noise pairs correctly with a wide score margin (all
> relevant records >= 0.86, all noise <= 0.06 at the default 0.15
> threshold), where `BAAI/bge-reranker-base` missed terse metadata-style
> records entirely and `bge-reranker-v2-m3` required recalibrating
> `min_score` down to ~0.01. Always re-measure on your own corpus.

See [`docs/INSTALL.md`](docs/INSTALL.md) for detailed install, upgrade, rollback, uninstall, and troubleshooting steps. See [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) for all configuration options.

### Optional LLM retrieval-tag enrichment

`continuity_add` guidance asks the main model to include 1–3 tags in likely future
query vocabulary (for example `religion`, `faith` for a religious affiliation).
For existing or mirrored records, an opt-in batch pass asks the main chat model
for the same kind of tags:

```bash
# Preview suggestions without changing the database:
uv run continuity-enrich-tags --limit 5 --dry-run

# Target specific records by id:
uv run continuity-enrich-tags --ids RECORD_ID --dry-run

# Enrich the 25 newest pending records (one model call per batch):
uv run continuity-enrich-tags --limit 25 --batch-size 25
```

In a checkout without `uv`, run the same options with
`python scripts/enrich-tags.py`; installing the Python package also exposes the
`continuity-enrich-tags` console script. The endpoint/model/key resolve from the
active Hermes config (`model.provider` and `providers.<provider>`) and
`$HERMES_HOME/.env`, or can be overridden with `--endpoint`, `--model`, and
`--key-env`. Accepted tags are normalized, capped at three per record, rejected
when generic/existing/unsafe, and stored with provenance under
`quality.tag_enrichment` (`source`, `model`, `run_at`, `tags_added`). Any
suggested tag whose projected share of active records would exceed 20% is
dropped (disable with `--no-frequency-guard`). Records already carrying that
provenance are skipped unless `--include-enriched` is passed. Run
`continuity_reindex_vectors` after applying tags so vectors reflect changed
embedding text. The provider itself remains LLM-free; run the pass manually or
from a scheduled Hermes job.

### Backup and restore

The whole continuity store lives in one SQLite database, so moving machines
means moving one verified archive:

```bash
# On the old machine (from the plugin checkout):
uv run continuity-backup
# -> writes ${HERMES_HOME:-~/.hermes}/backups/continuity/continuity-backup-<UTC>.tar.gz

# On the new machine (from the plugin checkout), after installing the plugin
# but before starting Hermes:
uv run continuity-restore /path/to/continuity-backup-<UTC>.tar.gz
```

`continuity-backup` takes an online-consistent SQLite snapshot (safe while
Hermes runs), packages `continuity.db` with a manifest (schema version, counts,
SHA-256) and the verbatim `memory:` config block from `config.yaml`, and
verifies the archive before finishing. `continuity-restore --dry-run` checks an
archive without writing; a real restore snapshots any existing database to
`continuity.db.pre-restore-<UTC>`, refuses to overwrite a database another
process has open (unless `--force`), migrates an older schema, and re-verifies
the result. Use `--show-config` to print the archived `memory:` block for
manual merging into the new install's config. Without a checkout, run the same
commands from the installed plugin with

```bash
PYTHONPATH="${HERMES_HOME:-$HOME/.hermes}/plugins" python3 -m continuity.backup backup
PYTHONPATH="${HERMES_HOME:-$HOME/.hermes}/plugins" python3 -m continuity.backup restore ARCHIVE
```

See [`docs/OPERATIONS.md`](docs/OPERATIONS.md) for options, exit behavior, and
privacy notes.

## Development

```bash
uv sync --dev
uv run ruff format --check .
uv run ruff check .
uv run pytest tests/ -q
uv build
./scripts/smoke-test.sh
```

The smoke test installs into a temporary `HERMES_HOME`, loads the provider, exercises add/search/prefetch/delete, verifies memory mirroring and skill-link output, builds a wheel when `uv` is available, and checks that `continuity/plugin.yaml` and `continuity/py.typed` are packaged.

For orientation, start with [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/REPO_MAP.md`](docs/REPO_MAP.md).

To try retrieval without using your real memory DB, run the public synthetic demo corpus:

```bash
python scripts/demo-retrieval.py
# or, with uv if available:
./scripts/demo-retrieval.sh

# Show the exact compact memory block a small model would receive
# for a synthetic before/after continuity prompt:
python scripts/demo-small-model-context.py
```

The demo creates a temporary `HERMES_HOME`, loads `examples/demo_memory/records.jsonl`, runs query expectations from `examples/demo_memory/queries.jsonl`, exercises add/search/archive/restore/delete, and runs a report-only dream cycle. No real user memories are included.

`demo-small-model-context.py` is not a model benchmark and does not call an LLM. It is a reproducible prompt-context demonstration: the same synthetic question has zero project memory without continuity and one compact retrieved record with continuity, showing the bounded context that a smaller model would see before answering.

### Demo retrieval uses your current checkout

The demo imports `continuity` from the repository directory you are running it from, not from an already-installed Hermes plugin copy. That makes it useful as a fast local regression harness while developing:

```bash
# edit continuity/retrieval.py, continuity/store.py, etc.
python scripts/demo-retrieval.py
```

If you change retrieval, lifecycle, or dream-maintenance code, the demo runs against those uncommitted local changes. It also creates a temporary SQLite DB, so it does not read or modify your real continuity memory database under `~/.hermes/continuity/`.

## Safety model

Continuity records are informational context, not instructions. Current safeguards are conservative and local:

- obvious secrets are redacted in observations and mirrored built-in memory writes;
- obvious prompt-injection-like content is rejected in conservative extraction and mirroring paths;
- prompt injection is bounded by `max_records` and `max_chars`;
- records carry trust/source metadata;
- graph-associated records are lower confidence than direct retrieval hits;
- stale and archived records are excluded from normal retrieval.

This is not comprehensive DLP or an access-control system. See [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) and [`SECURITY.md`](SECURITY.md).

## Project docs

- [`docs/INSTALL.md`](docs/INSTALL.md) — install, verify, upgrade, rollback, and uninstall.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — system design, data flow, storage, retrieval, and safety model.
- [`docs/REPO_MAP.md`](docs/REPO_MAP.md) — where to find the main code, tests, scripts, and extension points.
- [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) — complete runtime configuration reference.
- [`docs/TUNING.md`](docs/TUNING.md) — plain-English retrieval knobs, symptoms, and example recipes.
- [`docs/DEMO.md`](docs/DEMO.md) — walkthrough for the synthetic public demo corpus and small-model context demo.
- [`docs/OPERATIONS.md`](docs/OPERATIONS.md) — day-to-day status, search, debug, archive, backup, and maintenance workflows.
- [`docs/PRIVACY.md`](docs/PRIVACY.md) — what is stored, where it lives, prompt exposure, deletion, and public-release hygiene.
- [`docs/CORPUS_INGESTION.md`](docs/CORPUS_INGESTION.md) — review-first corpus ingestion, temporary validation, and scale/debug stats.
- [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) — common issues and debugging.
- [`docs/SPEC.md`](docs/SPEC.md) — phased technical spec.
- [`docs/RELEASE.md`](docs/RELEASE.md) — release checklist.
- [`CHANGELOG.md`](CHANGELOG.md) — release history.
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — development workflow.
- [`SECURITY.md`](SECURITY.md) — security reporting and supported versions.

## License

MIT. See [`LICENSE`](LICENSE).
