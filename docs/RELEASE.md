# Release checklist

Use this checklist before tagging a public release.

## 1. Verify working tree

```bash
git status --short
```

Expected: no unrelated changes.

## 2. Run local gate

```bash
uv sync --dev
uv run ruff format --check .
uv run ruff check .
uv run pytest tests/ -q
python -m compileall continuity tests scripts
./scripts/demo-retrieval.sh --quiet
python scripts/demo-small-model-context.py
./scripts/smoke-test.sh
uv build
```

## 3. Verify GitHub Actions CI

The repository includes `.github/workflows/ci.yml`, which runs the same release gate on Python 3.11 and 3.12 for pushes, pull requests, and manual dispatches. A second job checks out Hermes Agent, installs its runtime into a `.venv` with `uv sync --locked --python 3.14 --no-dev`, and runs the real installed-plugin smoke test.

Before making a public release, confirm the workflow has one green run on the default branch. After the first green run, configure branch protection to require CI before merging or tagging public release work.

## 4. Inspect package contents

```bash
python -m zipfile -l dist/*.whl | sort
```

Confirm these files are present:

```text
continuity/plugin.yaml
continuity/py.typed
continuity/__init__.py
continuity/retrieval.py
continuity/store.py
continuity/backup.py
```

Also verify wheel metadata reports the intended version and contains:

```text
[hermes_agent.memory_providers]
continuity = continuity:register
```

Verify console scripts include the tag-enrichment and backup/restore CLIs:

```text
continuity-enrich-tags = continuity.tag_enrichment:main
continuity-backup = continuity.backup:backup_main
continuity-restore = continuity.backup:restore_main
```

## 5. Run isolated install smoke

The repository smoke test creates a temporary `HERMES_HOME`, installs the plugin through the real Hermes loader, initializes it using native `memory.continuity` configuration, exercises add/search/prefetch/delete, verifies memory mirroring and skill links, and checks wheel metadata when `uv` is available. Set `HERMES_AGENT_HOME` to a real Hermes checkout when it is not in the default `$HOME/.hermes/hermes-agent` location; the script uses that checkout's `venv/` or `.venv/` interpreter and fails clearly if neither exists.

```bash
./scripts/smoke-test.sh
```

Expected output ends with:

```text
smoke test ok
```

## 6. Review docs

Confirm these are current:

- `README.md`
- `CHANGELOG.md`
- `docs/INSTALL.md`
- `docs/ARCHITECTURE.md`
- `docs/REPO_MAP.md`
- `docs/CONFIGURATION.md`
- `docs/TUNING.md`
- `docs/DEMO.md`
- `docs/OPERATIONS.md`
- `docs/PRIVACY.md`
- `docs/CORPUS_INGESTION.md`
- `docs/TROUBLESHOOTING.md`
- `docs/SPEC.md`
- `CONTRIBUTING.md`
- `SECURITY.md`

Confirm helper scripts are documented and safe:

- `scripts/install.sh`
- `scripts/uninstall.sh`
- `scripts/enrich-tags.py`
- `scripts/backup.py`
- `scripts/restore.py`

## 7. Bump version if needed

Update version in:

```text
pyproject.toml
plugin.yaml
continuity/plugin.yaml
uv.lock
tests/test_release_review.py
tests/test_backup_restore.py
CHANGELOG.md
```

Use the next semantic version (for example `0.6.0`), then run `uv lock` so
`uv.lock` records the new project version. The CI wheel check derives its
expected version from `pyproject.toml` and verifies both plugin manifests and
the wheel METADATA agree.

## 8. Clean build artifacts

```bash
rm -rf dist build *.egg-info
uv build
```

Do not commit build artifacts.

## 9. Prepare GitHub repository

Before making the repo public, confirm:

- repository description is set;
- topics include `hermes-agent`, `memory`, `sqlite`, `rag`, and `llm-agent`;
- Issues are enabled;
- Actions are enabled;
- default branch is `main`;
- branch protection requires CI after the first green run;
- no local runtime DBs, caches, secrets, `.venv`, or `dist/` artifacts are tracked.

## 10. Tag release

Only push after deciding the GitHub remote and repository are correct.

```bash
git tag vX.Y.Z
git push origin main --tags
```

## 11. GitHub release notes

Suggested draft:

```markdown
## Summary

Release X.Y.Z of Hermes Continuity Memory: a local-first structured memory provider for Hermes Agent.

## Features

- SQLite/FTS continuity store
- budgeted prefetch
- inspection/debug tools
- session marker extraction
- project capsules
- optional vector retrieval and reranking
- association graph for implicit context rescue
- built-in memory mirroring
- skill links
- stale-memory lifecycle
- review-first corpus ingestion with explicit import

## Limitations
- corpus ingestion is offline/review-first; no automatic background indexing
- no broad LLM summarization yet
- no multi-user ACLs
- retrieval quality is intentionally conservative and still tuning-sensitive
```
