# Example configurations

Copy-pasteable `memory:` blocks for Hermes config
(`${HERMES_HOME:-$HOME/.hermes}/config.yaml`).

- `conservative.yaml` — dependency-free starter. Uses SQLite FTS plus local
  hashed vectors with `association_graph` and Tier 0 pinned records enabled;
  neural embeddings and reranking are off, so no model downloads or extra
  packages are required.
- `realistic.yaml` — the configuration used by a live CPU-only deployment with
  400+ records. Enables `sentence-transformers` embeddings
  (`mixedbread-ai/mxbai-embed-large-v1`) and reranking
  (`mixedbread-ai/mxbai-rerank-base-v2`, `min_score: 0.15`). This requires
  `sentence-transformers` and `torch` in the Python environment that runs
  Hermes.

Both snippets contain only the `memory:` section. For an existing config, merge
that block rather than overwriting the file; other sections (models, providers,
API keys) stay untouched. For a fresh config you can copy one directly:

```bash
cp examples/config/conservative.yaml ~/.hermes/config.yaml
```

The installer can also print either example to stdout:

```bash
./scripts/install.sh --print-config conservative
./scripts/install.sh --print-config realistic
```

After updating config, enable the plugin and restart Hermes (or start a new
session):

```bash
hermes plugins enable continuity
```

Verify with `continuity_status`; for the realistic example a healthy install
reports `vector_available: true` and `reranker_available: true`.
