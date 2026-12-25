#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_HOME="$(mktemp -d)"
trap 'rm -rf "$TMP_HOME"' EXIT

export HERMES_HOME="$TMP_HOME"
export TERMINAL_CWD="$ROOT_DIR"

cat > "$TMP_HOME/config.yaml" <<'YAML'
memory:
  provider: continuity
  continuity:
    vector:
      enabled: true
      backend: sqlite-hash
YAML

"$ROOT_DIR/scripts/install.sh" >/dev/null

if [[ -z "${HERMES_AGENT_HOME:-}" ]]; then
  if [[ -d "$HOME/.hermes/hermes-agent" ]]; then
    HERMES_AGENT_HOME="$HOME/.hermes/hermes-agent"
  else
    echo "A real Hermes checkout is required for the installed-plugin smoke test." >&2
    exit 1
  fi
fi
export HERMES_AGENT_HOME

PY=""
for candidate in "$HERMES_AGENT_HOME/venv/bin/python" "$HERMES_AGENT_HOME/.venv/bin/python"; do
  if [[ -x "$candidate" ]]; then
    PY="$candidate"
    break
  fi
done
if [[ -z "$PY" ]]; then
  echo "No Hermes Python environment found under $HERMES_AGENT_HOME (looked for venv/ and .venv/)." >&2
  echo "Run 'uv sync' in the Hermes checkout or point HERMES_AGENT_HOME at a Hermes install." >&2
  exit 1
fi

"$PY" - <<'PY'
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(os.environ["TERMINAL_CWD"])
HERMES_HOME = Path(os.environ["HERMES_HOME"]).resolve()
hermes_agent = Path(os.environ["HERMES_AGENT_HOME"])
sys.path.insert(0, str(hermes_agent))
from plugins.memory import load_memory_provider

provider = load_memory_provider("continuity")
assert provider is not None, "Hermes could not load the installed continuity plugin"
module = sys.modules.get(type(provider).__module__)
module_file = Path(getattr(module, "__file__", "")).resolve()
assert HERMES_HOME in module_file.parents, module_file

provider.initialize("phase8-smoke", hermes_home=str(HERMES_HOME), cwd=str(ROOT))

add = json.loads(
    provider.handle_tool_call(
        "continuity_add",
        {
            "id": "r_phase8_smoke",
            "kind": "lesson_learned",
            "title": "Phase 8 smoke check",
            "summary": "patch lint can falsely report Rust 2015 async errors; verify with cargo check.",
            "scope_project": ROOT.name,
            "tags": ["openbsd", "rust", "lint"],
            "skill_links": [
                {
                    "skill_name": "devops/openbsd-rust-dev-loop",
                    "reason": "Relevant for OpenBSD Rust verification.",
                    "confidence": 0.95,
                    "source": "explicit_user",
                }
            ],
        },
    )
)
assert add["success"] is True, add
assert add["skill_links"][0]["skill_name"] == "devops/openbsd-rust-dev-loop", add

search = json.loads(
    provider.handle_tool_call(
        "continuity_search",
        {"query": "patch lint rust cargo check", "scope_project": ROOT.name, "limit": 3},
    )
)
assert search["success"] is True, search
assert search["results"][0]["id"] == "r_phase8_smoke", search
assert search["results"][0]["skill_links"][0]["skill_name"] == "devops/openbsd-rust-dev-loop", search

get = json.loads(provider.handle_tool_call("continuity_get", {"id": "r_phase8_smoke"}))
assert get["success"] is True, get
assert get["record"]["id"] == "r_phase8_smoke", get

prefetch = provider.prefetch("patch lint rust cargo check", scope_project=ROOT.name)
assert "Related skills: devops/openbsd-rust-dev-loop" in prefetch, prefetch

provider.on_memory_write("add", "memory", f"{ROOT.name} gotcha: delegate_task subagent can hang.")
mirrored = json.loads(
    provider.handle_tool_call(
        "continuity_search",
        {"query": "worker stuck", "limit": 3},
    )
)
assert mirrored["success"] is True, mirrored
assert any(result["id"].startswith("mirror_memory_") for result in mirrored["results"]), mirrored

status = json.loads(provider.handle_tool_call("continuity_status", {}))
assert status["phase"] == "phase-9-continuity-exclusive", status
assert status["record_count"] >= 2, status
assert status["vector_available"] is True, status

delete = json.loads(provider.handle_tool_call("continuity_delete", {"id": "r_phase8_smoke"}))
assert delete["success"] is True, delete
missing = json.loads(provider.handle_tool_call("continuity_get", {"id": "r_phase8_smoke"}))
assert missing["success"] is False, missing
PY

if command -v uv >/dev/null 2>&1; then
  rm -rf "$ROOT_DIR/dist"
  (cd "$ROOT_DIR" && uv build >/dev/null)
  "$PY" - <<'PY'
from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

root = Path(__import__("os").environ["TERMINAL_CWD"])
wheels = sorted((root / "dist").glob("*.whl"))
assert wheels, "uv build did not create a wheel"
with ZipFile(wheels[-1]) as wheel:
    names = set(wheel.namelist())
assert "continuity/plugin.yaml" in names, "wheel missing continuity/plugin.yaml"
assert "continuity/py.typed" in names, "wheel missing continuity/py.typed"
PY
fi

echo "smoke test ok"
