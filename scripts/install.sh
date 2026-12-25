#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage: scripts/install.sh [--dry-run] [--print-config PROFILE]

Installs the continuity memory plugin into:
  ${HERMES_HOME:-$HOME/.hermes}/plugins/continuity

Options:
  --dry-run              Print what would be installed without writing files.
  --print-config PROFILE Print an example configuration to stdout and exit.
                         PROFILE is one of: conservative, realistic.
  -h, --help             Show this help.
USAGE
}

DRY_RUN=0
PRINT_CONFIG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --print-config)
      if [[ $# -lt 2 ]]; then
        echo "Missing profile for --print-config" >&2
        usage >&2
        exit 2
      fi
      PRINT_CONFIG="$2"
      shift 2
      ;;
    --print-config=*)
      PRINT_CONFIG="${1#*=}"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
TARGET_DIR="$HERMES_HOME/plugins/continuity"

if [[ -n "$PRINT_CONFIG" ]]; then
  case "$PRINT_CONFIG" in
    conservative) CONFIG_EXAMPLE="$SOURCE_DIR/examples/config/conservative.yaml" ;;
    realistic) CONFIG_EXAMPLE="$SOURCE_DIR/examples/config/realistic.yaml" ;;
    *)
      echo "Unknown configuration profile: $PRINT_CONFIG (expected conservative or realistic)" >&2
      exit 2
      ;;
  esac
  cat "$CONFIG_EXAMPLE"
  exit 0
fi

cat <<MSG
Hermes Continuity Memory install
  source: $SOURCE_DIR/continuity
  target: $TARGET_DIR
MSG

if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "Dry run only; no files written."
  exit 0
fi

mkdir -p "$(dirname "$TARGET_DIR")"
rm -rf "$TARGET_DIR"
mkdir -p "$TARGET_DIR"
cp -R "$SOURCE_DIR/continuity/"* "$TARGET_DIR/"

cat <<MSG

Installed Hermes Continuity Memory plugin to:
  $TARGET_DIR

Configuration examples (merge the memory: block into
$HERMES_HOME/config.yaml):
  conservative (no extra dependencies): $SOURCE_DIR/examples/config/conservative.yaml
  realistic (embeddings + reranker):    $SOURCE_DIR/examples/config/realistic.yaml

Print one to stdout with:

    scripts/install.sh --print-config conservative

Enable it with Hermes config and plugin flag:

memory:
  provider: continuity

and:

    hermes plugins enable continuity

Both switches are required and independent; without the plugin enable,
Hermes doctor may still report the provider as active while continuity
tools never appear.

Then restart Hermes or start a new session.
MSG
