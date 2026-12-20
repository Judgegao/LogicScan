#!/usr/bin/env sh

set -eu

usage() {
  cat <<'EOF'
Usage:
  sh tools/run_four_steps.sh --chain <chain> --address <address> [options]

Required arguments:
  --chain <chain>        Chain name, for example mainnet
  --address <address>    Contract address

Optional arguments:
  --chain-id <id>        Explicit chain_id override
  --category <name>      Business category passed to extract-source / retrieve-functions
  --top-k <n>            top-k for retrieve-functions, default: 5
  --repo-root <path>     Repository root, inferred from this script by default
  --python <bin>         Python interpreter, default: .venv/bin/python when available
  -h, --help             Show this help message

Example:
  sh tools/run_four_steps.sh \
    --chain mainnet \
    --address 0x7f3fe9d492a9a60aebb06d82cba23c6f32cad10b
EOF
}

CHAIN=""
ADDRESS=""
CHAIN_ID=""
CATEGORY=""
TOP_K="5"
REPO_ROOT=""
PYTHON_BIN=""

while [ "$#" -gt 0 ]; do
  case "$1" in
    --chain)
      CHAIN="$2"
      shift 2
      ;;
    --address)
      ADDRESS="$2"
      shift 2
      ;;
    --chain-id)
      CHAIN_ID="$2"
      shift 2
      ;;
    --category)
      CATEGORY="$2"
      shift 2
      ;;
    --top-k)
      TOP_K="$2"
      shift 2
      ;;
    --repo-root)
      REPO_ROOT="$2"
      shift 2
      ;;
    --python)
      PYTHON_BIN="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [ -z "$CHAIN" ] || [ -z "$ADDRESS" ]; then
  echo "Error: --chain and --address are required" >&2
  usage >&2
  exit 1
fi

if [ -z "$REPO_ROOT" ]; then
  SCRIPT_DIR=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
  REPO_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)
fi

if [ -z "$PYTHON_BIN" ]; then
  if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
  else
    PYTHON_BIN="python3"
  fi
fi

EXTRACT_PATH="$REPO_ROOT/debug_runs/extract_source/$CHAIN/$ADDRESS.json"
DESCRIBE_PATH="$REPO_ROOT/debug_runs/describe_functions/${ADDRESS}__descriptions.json"
RETRIEVE_PATH="$REPO_ROOT/debug_runs/retrieve_functions/${ADDRESS}__descriptions__retrieval_results.json"

run_cmd() {
  echo
  echo "==> $*"
  "$@"
}

set -- "$PYTHON_BIN" "$REPO_ROOT/logicscan.py" --repo-root "$REPO_ROOT" \
  extract-source --chain "$CHAIN" --address "$ADDRESS"
if [ -n "$CHAIN_ID" ]; then
  set -- "$@" --chain-id "$CHAIN_ID"
fi
if [ -n "$CATEGORY" ]; then
  set -- "$@" --category "$CATEGORY"
fi
run_cmd "$@"

run_cmd "$PYTHON_BIN" "$REPO_ROOT/logicscan.py" --repo-root "$REPO_ROOT" \
  describe-functions --input "$EXTRACT_PATH"

set -- "$PYTHON_BIN" "$REPO_ROOT/logicscan.py" --repo-root "$REPO_ROOT" \
  retrieve-functions --input "$DESCRIBE_PATH" --top-k "$TOP_K"
if [ -n "$CATEGORY" ]; then
  set -- "$@" --category "$CATEGORY"
fi
run_cmd "$@"

run_cmd "$PYTHON_BIN" "$REPO_ROOT/logicscan.py" --repo-root "$REPO_ROOT" \
  audit-functions --input "$RETRIEVE_PATH" --descriptions "$DESCRIBE_PATH"

echo
echo "Done."
echo "extract_json=$EXTRACT_PATH"
echo "describe_json=$DESCRIBE_PATH"
echo "retrieve_json=$RETRIEVE_PATH"
echo "reports_dir=$REPO_ROOT/reports/$CHAIN/$ADDRESS"
