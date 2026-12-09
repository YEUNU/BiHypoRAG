#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

. "$SCRIPT_DIR/scripts/lib.sh"
load_dotenv_if_present "$SCRIPT_DIR"
PYTHON_BIN="$(resolve_python "$SCRIPT_DIR")" || exit 1

MODEL="bihypo"
LLM="local"
DATASET="data/musique/corpus"
CORPUS_TAG="default"
CLEAR_GRAPH=""
SKIP_CHECK="false"

while [ $# -gt 0 ]; do
    case $1 in
        --dataset) DATASET="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --llm) LLM="$2"; shift 2 ;;
        --corpus-tag) CORPUS_TAG="$2"; shift 2 ;;
        --clear-graph) CLEAR_GRAPH="--clear-graph"; shift 1 ;;
        --skip-server) SKIP_CHECK="true"; shift 1 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

if [ "$SKIP_CHECK" != "true" ]; then
    "$PYTHON_BIN" scripts/check_env.py
fi

"$PYTHON_BIN" main.py --mode index --dataset "$DATASET" --strategy "$MODEL" --model "$LLM" --corpus-tag "$CORPUS_TAG" $CLEAR_GRAPH
