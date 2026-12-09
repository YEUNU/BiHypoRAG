#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

. "$SCRIPT_DIR/scripts/lib.sh"
load_dotenv_if_present "$SCRIPT_DIR"
PYTHON_BIN="$(resolve_python "$SCRIPT_DIR")" || exit 1

QUERIES_FILE="data/musique/queries.json"
MODEL="bihypo"
LLM="local"
CORPUS_TAG="default"
OUTPUT_DIR=""
LIMIT=""
RUN_ALL=false

while [ $# -gt 0 ]; do
    case $1 in
        --queries) QUERIES_FILE="$2"; shift 2 ;;
        --model) MODEL="$2"; shift 2 ;;
        --llm) LLM="$2"; shift 2 ;;
        --corpus-tag) CORPUS_TAG="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="--output-dir $2"; shift 2 ;;
        --limit) LIMIT="--limit $2"; shift 2 ;;
        --all) RUN_ALL=true; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

"$PYTHON_BIN" scripts/check_env.py

if [ "$RUN_ALL" = true ]; then
    "$PYTHON_BIN" main.py --mode benchmark_all --queries-file "$QUERIES_FILE" --model "$LLM" --corpus-tag "$CORPUS_TAG" $OUTPUT_DIR $LIMIT
else
    "$PYTHON_BIN" main.py --mode benchmark --queries-file "$QUERIES_FILE" --strategy "$MODEL" --model "$LLM" --corpus-tag "$CORPUS_TAG" $OUTPUT_DIR $LIMIT
fi
