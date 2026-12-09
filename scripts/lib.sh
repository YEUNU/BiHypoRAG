#!/bin/bash

# Shared shell helpers for BiHypoRAG runner scripts.

load_dotenv_if_present() {
    local script_dir="${1:-$(pwd)}"
    if [ -f "${script_dir}/.env" ]; then
        set -a
        # shellcheck disable=SC1091
        . "${script_dir}/.env"
        set +a
    fi
}

resolve_python() {
    local script_dir="${1:-$(pwd)}"
    if [ -n "${PYTHON_BIN:-}" ] && [ -x "${PYTHON_BIN}" ]; then
        echo "${PYTHON_BIN}"; return 0
    fi
    if [ -x "${script_dir}/.venv/bin/python" ]; then
        echo "${script_dir}/.venv/bin/python"; return 0
    fi
    if command -v python3 >/dev/null 2>&1; then command -v python3; return 0; fi
    if command -v python  >/dev/null 2>&1; then command -v python;  return 0; fi
    echo "ERROR: no Python interpreter found. Create the env first:" >&2
    echo "  uv venv --python 3.12 .venv && VIRTUAL_ENV=.venv uv pip install -e ." >&2
    return 1
}
