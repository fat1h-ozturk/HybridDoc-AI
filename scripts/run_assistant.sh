#!/usr/bin/env bash
set -euo pipefail
assistant_root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$assistant_root"
assistant_mode="local"
assistant_args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --cloud)
            assistant_mode="cloud"
            shift
            ;;
        --)
            assistant_args+=("$@")
            break
            ;;
        *)
            assistant_args+=("$1")
            shift
            ;;
    esac
done
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
assistant_ollama_pid=''
trap 'if [[ -n "$assistant_ollama_pid" ]]; then kill "$assistant_ollama_pid" 2>/dev/null || true; fi' EXIT
if [[ "$assistant_mode" != "cloud" ]]; then
    mkdir -p .cache/assistant
    export OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 OLLAMA_NUM_PARALLEL=1 OLLAMA_MAX_LOADED_MODELS=1
    if ! curl --fail --silent --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null; then
        assistant_ollama="$(command -v ollama || true)"
        if [[ -x .cache/ollama/bin/ollama ]]; then
            assistant_ollama="$assistant_root/.cache/ollama/bin/ollama"
            export OLLAMA_MODELS="$assistant_root/.cache/ollama/models"
        fi
        if [[ -z "$assistant_ollama" ]]; then
            echo 'Ollama bulunamadı. README içindeki yerel model kurulumunu izleyin.' >&2
            exit 1
        fi
        "$assistant_ollama" serve >>.cache/assistant/ollama.log 2>&1 &
        assistant_ollama_pid=$!
        for assistant_attempt in {1..50}; do
            if curl --fail --silent --max-time 1 http://127.0.0.1:11434/api/tags >/dev/null; then break; fi
            sleep .1
        done
        curl --fail --silent --max-time 2 http://127.0.0.1:11434/api/tags >/dev/null
    fi
fi
"${ASSISTANT_PYTHON:-.venv/bin/python}" -m streamlit run apps/assistant.py --server.address 127.0.0.1 --server.maxUploadSize 20 \
    --browser.gatherUsageStats false --client.toolbarMode minimal --server.headless true ${assistant_args[@]+"${assistant_args[@]}"}
