#!/usr/bin/env bash
set -euo pipefail

gpu_uuid="${YIGRAPH_SHARED_GPU_UUID:-GPU-3f8ac26d-3ebf-faff-17b4-08cd766a4764}"
port="${YIGRAPH_PAIRED_OLLAMA_PORT:-11439}"
models="${YIGRAPH_OLLAMA_MODELS:-/home/hdd/yongze/yigraph-workspace/ollama-v12/models}"
tmux_socket="yigraph-sched"
session="ollama-shared"

if tmux -L "$tmux_socket" has-session -t "$session" 2>/dev/null; then
    echo "tmux session $session already exists on socket $tmux_socket" >&2
    exit 2
fi

# CPU 0-31 are frozen for graph work.  The Ollama host-side scheduler and all
# future llama-server children inherit physical cores 32-39.
tmux -L "$tmux_socket" new-session -d -s "$session" \
    taskset -c 32-39 env \
    CUDA_VISIBLE_DEVICES="$gpu_uuid" \
    OLLAMA_VULKAN=false \
    OLLAMA_LLM_LIBRARY=cuda_v12 \
    OLLAMA_HOST="127.0.0.1:$port" \
    OLLAMA_MODELS="$models" \
    OLLAMA_NUM_PARALLEL=2 \
    OLLAMA_MAX_LOADED_MODELS=1 \
    OLLAMA_KEEP_ALIVE=-1 \
    OLLAMA_FLASH_ATTENTION=1 \
    /usr/local/bin/ollama serve

echo "Started $session on GPU $gpu_uuid, port $port, host CPUs 32-39"
