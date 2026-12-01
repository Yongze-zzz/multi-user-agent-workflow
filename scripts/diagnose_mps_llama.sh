#!/usr/bin/env bash
set -euo pipefail

diag_root="${1:-/tmp/yigraph-mps-llama-direct}"
gpu_uuid="GPU-3f8ac26d-3ebf-faff-17b4-08cd766a4764"
model_path="/home/hdd/yongze/yigraph-workspace/ollama-v12/models/blobs/sha256-3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f"
pipe_dir="${diag_root}/pipe"
log_dir="${diag_root}/mps-log"
mkdir -p "${pipe_dir}" "${log_dir}"

pids=()
cleanup() {
  for pid in "${pids[@]:-}"; do
    if kill -0 "${pid}" 2>/dev/null; then
      kill -TERM -- "-${pid}" 2>/dev/null || true
    fi
  done
  for pid in "${pids[@]:-}"; do
    wait "${pid}" 2>/dev/null || true
  done
  CUDA_VISIBLE_DEVICES="${gpu_uuid}" \
    CUDA_MPS_PIPE_DIRECTORY="${pipe_dir}" \
    CUDA_MPS_LOG_DIRECTORY="${log_dir}" \
    nvidia-cuda-mps-control <<<"quit" >/dev/null 2>&1 || true
}
trap cleanup EXIT

CUDA_VISIBLE_DEVICES="${gpu_uuid}" \
  CUDA_MPS_PIPE_DIRECTORY="${pipe_dir}" \
  CUDA_MPS_LOG_DIRECTORY="${log_dir}" \
  nvidia-cuda-mps-control -d

for group in 0 1; do
  port=$((46100 + group))
  if [[ "${group}" == 0 ]]; then
    cpus="0-7"
  else
    cpus="8-15"
  fi
  CUDA_VISIBLE_DEVICES="${gpu_uuid}" \
    CUDA_MPS_PIPE_DIRECTORY="${pipe_dir}" \
    CUDA_MPS_LOG_DIRECTORY="${log_dir}" \
    CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=25 \
    CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING=1 \
    taskset -c "${cpus}" setsid /usr/local/lib/ollama/llama-server \
      --model "${model_path}" --port "${port}" --host 127.0.0.1 \
      --no-webui --offline -c 8192 -np 1 --flash-attn on \
      -b 1024 -ub 1024 -ngl 999 --no-log-prefix --no-log-timestamps \
      >"${diag_root}/server-${group}.log" 2>&1 &
  pid=$!
  pids+=("${pid}")
  for _ in $(seq 1 180); do
    if curl -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      break
    fi
    if ! kill -0 "${pid}" 2>/dev/null; then
      echo "server ${group} exited before ready" >&2
      exit 1
    fi
    sleep 1
  done
  curl -fsS "http://127.0.0.1:${port}/health" >/dev/null
done

for group in 0 1; do
  port=$((46100 + group))
  curl -fsS --max-time 120 \
    -H 'Content-Type: application/json' \
    -d '{"prompt":"Reply READY.","n_predict":4,"temperature":0}' \
    "http://127.0.0.1:${port}/completion" \
    >"${diag_root}/completion-${group}.json" &
done
wait

for group in 0 1; do
  grep -E 'offloaded [0-9]+/[0-9]+ layers|CUDA[0-9]+ KV buffer|no usable GPU' \
    "${diag_root}/server-${group}.log" || true
  printf 'completion-%s: ' "${group}"
  sed -n '1p' "${diag_root}/completion-${group}.json"
done
