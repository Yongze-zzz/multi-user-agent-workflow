#!/usr/bin/env bash
set -Eeuo pipefail

# Run the complete four-whole-GPU Figure 1 suite inside one Neu Box allocation.
# Neu Box owns resource admission; this script additionally verifies that the
# task actually sees four idle, homogeneous GPUs before starting paper runs.

PROJECT_ROOT="/home/hdd/yongze/YiGraph"
RESULT_ROOT="${1:-$PROJECT_ROOT/results/grouped-figure1-four-gpu-instruct-20261201}"
MODEL="qwen3:4b-instruct-2507-q4_K_M"
MODELS="/home/hdd/yongze/yigraph-workspace/ollama-v12/models"
PYTHON="$PROJECT_ROOT/.venv/bin/python"

cd "$PROJECT_ROOT"
mkdir -p "$RESULT_ROOT"

mapfile -t GPU_ROWS < <(
  nvidia-smi \
    --query-gpu=uuid,name,memory.total,driver_version \
    --format=csv,noheader,nounits
)
if [[ "${#GPU_ROWS[@]}" -ne 4 ]]; then
  echo "expected exactly four Neu Box-assigned GPUs, saw ${#GPU_ROWS[@]}" >&2
  printf '%s\n' "${GPU_ROWS[@]}" >&2
  exit 2
fi

mapfile -t GPU_UUIDS < <(
  nvidia-smi --query-gpu=uuid --format=csv,noheader,nounits | sed 's/[[:space:]]//g'
)
GPU_UUID_CSV="$(IFS=,; echo "${GPU_UUIDS[*]}")"

if nvidia-smi \
  --query-compute-apps=gpu_uuid,pid,process_name \
  --format=csv,noheader,nounits | grep -q '[^[:space:]]'; then
  echo "assigned GPUs already have compute clients before YiGraph startup" >&2
  nvidia-smi
  exit 3
fi

MODEL_MANIFEST="$MODELS/manifests/registry.ollama.ai/library/qwen3/4b-instruct-2507-q4_K_M"
if [[ ! -f "$MODEL_MANIFEST" ]]; then
  echo "missing frozen model manifest: $MODEL_MANIFEST" >&2
  exit 4
fi

{
  date --iso-8601=seconds
  printf 'result_root=%s\n' "$RESULT_ROOT"
  printf 'model=%s\n' "$MODEL"
  printf 'model_manifest_sha256='
  sha256sum "$MODEL_MANIFEST" | awk '{print $1}'
  printf 'gpu_uuid_csv=%s\n' "$GPU_UUID_CSV"
  printf '%s\n' "${GPU_ROWS[@]}"
  lscpu
} > "$RESULT_ROOT/neubox_preflight.txt"

COMMON_ARGS=(
  --resource-mode whole-gpu
  --gpu-uuids "$GPU_UUID_CSV"
  --root "$RESULT_ROOT"
  --model "$MODEL"
  --models "$MODELS"
  --context-window 8192
  --planner-num-predict 768
  --history-num-predict 768
  --final-answer-num-predict 512
)

export NO_PROXY="127.0.0.1,localhost"
unset ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy

"$PYTHON" scripts/run_grouped_figure1.py \
  "${COMMON_ARGS[@]}" \
  --stage smoke --smoke-users 4 --smoke-requests 3 \
  --smoke-strategy static --smoke-placement cg

"$PYTHON" scripts/run_grouped_figure1.py \
  "${COMMON_ARGS[@]}" \
  --stage precheck --users 1,2,4

"$PYTHON" scripts/run_grouped_figure1.py \
  "${COMMON_ARGS[@]}" \
  --stage formal --users 1,2,4 --repeats 3

MPLCONFIGDIR="/tmp/yigraph-fig1-four-gpu-matplotlib-$$" \
  "$PYTHON" scripts/analyze_grouped_figure1.py --root "$RESULT_ROOT"

date --iso-8601=seconds > "$RESULT_ROOT/neubox_suite_completed.txt"
