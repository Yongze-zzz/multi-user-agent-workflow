#!/usr/bin/env bash
# Run the validated BankC homogeneous/heterogeneous CPU-GPU scalability suite.
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${YIGRAPH_PYTHON:-${REPO_DIR}/.venv/bin/python}"
WORKSPACE_DIR="${YIGRAPH_HOME:-${REPO_DIR}/../yigraph-workspace}"
MODE="all"
USERS_CSV="1,2,4,8"
REPETITIONS=1
PYG_DEVICE="cuda:0"
CUDA_SELECTION="${CUDA_VISIBLE_DEVICES:-}"
OUTPUT_DIR=""
MONITOR_INTERVAL="1"
SKIP_PREFLIGHT=0
DRY_RUN=0

HOMOGENEOUS_REQUESTS_PER_USER=1
HETEROGENEOUS_REQUESTS_PER_USER=3
BETWEENNESS_K=128
GNN_EPOCHS=10
GNN_HIDDEN_CHANNELS=32
GNN_LAYERS=2
FINAL_ANSWER_TOKENS=384
HOMOGENEOUS_TIMEOUT=600
HETEROGENEOUS_TIMEOUT=900

usage() {
  printf '%s\n' \
    'Usage: bash scripts/run_bankc_scalability_suite.sh [options]' \
    '' \
    'Options:' \
    '  --mode MODE               all, homogeneous, or heterogeneous (default: all)' \
    '  --users CSV               Concurrency levels (default: 1,2,4,8)' \
    '  --repetitions N           Repetitions per scale (default: 1)' \
    '  --pyg-device DEVICE       Logical PyTorch device (default: cuda:0)' \
    '  --cuda-visible-devices S  Physical GPU selector(s), for example 1 or 1,2' \
    '  --workspace DIR           YiGraph runtime workspace' \
    '  --python PATH             Benchmark Python (default: REPO/.venv/bin/python)' \
    '  --output-dir DIR          Exact suite output directory' \
    '  --monitor-interval SEC    Resource sample interval (default: 1)' \
    '  --skip-preflight          Skip fail-fast environment validation' \
    '  --dry-run                 Print commands without running benchmarks' \
    '  -h, --help                Show this help' \
    '' \
    'Workload tuning:' \
    '  --betweenness-k N         Sampled CPU betweenness k (default: 128)' \
    '  --gnn-epochs N            GCN/GAT epochs (default: 10)' \
    '  --gnn-hidden N            GCN/GAT hidden channels (default: 32)' \
    '  --gnn-layers N            GCN/GAT layers (default: 2)' \
    '  --final-answer-tokens N   Ollama final report token cap (default: 384)' \
    '  --homogeneous-timeout S   Per-request timeout (default: 600)' \
    '  --heterogeneous-timeout S Per-request timeout (default: 900)'
}

while (($#)); do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --users) USERS_CSV="$2"; shift 2 ;;
    --repetitions) REPETITIONS="$2"; shift 2 ;;
    --pyg-device) PYG_DEVICE="$2"; shift 2 ;;
    --cuda-visible-devices) CUDA_SELECTION="$2"; shift 2 ;;
    --workspace) WORKSPACE_DIR="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --monitor-interval) MONITOR_INTERVAL="$2"; shift 2 ;;
    --skip-preflight) SKIP_PREFLIGHT=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    --betweenness-k) BETWEENNESS_K="$2"; shift 2 ;;
    --gnn-epochs) GNN_EPOCHS="$2"; shift 2 ;;
    --gnn-hidden) GNN_HIDDEN_CHANNELS="$2"; shift 2 ;;
    --gnn-layers) GNN_LAYERS="$2"; shift 2 ;;
    --final-answer-tokens) FINAL_ANSWER_TOKENS="$2"; shift 2 ;;
    --homogeneous-timeout) HOMOGENEOUS_TIMEOUT="$2"; shift 2 ;;
    --heterogeneous-timeout) HETEROGENEOUS_TIMEOUT="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *)
      printf 'ERROR: unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ "${MODE}" != "all" && "${MODE}" != "homogeneous" && "${MODE}" != "heterogeneous" ]]; then
  printf 'ERROR: --mode must be all, homogeneous, or heterogeneous\n' >&2
  exit 2
fi
if [[ ! -x "${PYTHON_BIN}" ]]; then
  printf 'ERROR: benchmark Python is not executable: %s\n' "${PYTHON_BIN}" >&2
  exit 1
fi

IFS=',' read -r -a USER_LEVELS <<< "${USERS_CSV}"
if ((${#USER_LEVELS[@]} == 0)); then
  printf 'ERROR: --users cannot be empty\n' >&2
  exit 2
fi
for value in "${USER_LEVELS[@]}"; do
  if [[ ! "${value}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'ERROR: invalid positive user count: %s\n' "${value}" >&2
    exit 2
  fi
done
for value in \
  "${REPETITIONS}" "${BETWEENNESS_K}" "${GNN_EPOCHS}" \
  "${GNN_HIDDEN_CHANNELS}" "${GNN_LAYERS}" "${FINAL_ANSWER_TOKENS}"; do
  if [[ ! "${value}" =~ ^[1-9][0-9]*$ ]]; then
    printf 'ERROR: expected a positive integer, got: %s\n' "${value}" >&2
    exit 2
  fi
done
for value in "${MONITOR_INTERVAL}" "${HOMOGENEOUS_TIMEOUT}" "${HETEROGENEOUS_TIMEOUT}"; do
  if [[ ! "${value}" =~ ^[0-9]+([.][0-9]+)?$ || "${value}" =~ ^0+([.]0+)?$ ]]; then
    printf 'ERROR: expected a positive number, got: %s\n' "${value}" >&2
    exit 2
  fi
done

if [[ -z "${OUTPUT_DIR}" ]]; then
  OUTPUT_DIR="${REPO_DIR}/results/bankc-scalability-$(date +%Y%m%d-%H%M%S)"
fi
if [[ -e "${OUTPUT_DIR}" ]]; then
  printf 'ERROR: refusing to reuse output directory: %s\n' "${OUTPUT_DIR}" >&2
  exit 1
fi
mkdir -p "${OUTPUT_DIR}"

export YIGRAPH_HOME="${WORKSPACE_DIR}"
export LLAMA_INDEX_CACHE_DIR="${LLAMA_INDEX_CACHE_DIR:-${WORKSPACE_DIR}/cache/llama_index}"
export NLTK_DATA="${NLTK_DATA:-${WORKSPACE_DIR}/cache/nltk}"
export HF_HOME="${HF_HOME:-${WORKSPACE_DIR}/cache/huggingface}"
export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
if [[ -n "${CUDA_SELECTION}" ]]; then
  export CUDA_VISIBLE_DEVICES="${CUDA_SELECTION}"
fi

SUITE_LOG="${OUTPUT_DIR}/suite.log"
STATUS_FILE="${OUTPUT_DIR}/suite-status.tsv"
printf 'workload\texit_code\tmonitor_exit_code\toutput_dir\n' > "${STATUS_FILE}"
exec > >(tee -a "${SUITE_LOG}") 2>&1

printf 'SUITE_OUTPUT_DIR=%s\n' "${OUTPUT_DIR}"
printf 'REPOSITORY=%s\nWORKSPACE=%s\nPYTHON=%s\n' \
  "${REPO_DIR}" "${WORKSPACE_DIR}" "${PYTHON_BIN}"
printf 'MODE=%s USERS=%s REPETITIONS=%s PYG_DEVICE=%s CUDA_VISIBLE_DEVICES=%s\n' \
  "${MODE}" "${USERS_CSV}" "${REPETITIONS}" "${PYG_DEVICE}" \
  "${CUDA_SELECTION:-<unset>}"

{
  date --iso-8601=seconds
  uname -a
  command -v lscpu >/dev/null 2>&1 && lscpu
  command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi
} > "${OUTPUT_DIR}/machine.txt" 2>&1 || true
"${PYTHON_BIN}" -m pip freeze > "${OUTPUT_DIR}/pip-freeze.txt"
git -C "${REPO_DIR}" rev-parse HEAD > "${OUTPUT_DIR}/git-head.txt" 2>&1 || true
git -C "${REPO_DIR}" status --short -- aag scripts tests docs \
  > "${OUTPUT_DIR}/git-status.txt" 2>&1 || true

if ((SKIP_PREFLIGHT == 0 && DRY_RUN == 0)); then
  "${PYTHON_BIN}" "${REPO_DIR}/scripts/check_bankc_benchmark_env.py" \
    --repo "${REPO_DIR}" \
    --workspace "${WORKSPACE_DIR}" \
    --pyg-device "${PYG_DEVICE}" \
    --preload-ollama \
    --json-output "${OUTPUT_DIR}/preflight.json" \
    | tee "${OUTPUT_DIR}/preflight.log"
fi

ACTIVE_BENCHMARK_PID=""
ACTIVE_MONITOR_PID=""
terminate_children() {
  local child_pid
  for child_pid in "${ACTIVE_MONITOR_PID}" "${ACTIVE_BENCHMARK_PID}"; do
    if [[ -n "${child_pid}" ]] && kill -0 "${child_pid}" 2>/dev/null; then
      kill -TERM "${child_pid}" 2>/dev/null || true
    fi
  done
}
trap terminate_children EXIT
trap 'terminate_children; exit 130' INT TERM

write_command() {
  local destination="$1"
  shift
  printf '%q ' "$@" > "${destination}"
  printf '\n' >> "${destination}"
}

run_one() {
  local label="$1"
  shift
  local run_dir="${OUTPUT_DIR}/${label}"
  local launcher_log="${run_dir}/launcher.log"
  local monitor_log="${run_dir}/resource-monitor.log"
  local benchmark_exit=0
  local monitor_exit=0
  local summarize_exit=0
  local -a command=("$@")

  mkdir -p "${run_dir}/resources"
  write_command "${run_dir}/command.sh" "${command[@]}"
  printf '\n[%s] command: ' "${label}"
  printf '%q ' "${command[@]}"
  printf '\n[%s] output: %s\n' "${label}" "${run_dir}"

  if ((DRY_RUN)); then
    printf '%s\t0\t0\t%s\n' "${label}" "${run_dir}" >> "${STATUS_FILE}"
    return 0
  fi

  "${command[@]}" > "${launcher_log}" 2>&1 &
  ACTIVE_BENCHMARK_PID=$!
  printf '[%s] benchmark PID=%s\n' "${label}" "${ACTIVE_BENCHMARK_PID}"

  "${PYTHON_BIN}" "${REPO_DIR}/scripts/monitor_benchmark_resources.py" \
    --output-dir "${run_dir}/resources" \
    --prefix resources \
    --interval "${MONITOR_INTERVAL}" \
    --root-pid "${ACTIVE_BENCHMARK_PID}" \
    --stop-when-root-exits \
    > "${monitor_log}" 2>&1 &
  ACTIVE_MONITOR_PID=$!
  printf '[%s] resource monitor PID=%s\n' "${label}" "${ACTIVE_MONITOR_PID}"

  set +e
  wait "${ACTIVE_BENCHMARK_PID}"
  benchmark_exit=$?
  ACTIVE_BENCHMARK_PID=""
  wait "${ACTIVE_MONITOR_PID}"
  monitor_exit=$?
  ACTIVE_MONITOR_PID=""
  set -e

  if [[ -f "${run_dir}/execution.log" ]]; then
    set +e
    "${PYTHON_BIN}" "${REPO_DIR}/scripts/summarize_stage_traces.py" \
      --execution-log "${run_dir}/execution.log" \
      --output-dir "${run_dir}/stage-summary" \
      >> "${run_dir}/summarize.log" 2>&1
    summarize_exit=$?
    set -e
  fi
  if [[ -f "${run_dir}/summary.csv" && \
        -f "${run_dir}/stage-summary/request_stage_summary.csv" ]]; then
    set +e
    "${PYTHON_BIN}" "${REPO_DIR}/scripts/summarize_scaling_results.py" \
      --benchmark-summary "${run_dir}/summary.csv" \
      --request-summary "${run_dir}/stage-summary/request_stage_summary.csv" \
      --output-dir "${run_dir}/scale-summary" \
      >> "${run_dir}/summarize.log" 2>&1
    summarize_exit=$((summarize_exit || $?))
    set -e
  fi

  printf '%s\t%s\t%s\t%s\n' \
    "${label}" "${benchmark_exit}" "${monitor_exit}" "${run_dir}" \
    >> "${STATUS_FILE}"
  printf '[%s] exit=%s monitor_exit=%s summarize_exit=%s\n' \
    "${label}" "${benchmark_exit}" "${monitor_exit}" "${summarize_exit}"

  if ((benchmark_exit != 0)); then
    printf '[%s] failure tail (%s):\n' "${label}" "${launcher_log}" >&2
    tail -n 80 "${launcher_log}" >&2 || true
  fi
  ((benchmark_exit == 0 && monitor_exit == 0 && summarize_exit == 0))
}

USER_ARGUMENTS=(--users "${USER_LEVELS[@]}")
OVERALL_EXIT=0

if [[ "${MODE}" == "all" || "${MODE}" == "homogeneous" ]]; then
  HOMOGENEOUS_DIR="${OUTPUT_DIR}/homogeneous"
  HOMOGENEOUS_COMMAND=(
    "${PYTHON_BIN}" "${REPO_DIR}/scripts/run_homogeneous_workloads.py"
    "${USER_ARGUMENTS[@]}"
    --workloads hybrid_betweenness_gat_dag
    --requests-per-user "${HOMOGENEOUS_REQUESTS_PER_USER}"
    --repetitions "${REPETITIONS}"
    --dataset AMLSimBankC
    --execution shared
    --reuse-engine-across-scales
    --pyg-device "${PYG_DEVICE}"
    --heavy-betweenness-k "${BETWEENNESS_K}"
    --heavy-gat-epochs "${GNN_EPOCHS}"
    --heavy-gat-hidden-channels "${GNN_HIDDEN_CHANNELS}"
    --heavy-gat-layers "${GNN_LAYERS}"
    --llm-final-answer-num-predict "${FINAL_ANSWER_TOKENS}"
    --timeout "${HOMOGENEOUS_TIMEOUT}"
    --output-dir "${HOMOGENEOUS_DIR}"
  )
  run_one homogeneous "${HOMOGENEOUS_COMMAND[@]}" || OVERALL_EXIT=1
fi

if [[ "${MODE}" == "all" || "${MODE}" == "heterogeneous" ]]; then
  HETEROGENEOUS_DIR="${OUTPUT_DIR}/heterogeneous"
  HETEROGENEOUS_COMMAND=(
    "${PYTHON_BIN}" "${REPO_DIR}/scripts/run_fixed_mixed_workload.py"
    --profile bankc-heavy-cpu-gpu-dag
    "${USER_ARGUMENTS[@]}"
    --requests-per-user "${HETEROGENEOUS_REQUESTS_PER_USER}"
    --repetitions "${REPETITIONS}"
    --dataset AMLSimBankC
    --execution shared
    --reuse-engine-across-scales
    --pyg-device "${PYG_DEVICE}"
    --heavy-betweenness-k "${BETWEENNESS_K}"
    --heavy-gnn-epochs "${GNN_EPOCHS}"
    --heavy-gnn-hidden-channels "${GNN_HIDDEN_CHANNELS}"
    --heavy-gnn-layers "${GNN_LAYERS}"
    --llm-final-answer-num-predict "${FINAL_ANSWER_TOKENS}"
    --timeout "${HETEROGENEOUS_TIMEOUT}"
    --output-dir "${HETEROGENEOUS_DIR}"
  )
  run_one heterogeneous "${HETEROGENEOUS_COMMAND[@]}" || OVERALL_EXIT=1
fi

printf '\nSUITE_STATUS_FILE=%s\n' "${STATUS_FILE}"
printf 'SUITE_LOG=%s\n' "${SUITE_LOG}"
if ((OVERALL_EXIT == 0)); then
  printf 'SUITE_STATUS=completed\n'
else
  printf 'SUITE_STATUS=failed (completed artifacts were preserved)\n' >&2
fi
exit "${OVERALL_EXIT}"
