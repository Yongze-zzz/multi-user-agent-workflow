#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

result_root="${1:-results/cpu-gpu-scheduling-baseline-20261129/e2e-paired}"
repeat_count="${2:-1}"
workload="${YIGRAPH_PAIRED_WORKLOAD:-results/continuous-multi-user-v12b-local-20261129/workload.json}"
gpu_uuid="${YIGRAPH_SHARED_GPU_UUID:-GPU-3f8ac26d-3ebf-faff-17b4-08cd766a4764}"
ollama_port="${YIGRAPH_PAIRED_OLLAMA_PORT:-11439}"

mkdir -p "$result_root/runs"

run_one() {
    local repeat="$1"
    local users="$2"
    local requests_per_client="$3"
    local run_id="combined-r${repeat}-N${users}"
    local output_dir="$result_root/runs/$run_id"
    if [[ -e "$output_dir" ]]; then
        echo "Refusing to overwrite existing run: $output_dir" >&2
        return 2
    fi
    taskset -c 0-31 .venv/bin/python scripts/run_continuous_multi_user.py \
        --output-dir "$output_dir" \
        --run-id "$run_id" \
        --workload "$workload" \
        --users "$users" \
        --measurement-seconds 1 \
        --validation-requests-per-client "$requests_per_client" \
        --request-timeout 900 \
        --tracking-timeout 900 \
        --cpu-budget 32 \
        --cpu-workers 1 \
        --threads 32 \
        --gpu-workers 2 \
        --llm-max-concurrency 2 \
        --dag-concurrency 2 \
        --native-mode auto \
        --hetero-scheduler agentic \
        --gust \
        --graph-physical-gpu "$gpu_uuid" \
        --llm-physical-gpu "$gpu_uuid" \
        --graph-vram-budget-gb 10 \
        --top-k 10 \
        --betweenness-k 512 \
        --model qwen3:4b \
        --ollama-port "$ollama_port" \
        --ollama-context-window 32768 \
        --no-ollama-thinking \
        --final-answer-num-predict 384 \
        --amlsim-scale-factor 100 \
        --amlsim-degree-multiplier 2 \
        --sample-interval 0.5 \
        --gpu-index 0 \
        --networkx-transport inprocess \
        --graph-snapshot-dir "$result_root/graph-snapshot" \
        --seed 42
}

for repeat in $(seq 1 "$repeat_count"); do
    # N=1 traverses eight complete three-turn sessions, providing one exclusive
    # reference for every request used by the N=2/4/8 runs.
    run_one "$repeat" 1 24
    run_one "$repeat" 2 3
    run_one "$repeat" 4 3
    run_one "$repeat" 8 3
done

.venv/bin/python scripts/analyze_paired_scheduler_baseline.py --root "$result_root"
