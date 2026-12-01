#!/usr/bin/env bash
set -euo pipefail

# The audit talks only to the frozen local Ollama endpoint.  In managed shells
# an inherited SOCKS proxy makes httpx require the optional socksio package at
# import time, before a run can create any samples.  Remove proxy routing here
# so resumed runs use the same direct loopback path as the original runs.
unset ALL_PROXY all_proxy HTTP_PROXY http_proxy HTTPS_PROXY https_proxy
export NO_PROXY="127.0.0.1,localhost"

project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"

result_root="${1:-results/cpu-gpu-scheduling-audit-20261129}"
stage="${2:-all}"
repeat_count="${3:-3}"
workload="${YIGRAPH_AUDIT_WORKLOAD:-results/continuous-multi-user-v12b-local-20261129/workload.json}"
snapshot="${YIGRAPH_AUDIT_SNAPSHOT:-results/cpu-gpu-scheduling-baseline-20261129/e2e-paired-v9/graph-snapshot}"
gpu_uuid="${YIGRAPH_SHARED_GPU_UUID:-GPU-3f8ac26d-3ebf-faff-17b4-08cd766a4764}"
ollama_port="${YIGRAPH_AUDIT_OLLAMA_PORT:-11439}"

if [[ "$stage" != "static" && "$stage" != "ablation" && "$stage" != "all" ]]; then
    echo "stage must be static, ablation, or all" >&2
    exit 2
fi
if [[ ! -f "$workload" ]]; then
    echo "missing workload: $workload" >&2
    exit 2
fi
if [[ ! -f "$snapshot/manifest.json" ]]; then
    echo "missing graph snapshot: $snapshot" >&2
    exit 2
fi

mkdir -p "$result_root/runs" "$result_root/console"

run_one() {
    local repeat="$1"
    local users="$2"
    local configuration="$3"
    local pagerank_device="$4"
    local betweenness_device="$5"
    local hetero_scheduler="$6"
    local gust="$7"
    local requests_per_client
    if [[ "$users" == "1" ]]; then
        requests_per_client=12
    else
        requests_per_client=3
    fi

    local run_id="${configuration}-r${repeat}-N${users}"
    local output_dir="$result_root/runs/$run_id"
    local console_log="$result_root/console/$run_id.log"
    if [[ -f "$output_dir/run_summary.json" ]]; then
        echo "[skip complete] $run_id"
        return 0
    fi
    if [[ -e "$output_dir" ]]; then
        echo "[refuse partial] $output_dir exists without run_summary.json" >&2
        return 2
    fi

    local gust_flag="--no-gust"
    if [[ "$gust" == "on" ]]; then
        gust_flag="--gust"
    fi
    echo "[start] $(date --iso-8601=seconds) $run_id"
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
        --pagerank-device "$pagerank_device" \
        --betweenness-device "$betweenness_device" \
        --hetero-scheduler "$hetero_scheduler" \
        "$gust_flag" \
        --graph-physical-gpu "$gpu_uuid" \
        --llm-physical-gpu "$gpu_uuid" \
        --graph-vram-budget-gb 10 \
        --session-start-index 0 \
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
        --graph-snapshot-dir "$snapshot" \
        --seed 42 >"$console_log" 2>&1
    echo "[done]  $(date --iso-8601=seconds) $run_id"
}

run_pair() {
    local repeat="$1"
    local configuration="$2"
    local pagerank_device="$3"
    local betweenness_device="$4"
    local hetero_scheduler="$5"
    local gust="$6"
    if (( repeat % 2 == 1 )); then
        run_one "$repeat" 1 "$configuration" "$pagerank_device" "$betweenness_device" "$hetero_scheduler" "$gust"
        run_one "$repeat" 4 "$configuration" "$pagerank_device" "$betweenness_device" "$hetero_scheduler" "$gust"
    else
        run_one "$repeat" 4 "$configuration" "$pagerank_device" "$betweenness_device" "$hetero_scheduler" "$gust"
        run_one "$repeat" 1 "$configuration" "$pagerank_device" "$betweenness_device" "$hetero_scheduler" "$gust"
    fi
}

run_static_repeat() {
    local repeat="$1"
    local order
    case "$repeat" in
        1) order="cc cg gc gg" ;;
        2) order="gg gc cg cc" ;;
        *) order="cg cc gg gc" ;;
    esac
    local configuration
    for configuration in $order; do
        case "$configuration" in
            cc) run_pair "$repeat" static-cc cpu cpu off off ;;
            cg) run_pair "$repeat" static-cg cpu cuda off off ;;
            gc) run_pair "$repeat" static-gc cuda cpu off off ;;
            gg) run_pair "$repeat" static-gg cuda cuda off off ;;
        esac
    done
}

run_ablation_repeat() {
    local repeat="$1"
    # Rotate policy order as well, while every run retains the identical
    # workload/session pairing and one of the two N orders above.
    if (( repeat % 2 == 1 )); then
        run_pair "$repeat" agentic auto auto agentic off
        run_pair "$repeat" gust-cg cpu cuda off on
        run_pair "$repeat" gust-gg cuda cuda off on
        run_pair "$repeat" gust-gc cuda cpu off on
        run_pair "$repeat" combined auto auto agentic on
    else
        run_pair "$repeat" combined auto auto agentic on
        run_pair "$repeat" gust-gc cuda cpu off on
        run_pair "$repeat" gust-gg cuda cuda off on
        run_pair "$repeat" gust-cg cpu cuda off on
        run_pair "$repeat" agentic auto auto agentic off
    fi
}

if [[ "$stage" == "static" || "$stage" == "all" ]]; then
    for repeat in $(seq 1 "$repeat_count"); do
        run_static_repeat "$repeat"
    done
fi
if [[ "$stage" == "ablation" || "$stage" == "all" ]]; then
    for repeat in $(seq 1 "$repeat_count"); do
        run_ablation_repeat "$repeat"
    done
fi

.venv/bin/python scripts/analyze_cpu_gpu_scheduling_audit.py --root "$result_root"
