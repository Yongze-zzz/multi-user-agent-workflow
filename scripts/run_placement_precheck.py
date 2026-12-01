#!/usr/bin/env python3
"""Run the bounded CPU-vs-CUDA PageRank placement precheck through AAGEngine."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.summarize_stage_traces import read_stage_events


def _run_mode(
    *,
    args: argparse.Namespace,
    mode: str,
    workers: int,
    threads: int,
) -> dict[str, Any]:
    output_dir = args.output_root / mode
    if output_dir.exists():
        raise FileExistsError(output_dir)
    command = [
        "taskset",
        "-c",
        args.cpu_affinity,
        str(args.python),
        "scripts/run_natural_language_native_stress.py",
        "--graph-profile",
        "amlsim-bankc",
        "--amlsim-scale-factor",
        "100",
        "--amlsim-degree-multiplier",
        "2",
        "--betweenness-k",
        "512",
        "--users",
        "4",
        "--requests-per-user",
        "1",
        "--repetitions",
        "1",
        "--warmup-rounds",
        "1",
        "--dag-concurrency",
        "2",
        "--threads",
        str(threads),
        "--max-concurrent-native",
        str(workers),
        "--max-concurrent-gpu",
        "1",
        "--mcp-cpu-workers",
        str(workers),
        "--mcp-gpu-workers",
        "1",
        "--llm-max-concurrency",
        "2",
        "--native-mode",
        mode,
        "--result-mode",
        "topk",
        "--case-label",
        f"placement-{mode}",
        "--model",
        args.model,
        "--ollama-port",
        str(args.ollama_port),
        "--ollama-context-window",
        "32768",
        "--no-ollama-thinking",
        "--final-answer-num-predict",
        "384",
        "--embed-model",
        str(args.embed_model),
        "--amlsim-accounts",
        str(args.amlsim_accounts),
        "--amlsim-transactions",
        str(args.amlsim_transactions),
        "--timeout",
        "900",
        "--sample-interval",
        "0.5",
        "--gpu-index",
        "-1",
        "--seed",
        "42",
        "--output-dir",
        str(output_dir),
    ]
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": args.graph_gpu_visible_device,
            "YIGRAPH_NATIVE_CUDA_DEVICE": "0",
            "OMP_DYNAMIC": "FALSE",
            "OMP_MAX_ACTIVE_LEVELS": "1",
            "OMP_PROC_BIND": "false",
            "OMP_WAIT_POLICY": "PASSIVE",
        }
    )
    args.output_root.mkdir(parents=True, exist_ok=True)
    with (args.output_root / f"{mode}.command.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "command": command,
                "environment": {
                    key: environment[key]
                    for key in (
                        "CUDA_VISIBLE_DEVICES",
                        "CUDA_DEVICE_ORDER",
                        "YIGRAPH_NATIVE_CUDA_DEVICE",
                        "OMP_DYNAMIC",
                        "OMP_MAX_ACTIVE_LEVELS",
                        "OMP_PROC_BIND",
                        "OMP_WAIT_POLICY",
                    )
                },
            },
            handle,
            indent=2,
        )
    with (args.output_root / f"{mode}.console.log").open("w", encoding="utf-8") as console:
        subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=console,
            stderr=subprocess.STDOUT,
            check=True,
        )

    with (output_dir / "requests.csv").open(newline="", encoding="utf-8") as handle:
        requests = list(csv.DictReader(handle))
    successful = [row for row in requests if row["status"] == "success"]
    started = [float(row["started_s"]) for row in requests]
    ended = [float(row["ended_s"]) for row in requests]
    makespan = max(ended) - min(started)
    events = read_stage_events(output_dir / "execution.log")
    operators = [
        event
        for event in events
        if event.get("event") == "metric"
        and event.get("stage") == "compute.kernel_metrics"
        and str(event.get("request_id", "")).startswith("native-nl-4u")
    ]
    with (output_dir / "resource_samples.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        resources = list(csv.DictReader(handle))
    return {
        "placement": mode,
        "successful": len(successful),
        "requests": len(requests),
        "success_rate": len(successful) / len(requests),
        "makespan_s": makespan,
        "throughput_req_s": len(successful) / makespan,
        "mean_latency_s": statistics.mean(float(row["latency_s"]) for row in successful),
        "cpu_executor_queue_wait_s_sum": sum(
            float(event.get("mcp_executor_queue_wait_s") or 0.0)
            for event in operators
            if event.get("mcp_executor_resource") == "cpu"
        ),
        "native_admission_wait_s_sum": sum(
            float(event.get("native_admission_wait_s") or 0.0) for event in operators
        ),
        "operator_calls": len(operators),
        "observed_backends": json.dumps(
            sorted({str(event.get("execution_backend")) for event in operators})
        ),
        "peak_yigraph_rss_mib": max(
            (float(row.get("yigraph_rss_mib") or 0.0) for row in resources), default=0.0
        ),
        "mean_yigraph_cpu_cores": statistics.mean(
            float(row.get("yigraph_cpu_cores") or 0.0) for row in resources
        ),
        "output_dir": str(output_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--device-mapping", type=Path, required=True)
    parser.add_argument("--cpu-affinity", default="0-15,20-35")
    parser.add_argument("--model", default="qwen3:4b")
    parser.add_argument("--ollama-port", type=int, default=11437)
    parser.add_argument(
        "--embed-model",
        type=Path,
        default=Path(
            "/home/hdd/yongze/yigraph-workspace/cache/llama_index/"
            "models--BAAI--bge-large-en-v1.5/snapshots/"
            "d4aa6901d3a41ba39fb536a557fa166f842b0e09"
        ),
    )
    parser.add_argument(
        "--amlsim-accounts",
        type=Path,
        default=Path(
            "/home/hdd/yongze/yigraph-workspace/datasets/data/AMLSimBankC/graph/accounts.csv"
        ),
    )
    parser.add_argument(
        "--amlsim-transactions",
        type=Path,
        default=Path(
            "/home/hdd/yongze/yigraph-workspace/datasets/data/AMLSimBankC/graph/transactions.csv"
        ),
    )
    parser.add_argument("--python", type=Path, default=PROJECT_ROOT / ".venv/bin/python")
    args = parser.parse_args()
    mapping = json.loads(args.device_mapping.read_text(encoding="utf-8"))
    args.graph_gpu_visible_device = str(
        mapping.get("graph_gpu_visible_ordinal_pci_order", 0)
    )
    inventory_result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,pci.bus_id,uuid,memory.total",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    gpu_inventory = []
    for line in inventory_result.stdout.splitlines():
        index, name, pci_bus_id, uuid, memory_total_mib = (
            field.strip() for field in line.split(",", 4)
        )
        gpu_inventory.append(
            {
                "physical_index": int(index),
                "name": name,
                "pci_bus_id": pci_bus_id,
                "uuid": uuid,
                "memory_total_mib": int(memory_total_mib),
            }
        )
    mapping.update(
        {
            "physical_gpu_inventory": gpu_inventory,
            "graph_physical_gpu": 0,
            "graph_gpu_visible_ordinal_pci_order": int(
                args.graph_gpu_visible_device
            ),
            "graph_gpu_uuid": gpu_inventory[0]["uuid"],
            "graph_gpu_pci_bus_id": gpu_inventory[0]["pci_bus_id"],
            "ollama_physical_gpu": 1,
            "ollama_gpu_uuid": gpu_inventory[1]["uuid"],
            "ollama_gpu_pci_bus_id": gpu_inventory[1]["pci_bus_id"],
        }
    )
    workers = int(mapping["cpu_workers_J"])
    threads = int(mapping["threads_per_job_P"])
    rows = [
        _run_mode(args=args, mode=mode, workers=workers, threads=threads)
        for mode in ("cpu", "cuda")
    ]
    fields = list(rows[0])
    with (args.output_root / "placement_precheck.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    maximum_success = max(float(row["success_rate"]) for row in rows)
    eligible = [row for row in rows if float(row["success_rate"]) == maximum_success]
    best_throughput = max(float(row["throughput_req_s"]) for row in eligible)
    near = [
        row
        for row in eligible
        if float(row["throughput_req_s"]) >= best_throughput * 0.97
    ]
    chosen = min(near, key=lambda row: float(row["mean_latency_s"]))
    mapping["placement_precheck"] = rows
    mapping["selected_native_mode"] = chosen["placement"]
    mapping["selection_rule_system"] = (
        "highest success rate, then throughput; within 3% throughput choose lower mean latency"
    )
    operator_preference = mapping["pagerank"].get("device")
    mapping["pagerank"]["operator_profile_preference_device"] = operator_preference
    mapping["pagerank"]["device"] = "cuda" if chosen["placement"] == "cuda" else "cpu"
    mapping["pagerank"]["reason"] = (
        "selected by the fixed four-user system placement precheck using "
        "success rate, throughput, and the 3% near-tie latency rule; the "
        f"resident-operator profile separately preferred {operator_preference}"
    )
    (args.output_root / "device_mapping.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"rows": rows, "chosen": chosen}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
