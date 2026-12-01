#!/usr/bin/env python3
"""Orchestrate validation, preruns, and randomized formal sustained repeats."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.continuous_multi_user_workload import write_frozen_workload


LEVELS = (1, 2, 4, 8, 16)


def _command_output(command: list[str]) -> str:
    try:
        return subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=30,
        ).stdout
    except Exception as exception:
        return f"{type(exception).__name__}: {exception}"


def _write_environment(root: Path, args: argparse.Namespace) -> None:
    path = root / "manifest.json"
    if path.exists():
        return
    diff = _command_output(["git", "diff", "--", "."])
    (root / "tracked_changes.diff").write_text(diff, encoding="utf-8")
    mapping = json.loads(args.device_mapping.read_text(encoding="utf-8"))
    payload = {
        "created_timestamp_ns": time.time_ns(),
        "project_root": str(PROJECT_ROOT),
        "git_head": _command_output(["git", "rev-parse", "HEAD"]).strip(),
        "git_status": _command_output(["git", "status", "--short"]),
        "tracked_diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest(),
        "python": sys.version,
        "lscpu": _command_output(["lscpu"]),
        "lscpu_extended": _command_output(
            ["lscpu", "-e=CPU,CORE,SOCKET,NODE,ONLINE"]
        ),
        "process_affinity_before_taskset": sorted(os.sched_getaffinity(0)),
        "cgroup": _command_output(["cat", "/proc/self/cgroup"]),
        "cpu_max": _command_output(["cat", "/sys/fs/cgroup/cpu.max"]),
        "cpuset_effective": _command_output(
            ["cat", "/sys/fs/cgroup/cpuset.cpus.effective"]
        ),
        "memory": _command_output(["free", "-h"]),
        "nvidia_smi": _command_output(["nvidia-smi", "-q"]),
        "nvidia_topology": _command_output(["nvidia-smi", "topo", "-m"]),
        "ollama_ps": _command_output(
            ["curl", "-fsS", f"http://127.0.0.1:{args.ollama_port}/api/ps"]
        ),
        "ollama_processes": _command_output(
            ["ps", "-eo", "user,pid,ppid,psr,args"]
        ),
        "fixed_configuration": {
            "baseline_origin": (
                "AMLSim continuation of v12 B on the current host; separately identified and not "
                "presented as the historical remote v12 B artifact"
            ),
            "graph_cpu_affinity": args.cpu_affinity,
            "cpu_budget_C": mapping["cpu_budget_C"],
            "cpu_workers_J": mapping["cpu_workers_J"],
            "threads_per_job_P": mapping["threads_per_job_P"],
            "native_mode": mapping["selected_native_mode"],
            "graph_physical_gpu": 0,
            "ollama_physical_gpu": 1,
            "ollama_port": args.ollama_port,
            "ollama_num_parallel": 2,
            "llm_max_concurrency": 2,
            "model": args.model,
            "top_k": 10,
            "betweenness_k": 512,
            "amlsim_scale_factor": 100,
            "amlsim_degree_multiplier": 2,
            "resource_sample_interval_s": 0.5,
            "pre_measurement_minimum_seconds": args.pre_measurement_seconds,
            "pre_measurement_min_successes_per_client": (
                args.pre_measurement_min_successes_per_client
            ),
            "pre_measurement_readiness_timeout_s": (
                args.pre_measurement_readiness_timeout
            ),
            "prerun_measurement_seconds": args.prerun_seconds,
            "formal_repeats_per_level": args.repeats,
            "formal_order_random_seed": args.random_seed,
        },
        "device_mapping": mapping,
    }
    # Keep only experiment-related Ollama process lines in the compact manifest.
    payload["ollama_processes"] = "\n".join(
        line
        for line in payload["ollama_processes"].splitlines()
        if "ollama" in line or "llama-server" in line or line.startswith("USER")
    )
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _run_one(
    *,
    root: Path,
    args: argparse.Namespace,
    mapping: dict[str, Any],
    category: str,
    run_id: str,
    users: int,
    measurement_seconds: float,
    validation_requests_per_client: int = 0,
) -> Path:
    output_dir = root / category / f"N{users}" / run_id
    if (output_dir / "run_summary.json").exists():
        return output_dir
    if output_dir.exists():
        raise FileExistsError(f"incomplete run exists; refusing overwrite: {output_dir}")
    command = [
        "taskset",
        "-c",
        args.cpu_affinity,
        str(args.python),
        "scripts/run_continuous_multi_user.py",
        "--output-dir",
        str(output_dir),
        "--run-id",
        run_id,
        "--workload",
        str(root / "workload.json"),
        "--users",
        str(users),
        "--measurement-seconds",
        str(measurement_seconds),
        "--pre-measurement-seconds",
        str(args.pre_measurement_seconds),
        "--pre-measurement-min-successes-per-client",
        str(args.pre_measurement_min_successes_per_client),
        "--pre-measurement-readiness-timeout",
        str(args.pre_measurement_readiness_timeout),
        "--tracking-timeout",
        str(args.tracking_timeout),
        "--request-timeout",
        str(args.request_timeout),
        "--cpu-budget",
        str(mapping["cpu_budget_C"]),
        "--cpu-workers",
        str(mapping["cpu_workers_J"]),
        "--threads",
        str(mapping["threads_per_job_P"]),
        "--gpu-workers",
        "1",
        "--llm-max-concurrency",
        "2",
        "--dag-concurrency",
        "2",
        "--native-mode",
        str(mapping["selected_native_mode"]),
        "--top-k",
        "10",
        "--betweenness-k",
        "512",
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
        "--amlsim-scale-factor",
        "100",
        "--amlsim-degree-multiplier",
        "2",
        "--sample-interval",
        "0.5",
        "--gpu-index",
        "-1",
        "--seed",
        "42",
    ]
    if validation_requests_per_client:
        command.extend(
            ["--validation-requests-per-client", str(validation_requests_per_client)]
        )
    graph_gpu_visible_device = str(
        mapping.get("graph_gpu_visible_ordinal_pci_order", 0)
    )
    environment = os.environ.copy()
    environment.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": graph_gpu_visible_device,
            "YIGRAPH_NATIVE_CUDA_DEVICE": "0",
            "OMP_DYNAMIC": "FALSE",
            "OMP_MAX_ACTIVE_LEVELS": "1",
            "OMP_PROC_BIND": "false",
            "OMP_WAIT_POLICY": "PASSIVE",
        }
    )
    (root / "commands").mkdir(exist_ok=True)
    (root / "console").mkdir(exist_ok=True)
    (root / "external_resources").mkdir(exist_ok=True)
    (root / "commands" / f"{run_id}.json").write_text(
        json.dumps(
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
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    with (root / "console" / f"{run_id}.log").open("w", encoding="utf-8") as console:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            stdout=console,
            stderr=subprocess.STDOUT,
            text=True,
        )
        resource_dir = root / "external_resources" / run_id
        monitor_environment = os.environ.copy()
        monitor_environment.pop("CUDA_VISIBLE_DEVICES", None)
        monitor = subprocess.Popen(
            [
                str(args.python),
                "scripts/monitor_benchmark_resources.py",
                "--output-dir",
                str(resource_dir),
                "--prefix",
                "resources",
                "--interval",
                "0.5",
                "--root-pid",
                str(process.pid),
                "--stop-when-root-exits",
                "--cuda-visible-devices",
                graph_gpu_visible_device,
            ],
            cwd=PROJECT_ROOT,
            env=monitor_environment,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return_code = process.wait()
        try:
            monitor.wait(timeout=30)
        except subprocess.TimeoutExpired:
            monitor.terminate()
            monitor.wait(timeout=10)
    if return_code:
        raise RuntimeError(
            f"run {run_id} failed with exit {return_code}; see {root / 'console' / f'{run_id}.log'}"
        )
    return output_dir


def _freeze_duration(root: Path, preruns: list[Path]) -> dict[str, Any]:
    rows = []
    for run_dir in preruns:
        summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "N": int(summary["N"]),
                "throughput_req_s": float(summary["throughput_req_s"]),
                "throughput_req_min": float(summary["throughput_req_min"]),
                "latency_mean_s": summary["latency_mean_s"],
                "success_rate": summary["latency_success_rate"],
            }
        )
    positives = [row["throughput_req_s"] for row in rows if row["throughput_req_s"] > 0]
    zero_throughput_levels = [row["N"] for row in rows if row["throughput_req_s"] <= 0]
    if not positives:
        raise RuntimeError("all preruns had zero successful throughput; investigate before formal runs")
    if zero_throughput_levels:
        raise RuntimeError(
            "preruns had zero successful throughput at N="
            f"{zero_throughput_levels}; do not freeze a formal duration"
        )
    x_min = min(positives)
    seconds_for_200 = math.ceil(200 / x_min)
    duration = min(3600, max(1800, seconds_for_200))
    payload = {
        "preruns": rows,
        "x_min_req_s": x_min,
        "x_min_definition": "minimum strictly positive short-prerun throughput",
        "zero_throughput_levels": zero_throughput_levels,
        "seconds_for_200_at_x_min": seconds_for_200,
        "frozen_measurement_seconds": duration,
        "rule": "min(3600, max(1800, ceil(200 / X_min)))",
        "expected_samples_at_x_min": duration * x_min,
    }
    (root / "duration_decision.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (root / "prerun_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device-mapping", type=Path, required=True)
    parser.add_argument(
        "--phase", choices=("init", "validation", "prerun", "formal", "analyze", "all"), required=True
    )
    parser.add_argument("--prerun-seconds", type=float, default=120.0)
    parser.add_argument("--formal-seconds", type=float, help="override only for explicit diagnostic use")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--random-seed", type=int, default=20261128)
    parser.add_argument("--cpu-affinity", default="0-15,20-35")
    parser.add_argument("--pre-measurement-seconds", type=float, default=10.0)
    parser.add_argument("--pre-measurement-min-successes-per-client", type=int, default=1)
    parser.add_argument("--pre-measurement-readiness-timeout", type=float, default=900.0)
    parser.add_argument("--tracking-timeout", type=float, default=960.0)
    parser.add_argument("--request-timeout", type=float, default=900.0)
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
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    write_frozen_workload(root / "workload.json", top_k=10, bc_k=512)
    mapping = json.loads(args.device_mapping.read_text(encoding="utf-8"))
    if "selected_native_mode" not in mapping:
        raise SystemExit("device mapping must include placement-precheck selected_native_mode")
    (root / "frozen_configuration.json").write_text(
        json.dumps(mapping, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_environment(root, args)

    phases = (
        ("validation", "prerun", "formal", "analyze")
        if args.phase == "all"
        else (args.phase,)
    )
    if "validation" in phases:
        _run_one(
            root=root,
            args=args,
            mapping=mapping,
            category="validation",
            run_id="validation-N4-three-turn-v13",
            users=4,
            measurement_seconds=1.0,
            validation_requests_per_client=3,
        )
    if "prerun" in phases:
        preruns = [
            _run_one(
                root=root,
                args=args,
                mapping=mapping,
                category="preruns",
                run_id=f"prerun-N{users}",
                users=users,
                measurement_seconds=args.prerun_seconds,
            )
            for users in LEVELS
        ]
        _freeze_duration(root, preruns)
    if "formal" in phases:
        decision = json.loads((root / "duration_decision.json").read_text(encoding="utf-8"))
        duration = (
            args.formal_seconds
            if args.formal_seconds is not None
            else float(decision["frozen_measurement_seconds"])
        )
        order = [
            {"N": users, "repetition": repetition}
            for repetition in range(1, args.repeats + 1)
            for users in LEVELS
        ]
        random.Random(args.random_seed).shuffle(order)
        order_path = root / "formal_run_order.json"
        if order_path.exists():
            frozen = json.loads(order_path.read_text(encoding="utf-8"))
            if frozen != order:
                raise RuntimeError("formal run order differs from frozen file")
        else:
            order_path.write_text(
                json.dumps(order, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        for index, item in enumerate(order, 1):
            run_id = f"formal-{index:02d}-N{item['N']}-rep{item['repetition']}"
            _run_one(
                root=root,
                args=args,
                mapping=mapping,
                category="runs",
                run_id=run_id,
                users=int(item["N"]),
                measurement_seconds=duration,
            )
    if "analyze" in phases:
        subprocess.run(
            [str(args.python), "scripts/analyze_continuous_scalability.py", "--root", str(root)],
            cwd=PROJECT_ROOT,
            check=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
