#!/usr/bin/env python3
"""Run the v12 full/topk x CPU-S/CPU-P causal comparison."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


CASES = (
    ("A_full_cpu_s", "full", 20, 1),
    ("B_topk_cpu_s", "topk", 20, 1),
    ("C_full_cpu_p", "full", 10, 2),
    ("D_topk_cpu_p", "topk", 10, 2),
)


def command_output(command: list[str]) -> str:
    completed = subprocess.run(
        command, check=False, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    return completed.stdout


def write_environment(root: Path, affinity: str) -> None:
    path = root / "environment.json"
    if path.exists():
        return
    payload = {
        "created_at_epoch_s": time.time(),
        "cpu_affinity": affinity,
        "lscpu_extended": command_output(
            ["lscpu", "-e=CPU,CORE,SOCKET,NODE,ONLINE"]
        ),
        "numa_hardware": command_output(["numactl", "--hardware"]),
        "nvidia_smi_topology": command_output(["nvidia-smi", "topo", "-m"]),
        "python": sys.version,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def run_case(
    *,
    project: Path,
    python: Path,
    output_dir: Path,
    users: str,
    repetitions: int,
    requests_per_user: int,
    affinity: str,
    embed_model: Path,
    model: str,
    ollama_port: int,
    case: tuple[str, str, int, int],
) -> dict[str, Any]:
    label, result_mode, threads, workers = case
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite existing run: {output_dir}")
    output_dir.mkdir(parents=True)
    command = [
        "taskset",
        "-c",
        affinity,
        str(python),
        "scripts/run_natural_language_native_stress.py",
        "--nodes",
        "1000000",
        "--degree",
        "8",
        "--betweenness-k",
        "512",
        "--users",
        users,
        "--requests-per-user",
        str(requests_per_user),
        "--repetitions",
        str(repetitions),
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
        "cuda",
        "--result-mode",
        result_mode,
        "--case-label",
        label,
        "--model",
        model,
        "--ollama-port",
        str(ollama_port),
        "--ollama-context-window",
        "32768",
        "--no-ollama-thinking",
        "--final-answer-num-predict",
        "384",
        "--embed-model",
        str(embed_model),
        "--timeout",
        "900",
        "--sample-interval",
        "0.25",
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
            "CUDA_VISIBLE_DEVICES": "0",
            "YIGRAPH_NATIVE_CUDA_DEVICE": "0",
            "OMP_DYNAMIC": "FALSE",
            "OMP_MAX_ACTIVE_LEVELS": "1",
            "OMP_PROC_BIND": "false",
            "OMP_WAIT_POLICY": "PASSIVE",
        }
    )
    console = (output_dir / "console.log").open("w", encoding="utf-8")
    process = subprocess.Popen(
        command,
        cwd=project,
        env=environment,
        stdout=console,
        stderr=subprocess.STDOUT,
        text=True,
    )
    monitor_dir = output_dir / "external-resources"
    monitor_dir.mkdir()
    monitor_log = (output_dir / "external-resource-monitor.log").open(
        "w", encoding="utf-8"
    )
    monitor = subprocess.Popen(
        [
            str(python),
            "scripts/monitor_benchmark_resources.py",
            "--output-dir",
            str(monitor_dir),
            "--prefix",
            "resources",
            "--interval",
            "0.5",
            "--root-pid",
            str(process.pid),
            "--stop-when-root-exits",
            "--cuda-visible-devices",
            "0",
        ],
        cwd=project,
        env=environment,
        stdout=monitor_log,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return_code = process.wait()
    console.close()
    try:
        monitor.wait(timeout=30)
    except subprocess.TimeoutExpired:
        monitor.terminate()
        monitor.wait(timeout=10)
    monitor_log.close()
    if return_code:
        raise RuntimeError(f"{label} failed with exit code {return_code}")

    post_commands = (
        [
            str(python),
            "scripts/summarize_stage_traces.py",
            "--execution-log",
            str(output_dir / "execution.log"),
            "--output-dir",
            str(output_dir / "stage-summary"),
        ],
        [
            str(python),
            "scripts/analyze_natural_language_native_stress.py",
            "--run-dir",
            str(output_dir),
            "--output-dir",
            str(output_dir / "analysis"),
        ],
        [
            str(python),
            "scripts/plot_stage_timeline.py",
            "--execution-log",
            str(output_dir / "execution.log"),
            "--resources",
            str(output_dir / "resource_samples.csv"),
            "--output-prefix",
            str(output_dir / "timeline"),
            "--title",
            f"YiGraph v12 {label} users={users}",
        ],
    )
    for post_command in post_commands:
        subprocess.run(post_command, cwd=project, check=True, env=environment)
    return {
        "label": label,
        "result_mode": result_mode,
        "threads": threads,
        "workers": workers,
        "users": users,
        "output_dir": str(output_dir),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--group", choices=("formal-4u", "formal-1-2u"), required=True)
    parser.add_argument("--cpu-affinity", default="0-19")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--requests-per-user", type=int, default=2)
    parser.add_argument("--model", default="yigraph-qwen3:4b")
    parser.add_argument("--ollama-port", type=int, default=11436)
    parser.add_argument("--embed-model", type=Path, required=True)
    args = parser.parse_args()

    project = Path(__file__).resolve().parents[1]
    python = project / ".venv" / "bin" / "python"
    root = args.output_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    write_environment(root, args.cpu_affinity)
    users = "4" if args.group == "formal-4u" else "1,2"
    completed = []
    for case in CASES:
        completed.append(
            run_case(
                project=project,
                python=python,
                output_dir=root / "runs" / args.group / case[0],
                users=users,
                repetitions=args.repetitions,
                requests_per_user=args.requests_per_user,
                affinity=args.cpu_affinity,
                embed_model=args.embed_model.resolve(),
                model=args.model,
                ollama_port=args.ollama_port,
                case=case,
            )
        )
        subprocess.run(
            [
                str(python),
                "scripts/analyze_v12_factorial.py",
                "--root",
                str(root),
            ],
            cwd=project,
            check=True,
        )
    print(json.dumps({"completed": completed}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
