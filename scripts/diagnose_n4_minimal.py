#!/usr/bin/env python3
"""Run the two minimal N=4 diagnostics without modifying Figure 1 results."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = PROJECT_ROOT / "results/grouped-figure1-n4-minimal-diagnostics-20261130"
DEFAULT_GPU_UUID = "GPU-3f8ac26d-3ebf-faff-17b4-08cd766a4764"
DEFAULT_MODEL = Path(
    "/home/hdd/yongze/yigraph-workspace/ollama-v12/models/blobs/"
    "sha256-3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f"
)
CUDA_SOURCE = PROJECT_ROOT / "scripts/diagnostics/mps_minimal_client.cu"
LLAMA_SERVER = Path("/usr/local/lib/ollama/llama-server")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + "\n")
    temporary.replace(path)


def clean_env() -> dict[str, str]:
    env = dict(os.environ)
    for name in (
        "ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy",
        "HTTPS_PROXY", "https_proxy",
    ):
        env.pop(name, None)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    return env


def run(command: list[str], *, env: dict[str, str] | None = None,
        input_text: str | None = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, env=env, input=input_text, check=check,
        capture_output=True, text=True,
    )


def gpu_snapshot(uuid: str) -> dict[str, Any]:
    gpu = run([
        "nvidia-smi", f"--id={uuid}",
        "--query-gpu=index,uuid,name,driver_version,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]).stdout.strip()
    applications = run([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
        "--format=csv,noheader,nounits",
    ]).stdout.splitlines()
    return {
        "gpu": gpu,
        "compute_apps": [line for line in applications if line.startswith(uuid + ",")],
        "timestamp_ns": time.time_ns(),
    }


def assert_target_idle(uuid: str) -> None:
    snapshot = gpu_snapshot(uuid)
    if snapshot["compute_apps"]:
        raise RuntimeError(f"target GPU has existing compute clients: {snapshot['compute_apps']}")


def terminate(process: subprocess.Popen[Any], grace_s: float = 10.0) -> None:
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=5)


def wait_paths(paths: list[Path], processes: list[subprocess.Popen[Any]], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all(path.exists() for path in paths):
            return True
        if any(process.poll() is not None for process in processes):
            return all(path.exists() for path in paths)
        time.sleep(0.02)
    return all(path.exists() for path in paths)


def mps_env(case_dir: Path, uuid: str) -> dict[str, str]:
    env = clean_env()
    # AF_UNIX paths are short; placing the socket under the nested result
    # directory exceeds the limit before any CUDA client can connect.
    pipe_dir = Path(f"/tmp/yigraph-n4diag-mps-{os.getpid()}-{case_dir.name}")
    env.update({
        "CUDA_VISIBLE_DEVICES": uuid,
        "CUDA_MPS_PIPE_DIRECTORY": str(pipe_dir),
        "CUDA_MPS_LOG_DIRECTORY": str(case_dir / "mps-log"),
    })
    return env


def start_mps(case_dir: Path, uuid: str) -> dict[str, str]:
    env = mps_env(case_dir, uuid)
    pipe_dir = Path(env["CUDA_MPS_PIPE_DIRECTORY"])
    if pipe_dir.exists():
        shutil.rmtree(pipe_dir)
    pipe_dir.mkdir(parents=True)
    Path(env["CUDA_MPS_LOG_DIRECTORY"]).mkdir(parents=True)
    result = run(["nvidia-cuda-mps-control", "-d"], env=env, check=False)
    (case_dir / "mps_start.stdout").write_text(result.stdout)
    (case_dir / "mps_start.stderr").write_text(result.stderr)
    if result.returncode != 0:
        raise RuntimeError(
            f"MPS control daemon failed ({result.returncode}): {result.stderr.strip()}"
        )
    return env


def stop_mps(env: dict[str, str], case_dir: Path) -> None:
    query = run(
        ["nvidia-cuda-mps-control"], env=env,
        input_text="get_server_list\nps\nquit\n", check=False,
    )
    (case_dir / "mps_control_final.stdout").write_text(query.stdout)
    (case_dir / "mps_control_final.stderr").write_text(query.stderr)
    time.sleep(0.5)
    shutil.rmtree(env["CUDA_MPS_PIPE_DIRECTORY"], ignore_errors=True)


def parse_client_log(path: Path) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            events.append({"stage": "unparsed", "line": line})
    first_failure = next(
        (event for event in events if int(event.get("cuda_code", 0) or 0) != 0), None
    )
    visible_sm = None
    for event in events:
        match = re.search(r"visible_sm_count=(\d+)", str(event.get("detail", "")))
        if match:
            visible_sm = int(match.group(1))
            break
    return {"events": events, "first_failure": first_failure, "visible_sm_count": visible_sm}


def run_mps_case(binary: Path, root: Path, uuid: str, mode: str, clients: int) -> dict[str, Any]:
    case_dir = root / "mps-cuda-clients" / f"{mode}-N{clients}"
    if case_dir.exists():
        invalid = case_dir.with_name(case_dir.name + f"-invalid-start-{int(time.time())}")
        case_dir.rename(invalid)
    case_dir.mkdir(parents=True)
    env = start_mps(case_dir, uuid)
    env["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = "25"
    if mode == "per-context":
        env["CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING"] = "1"
    else:
        env.pop("CUDA_MPS_ENABLE_PER_CTX_DEVICE_MULTIPROCESSOR_PARTITIONING", None)

    processes: list[subprocess.Popen[Any]] = []
    handles: list[Any] = []
    ready_files: list[Path] = []
    start_gate = case_dir / "start.gate"
    release_gate = case_dir / "release.gate"
    launch_rows: list[dict[str, Any]] = []
    try:
        for client in range(clients):
            ready = case_dir / f"client-{client}.ready"
            ready_files.append(ready)
            log_path = case_dir / f"client-{client}.jsonl"
            handle = log_path.open("w")
            handles.append(handle)
            started_ns = time.time_ns()
            process = subprocess.Popen(
                [str(binary), str(client), str(ready), str(start_gate), str(release_gate)],
                cwd=PROJECT_ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            processes.append(process)
            reached_ready = wait_paths([ready], [process], 60)
            launch_rows.append({
                "client_id": client, "pid": process.pid, "started_ns": started_ns,
                "reached_ready": reached_ready, "ready_ns": time.time_ns() if reached_ready else None,
                "returncode_before_gate": process.poll(),
            })
            if not reached_ready:
                break

        all_ready = len(processes) == clients and all(path.exists() for path in ready_files)
        gate_ns = time.time_ns()
        if all_ready:
            start_gate.write_text(f"{gate_ns}\n")
            wait_paths(
                [path.with_name(path.name + ".completed") for path in ready_files],
                processes, 60,
            )
        snapshot_while_alive = gpu_snapshot(uuid)
        control = run(
            ["nvidia-cuda-mps-control"], env=env,
            input_text="get_server_list\nps\n", check=False,
        )
        (case_dir / "mps_control_clients.stdout").write_text(control.stdout)
        (case_dir / "mps_control_clients.stderr").write_text(control.stderr)
        release_gate.write_text(f"{time.time_ns()}\n")
        for process in processes:
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                terminate(process)
    finally:
        for process in processes:
            terminate(process)
        for handle in handles:
            handle.close()
        stop_mps(env, case_dir)

    parsed = [parse_client_log(case_dir / f"client-{index}.jsonl") for index in range(len(processes))]
    result = {
        "mode": mode,
        "active_thread_percentage": 25,
        "per_context_enabled": mode == "per-context",
        "requested_clients": clients,
        "started_clients": len(processes),
        "all_ready": len(processes) == clients and all(row["reached_ready"] for row in launch_rows),
        "all_completed": len(processes) == clients and all(process.returncode == 0 for process in processes),
        "gate_timestamp_ns": gate_ns,
        "clients": [
            {
                **launch_rows[index],
                "returncode": processes[index].returncode,
                "visible_sm_count": parsed[index]["visible_sm_count"],
                "first_failure": parsed[index]["first_failure"],
                "log": str(case_dir / f"client-{index}.jsonl"),
            }
            for index in range(len(processes))
        ],
        "gpu_snapshot_while_contexts_alive": snapshot_while_alive,
        "mps_server_log_directory": str(case_dir / "mps-log"),
    }
    write_json(case_dir / "summary.json", result)
    return result


def run_mps_diagnostic(root: Path, uuid: str) -> list[dict[str, Any]]:
    output = root / "bin/mps_minimal_client"
    output.parent.mkdir(parents=True, exist_ok=True)
    compile_result = run([
        "/usr/local/cuda/bin/nvcc", "-O2", "-std=c++14", str(CUDA_SOURCE), "-o", str(output)
    ])
    (root / "nvcc.stdout").write_text(compile_result.stdout)
    (root / "nvcc.stderr").write_text(compile_result.stderr)
    results: list[dict[str, Any]] = []
    for mode in ("process-level", "per-context"):
        for clients in (1, 2, 4):
            assert_target_idle(uuid)
            results.append(run_mps_case(output, root, uuid, mode, clients))
    write_json(root / "mps_cuda_clients_summary.json", results)
    return results


def wait_http(port: int, process: subprocess.Popen[Any], timeout_s: float) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server {port} exited with {process.returncode}")
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise TimeoutError(f"llama-server {port} did not become ready")


def stream_completion(port: int, barrier: threading.Barrier, output_path: Path) -> dict[str, Any]:
    payload = {
        "prompt": "Reply with exactly these four words: READY READY READY READY",
        "n_predict": 16,
        "temperature": 0,
        "seed": 42,
        "stream": True,
        "cache_prompt": False,
    }
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    barrier.wait(timeout=30)
    started_ns = time.time_ns()
    first_token_ns = None
    final: dict[str, Any] = {}
    chunks: list[str] = []
    raw_lines: list[str] = []
    error = ""
    try:
        with opener.open(request, timeout=180) as response:
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                raw_lines.append(line)
                if line.startswith("data:"):
                    line = line[5:].strip()
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                content = str(message.get("content") or "")
                if content:
                    if first_token_ns is None:
                        first_token_ns = time.time_ns()
                    chunks.append(content)
                if message.get("stop"):
                    final = message
    except Exception as exception:
        error = f"{type(exception).__name__}: {exception}"
    ended_ns = time.time_ns()
    output_path.write_text("\n".join(raw_lines) + "\n")
    return {
        "port": port,
        "started_ns": started_ns,
        "first_token_ns": first_token_ns,
        "ended_ns": ended_ns,
        "time_to_first_token_s": (
            (first_token_ns - started_ns) / 1e9 if first_token_ns else None
        ),
        "wall_s": (ended_ns - started_ns) / 1e9,
        "output": "".join(chunks),
        "output_tokens": final.get("tokens_predicted"),
        "stop": final.get("stop"),
        "stop_type": final.get("stop_type"),
        "error": error,
        "completed": bool(final.get("stop")) and not error,
        "raw_stream": str(output_path),
    }


def sample_gpu(uuid: str, stop: threading.Event, rows: list[dict[str, Any]]) -> None:
    while not stop.is_set():
        try:
            rows.append(gpu_snapshot(uuid))
        except Exception as exception:
            rows.append({"timestamp_ns": time.time_ns(), "error": str(exception)})
        stop.wait(0.1)


def parse_server_log(path: Path) -> dict[str, Any]:
    text = path.read_text(errors="replace")
    layer_lines = [line for line in text.splitlines() if "offload" in line.lower() and "layer" in line.lower()]
    kv_lines = [line for line in text.splitlines() if "kv" in line.lower() and "buffer" in line.lower()]
    return {
        "offload_lines": layer_lines[-10:],
        "kv_cache_lines": kv_lines[-10:],
        "cuda_errors": [line for line in text.splitlines() if "cuda" in line.lower() and "error" in line.lower()][-10:],
    }


def run_four_models(root: Path, uuid: str, model: Path, base_port: int) -> dict[str, Any]:
    case_dir = root / "four-models-no-mps"
    if case_dir.exists():
        label = "superseded" if (case_dir / "summary.json").exists() else "invalid-start"
        previous = case_dir.with_name(case_dir.name + f"-{label}-{int(time.time())}")
        case_dir.rename(previous)
    case_dir.mkdir(parents=True)
    assert_target_idle(uuid)
    mps_processes = run(["pgrep", "-a", "nvidia-cuda-mps"], check=False).stdout.strip()
    if mps_processes:
        raise RuntimeError(f"MPS daemon/server is still running; not killing unowned process: {mps_processes}")

    processes: list[subprocess.Popen[Any]] = []
    handles: list[Any] = []
    instances: list[dict[str, Any]] = []
    env = clean_env()
    env["CUDA_VISIBLE_DEVICES"] = uuid
    env["GGML_BACKEND_PATH"] = "/usr/local/lib/ollama/cuda_v12/libggml-cuda.so"
    existing_library_path = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = (
        "/usr/local/lib/ollama:/usr/local/lib/ollama/cuda_v12:"
        + existing_library_path
    )
    try:
        for index in range(4):
            port = base_port + index
            log_path = case_dir / f"llama-{index}.log"
            handle = log_path.open("w")
            handles.append(handle)
            command = [
                "taskset", "-c", f"{index * 8}-{index * 8 + 7}",
                str(LLAMA_SERVER), "-m", str(model),
                "--host", "127.0.0.1", "--port", str(port),
                "-c", "8192", "-np", "1", "-ngl", "999",
                "-b", "1024", "-ub", "1024", "--flash-attn", "on",
                "--no-webui", "--offline", "--log-verbosity", "4",
                "--no-log-prefix", "--no-log-timestamps",
            ]
            started_ns = time.time_ns()
            process = subprocess.Popen(
                command, cwd=PROJECT_ROOT, env=env, stdout=handle,
                stderr=subprocess.STDOUT, start_new_session=True,
            )
            processes.append(process)
            wait_http(port, process, 240)
            time.sleep(1)
            handle.flush()
            instances.append({
                "instance": index, "pid": process.pid, "port": port,
                "started_ns": started_ns, "ready_ns": time.time_ns(),
                "command": command, "log": str(log_path),
                "gpu_after_load": gpu_snapshot(uuid),
                **parse_server_log(log_path),
            })

        barrier = threading.Barrier(4)
        completions: list[dict[str, Any] | None] = [None] * 4
        def invoke(index: int) -> None:
            completions[index] = stream_completion(
                base_port + index, barrier, case_dir / f"completion-{index}.jsonl"
            )

        rows: list[dict[str, Any]] = []
        stop = threading.Event()
        sampler = threading.Thread(target=sample_gpu, args=(uuid, stop, rows), daemon=True)
        sampler.start()
        threads = [threading.Thread(target=invoke, args=(index,)) for index in range(4)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=240)
        stop.set()
        sampler.join(timeout=5)
        for handle in handles:
            handle.flush()
        for index, instance in enumerate(instances):
            instance.update(parse_server_log(case_dir / f"llama-{index}.log"))

        memory_values: list[int] = []
        for row in rows:
            match = re.match(r"[^,]+,[^,]+,[^,]+,[^,]+,\s*(\d+)", str(row.get("gpu", "")))
            if match:
                memory_values.append(int(match.group(1)))
        result = {
            "mps_enabled": False,
            "gpu_uuid": uuid,
            "model": str(model),
            "model_size_bytes": model.stat().st_size,
            "context_size": 8192,
            "parallel_slots_per_instance": 1,
            "instances": instances,
            "completions": completions,
            "all_completed": all(item and item["completed"] for item in completions),
            "peak_gpu_memory_mib_during_generation": max(memory_values) if memory_values else None,
            "samples": rows,
        }
        write_json(case_dir / "summary.json", result)
        return result
    finally:
        for process in processes:
            terminate(process)
        for handle in handles:
            handle.close()
        write_json(case_dir / "gpu_after_cleanup.json", gpu_snapshot(uuid))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("mps", "models", "all"), default="all")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--gpu-uuid", default=DEFAULT_GPU_UUID)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--base-port", type=int, default=46200)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "gpu_before": gpu_snapshot(args.gpu_uuid),
        "gpu_uuid": args.gpu_uuid,
        "model": str(args.model.resolve()),
        "context_size": 8192,
        "mps_active_thread_percentage": 25,
        "cuda_source": str(CUDA_SOURCE),
        "created_ns": time.time_ns(),
    }
    write_json(root / "manifest.json", manifest)
    if args.stage in {"mps", "all"}:
        run_mps_diagnostic(root, args.gpu_uuid)
    if args.stage in {"models", "all"}:
        run_four_models(root, args.gpu_uuid, args.model.resolve(), args.base_port)
    write_json(root / "completed.json", {"completed_ns": time.time_ns(), "stage": args.stage})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
