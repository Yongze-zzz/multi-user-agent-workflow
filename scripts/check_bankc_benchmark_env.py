#!/usr/bin/env python3
"""Fail-fast preflight for the CPU/GPU AMLSimBankC scalability suite."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "accounts.csv": (
        10_000,
        "8f98c512df9082d62dac4ef533b49f36df821b41a650eba8faf3ca0447b3b759",
    ),
    "transactions.csv": (
        222_260,
        "185ed8ef9d6c081a6eeecc03b31510fbf7ff9ef6b7c4cfbb71138bf0065d0ec5",
    ),
}


@dataclass
class Check:
    name: str
    status: str
    detail: str


class Results:
    def __init__(self) -> None:
        self.checks: list[Check] = []

    def ok(self, name: str, detail: str) -> None:
        self.checks.append(Check(name, "ok", detail))

    def warn(self, name: str, detail: str) -> None:
        self.checks.append(Check(name, "warning", detail))

    def error(self, name: str, detail: str) -> None:
        self.checks.append(Check(name, "error", detail))

    @property
    def errors(self) -> int:
        return sum(check.status == "error" for check in self.checks)

    @property
    def warnings(self) -> int:
        return sum(check.status == "warning" for check in self.checks)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        try:
            next(reader)
        except StopIteration:
            return 0
        return sum(1 for _ in reader)


def package_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def check_python_and_source(results: Results, repo: Path) -> None:
    if sys.version_info < (3, 11):
        results.error("python", f"Python >=3.11 required; active={sys.version.split()[0]}")
    else:
        results.ok("python", f"{sys.executable} ({platform.python_version()})")

    required_paths = (
        "aag/engine/scheduler.py",
        "aag/utils/stage_tracing.py",
        "aag/reasoner/async_call.py",
        "scripts/run_homogeneous_workloads.py",
        "scripts/run_fixed_mixed_workload.py",
        "scripts/workload_benchmark_common.py",
        "scripts/monitor_benchmark_resources.py",
        "scripts/summarize_stage_traces.py",
        "scripts/summarize_scaling_results.py",
    )
    missing = [relative for relative in required_paths if not (repo / relative).is_file()]
    if missing:
        results.error("source_snapshot", "missing: " + ", ".join(missing))
        return

    scheduler_text = (repo / "aag/engine/scheduler.py").read_text(encoding="utf-8")
    engine_text = (repo / "aag/engine/aag_engine.py").read_text(encoding="utf-8")
    common_text = (repo / "scripts/workload_benchmark_common.py").read_text(
        encoding="utf-8"
    )
    markers = {
        "request-scoped scheduler": "def fork_request_context" in scheduler_text,
        "request context use": "fork_request_context()" in engine_text,
        "BankC heavy workload": "hybrid_betweenness_gat_dag" in common_text,
    }
    absent = [name for name, present in markers.items() if not present]
    if absent:
        results.error(
            "source_snapshot",
            "this looks like the upstream/old tree; missing markers: " + ", ".join(absent),
        )
    else:
        results.ok("source_snapshot", "benchmark and request-isolation markers present")

    modules = {
        "yaml": "PyYAML",
        "numpy": "numpy",
        "pandas": "pandas",
        "networkx": "networkx",
        "scipy": "scipy",
        "sympy": "sympy",
        "mcp": "mcp",
        "ollama": "ollama",
        "llama_index": "llama-index-core",
        "torch": "torch",
        "torch_geometric": "torch-geometric",
        "psutil": "psutil",
    }
    missing_modules = [module for module in modules if importlib.util.find_spec(module) is None]
    if missing_modules:
        results.error("python_packages", "missing imports: " + ", ".join(missing_modules))
    else:
        versions = ", ".join(
            f"{module}={package_version(distribution)}"
            for module, distribution in modules.items()
        )
        results.ok("python_packages", versions)


def check_config(results: Results, workspace: Path) -> tuple[str | None, int | None]:
    path = workspace / "config" / "engine_config.yaml"
    if not path.is_file():
        results.error("engine_config", f"missing: {path}")
        return None, None
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        llm = config["reasoner"]["llm"]
        ollama = llm["ollama"]
        embedding = config["retrieval"]["embedding"]
        model = str(ollama["model_name"])
        port = int(ollama["port"])
        provider = str(llm["provider"])
        embedding_model = str(embedding["model_name"])
        embedding_device = str(embedding["device"])
    except (KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
        results.error("engine_config", f"invalid config {path}: {exc}")
        return None, None
    if provider != "ollama":
        results.error("engine_config", f"provider={provider!r}; benchmark requires ollama")
    else:
        results.ok(
            "engine_config",
            f"model={model}, port={port}, embedding={embedding_model} on {embedding_device}",
        )
    return model, port


def check_dataset(results: Results, workspace: Path, allow_nonreference: bool) -> None:
    graph_dir = workspace / "datasets" / "data" / "AMLSimBankC" / "graph"
    for filename, (expected_rows, expected_sha) in EXPECTED.items():
        path = graph_dir / filename
        if not path.is_file():
            results.error("dataset", f"missing: {path}")
            return
        actual_rows = csv_rows(path)
        actual_sha = sha256(path)
        if not allow_nonreference and (
            actual_rows != expected_rows or actual_sha != expected_sha
        ):
            results.error(
                "dataset",
                f"{filename}: rows={actual_rows}, sha256={actual_sha}; expected "
                f"rows={expected_rows}, sha256={expected_sha}",
            )
            return
    schema = (
        workspace
        / "datasets"
        / "dataset_schemas"
        / "AMLSimBankC"
        / "graph_schemas.yaml"
    )
    index = workspace / "datasets" / "dataset_schemas" / "datasets.yaml"
    if not schema.is_file() or not index.is_file():
        results.error("dataset_schema", f"missing schema or index: {schema}, {index}")
        return
    index_data = yaml.safe_load(index.read_text(encoding="utf-8")) or {}
    registered = any(
        item.get("name") == "AMLSimBankC" for item in index_data.get("datasets", [])
    )
    if not registered:
        results.error("dataset_schema", "AMLSimBankC is absent from datasets.yaml")
        return
    results.ok("dataset", "AMLSimBankC: 10,000 vertices, 222,260 edges, checksums match")
    results.ok("dataset_schema", f"registered with schema {schema}")


def check_embedding_cache(results: Results, workspace: Path) -> None:
    cache = Path(
        os.environ.get(
            "LLAMA_INDEX_CACHE_DIR", workspace / "cache" / "llama_index"
        )
    ).expanduser()
    model_root = cache / "models--BAAI--bge-large-en-v1.5"
    weights = list(model_root.glob("snapshots/*/model.safetensors"))
    valid = [path for path in weights if path.exists() and path.stat().st_size > 1_000_000_000]
    if valid:
        results.ok("embedding_cache", f"{valid[0]} ({valid[0].stat().st_size} bytes)")
    else:
        results.warn(
            "embedding_cache",
            f"BAAI/bge-large-en-v1.5 not complete under {cache}; first startup may "
            "download about 1.3 GiB or fail on an offline server",
        )

    nltk_root = Path(os.environ.get("NLTK_DATA", workspace / "cache" / "nltk"))
    if (nltk_root / "tokenizers" / "punkt_tab").is_dir() and (
        nltk_root / "corpora" / "stopwords"
    ).is_dir():
        results.ok("nltk_cache", str(nltk_root))
    else:
        results.warn("nltk_cache", f"punkt_tab/stopwords incomplete under {nltk_root}")


def check_cuda(results: Results, requested_device: str) -> None:
    if not requested_device.lower().startswith("cuda"):
        results.error("cuda", f"CPU/GPU suite requires cuda device, got {requested_device!r}")
        return
    try:
        import torch

        if not torch.cuda.is_available():
            results.error(
                "cuda",
                f"torch={torch.__version__}, compiled CUDA={torch.version.cuda}, "
                "torch.cuda.is_available() is False",
            )
            return
        device = torch.device(requested_device)
        index = device.index if device.index is not None else torch.cuda.current_device()
        if index >= torch.cuda.device_count():
            results.error(
                "cuda", f"requested {requested_device}; count={torch.cuda.device_count()}"
            )
            return
        probe = torch.ones((64, 64), device=device)
        _ = probe @ probe
        torch.cuda.synchronize(device)
        name = torch.cuda.get_device_name(index)
        total = torch.cuda.get_device_properties(index).total_memory
        results.ok(
            "cuda",
            f"{requested_device}={name}, memory={total / 2**30:.2f} GiB, "
            f"torch={torch.__version__}, compiled CUDA={torch.version.cuda}",
        )
    except Exception as exc:
        results.error("cuda", f"allocation/probe failed: {type(exc).__name__}: {exc}")

    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        results.ok("nvidia_smi", completed.stdout.strip().replace("\n", " | "))
    except (OSError, subprocess.SubprocessError) as exc:
        results.warn("nvidia_smi", str(exc))


def check_ollama(
    results: Results,
    model: str | None,
    port: int | None,
    *,
    preload: bool,
) -> None:
    if model is None or port is None:
        results.error("ollama", "cannot test service because engine config is invalid")
        return
    url = f"http://127.0.0.1:{port}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            payload = json.load(response)
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        results.error("ollama", f"cannot reach {url}: {exc}")
        return
    names = {
        str(item.get("name") or item.get("model"))
        for item in payload.get("models", [])
        if item.get("name") or item.get("model")
    }
    if model not in names:
        results.error(
            "ollama",
            f"service reachable at {url}, but {model!r} is absent; installed={sorted(names)}",
        )
        return
    else:
        results.ok("ollama", f"{url}, model={model}")
    if not preload:
        return

    preload_url = f"http://127.0.0.1:{port}/api/generate"
    request = urllib.request.Request(
        preload_url,
        data=json.dumps(
            {
                "model": model,
                "prompt": "",
                "stream": False,
                "keep_alive": -1,
            }
        ).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            preload_payload = json.load(response)
        load_duration_ns = preload_payload.get("load_duration")
        results.ok(
            "ollama_preload",
            f"model kept resident before measurement; load_duration_ns={load_duration_ns}",
        )
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        results.error("ollama_preload", f"cannot preload {model!r}: {exc}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--repo", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--pyg-device", default="cuda:0")
    parser.add_argument("--skip-ollama", action="store_true")
    parser.add_argument(
        "--preload-ollama",
        action="store_true",
        help="Load the configured model before benchmark timing and keep it resident.",
    )
    parser.add_argument("--allow-nonreference-data", action="store_true")
    parser.add_argument("--json-output", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    repo = args.repo.expanduser().resolve()
    workspace = args.workspace.expanduser().resolve()
    results = Results()

    check_python_and_source(results, repo)
    model, port = check_config(results, workspace)
    check_dataset(results, workspace, args.allow_nonreference_data)
    check_embedding_cache(results, workspace)
    check_cuda(results, args.pyg_device)
    if args.skip_ollama:
        results.warn("ollama", "service check skipped by --skip-ollama")
    else:
        check_ollama(results, model, port, preload=args.preload_ollama)

    report: dict[str, Any] = {
        "status": "failed" if results.errors else "ready",
        "errors": results.errors,
        "warnings": results.warnings,
        "repo": str(repo),
        "workspace": str(workspace),
        "python": sys.executable,
        "checks": [asdict(check) for check in results.checks],
    }
    if args.json_output is not None:
        output = args.json_output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    for check in results.checks:
        print(f"[{check.status.upper():7}] {check.name}: {check.detail}")
    print(
        f"PREFLIGHT_STATUS={report['status']} errors={results.errors} "
        f"warnings={results.warnings}"
    )
    return 1 if results.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
