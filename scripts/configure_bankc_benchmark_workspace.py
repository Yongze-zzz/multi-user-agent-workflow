#!/usr/bin/env python3
"""Create/configure a reproducible YiGraph workspace for the BankC benchmark.

The command is deliberately idempotent.  Existing dataset files are never
replaced unless ``--force-dataset`` is supplied, and a changed engine config is
backed up once before it is rewritten.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REFERENCE_FILES = {
    "accounts.csv": {
        "sha256": "8f98c512df9082d62dac4ef533b49f36df821b41a650eba8faf3ca0447b3b759",
        "rows": 10_000,
    },
    "transactions.csv": {
        "sha256": "185ed8ef9d6c081a6eeecc03b31510fbf7ff9ef6b7c4cfbb71138bf0065d0ec5",
        "rows": 222_260,
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def csv_data_rows(path: Path) -> int:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        try:
            next(reader)
        except StopIteration:
            return 0
        return sum(1 for _ in reader)


def atomic_yaml_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with handle:
            yaml.safe_dump(value, handle, sort_keys=False, allow_unicode=True)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def copy_dataset_file(source: Path, destination: Path, force: bool) -> None:
    if destination.exists():
        if sha256(source) == sha256(destination):
            return
        if not force:
            raise FileExistsError(
                f"Refusing to replace different dataset file without "
                f"--force-dataset: {destination}"
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="wb",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
        delete=False,
    )
    temporary = Path(handle.name)
    try:
        with source.open("rb") as input_stream, handle:
            shutil.copyfileobj(input_stream, handle, length=1024 * 1024)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def validate_reference_dataset(graph_dir: Path, allow_nonreference: bool) -> None:
    for name, expected in REFERENCE_FILES.items():
        path = graph_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"BankC dataset file is missing: {path}")
        actual_rows = csv_data_rows(path)
        actual_sha256 = sha256(path)
        if not allow_nonreference and (
            actual_rows != expected["rows"] or actual_sha256 != expected["sha256"]
        ):
            raise ValueError(
                f"Reference validation failed for {path}: rows={actual_rows} "
                f"sha256={actual_sha256}; expected rows={expected['rows']} "
                f"sha256={expected['sha256']}"
            )


def configure_engine(
    config_path: Path,
    *,
    ollama_model: str,
    ollama_port: int,
    embedding_model: str,
    embedding_device: str,
    final_answer_tokens: int,
) -> None:
    existing_text = config_path.read_text(encoding="utf-8")
    config = yaml.safe_load(existing_text) or {}
    config["version"] = str(config.get("version", "2.0.0"))
    config.setdefault("mode", "interactive")

    reasoner = config.setdefault("reasoner", {})
    llm = reasoner.setdefault("llm", {})
    llm["provider"] = "ollama"
    ollama = llm.setdefault("ollama", {})
    ollama.update(
        {
            "model_name": ollama_model,
            "device": "cpu",
            "port": ollama_port,
            "timeout": 150000,
            "final_answer_num_predict": final_answer_tokens,
        }
    )

    retrieval = config.setdefault("retrieval", {})
    embedding = retrieval.setdefault("embedding", {})
    embedding.update(
        {
            "model_name": embedding_model,
            "batch_size": int(embedding.get("batch_size", 20)),
            "device": embedding_device,
        }
    )
    database = retrieval.setdefault("database", {})
    database.setdefault("neo4j", {})["enabled"] = False

    rendered = yaml.safe_dump(config, sort_keys=False, allow_unicode=True)
    if rendered == existing_text:
        return
    backup = config_path.with_suffix(config_path.suffix + ".before-bankc-benchmark")
    if not backup.exists():
        shutil.copy2(config_path, backup)
    atomic_yaml_write(config_path, config)


def register_dataset(index_path: Path) -> None:
    index = yaml.safe_load(index_path.read_text(encoding="utf-8")) or {}
    datasets = index.setdefault("datasets", [])
    entry = {
        "id": "dataset_003",
        "name": "AMLSimBankC",
        "type": "graph",
        "description": (
            "IBM AMLSim v2.1 bank_c synthetic transaction graph "
            "(10K accounts, 222260 transactions)."
        ),
        "created_at": "2026-11-24 22:56:27",
        "updated_at": "2026-11-24 22:56:27",
        "status": "active",
        "data_path": "AMLSimBankC",
    }
    matches = [i for i, item in enumerate(datasets) if item.get("name") == "AMLSimBankC"]
    if matches:
        datasets[matches[0]] = entry
        for index_to_remove in reversed(matches[1:]):
            del datasets[index_to_remove]
    else:
        datasets.append(entry)
    atomic_yaml_write(index_path, index)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Initialize and configure a YiGraph AMLSimBankC benchmark workspace."
    )
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--prepared-data-dir", type=Path)
    parser.add_argument("--ollama-model", default="qwen2.5:1.5b-instruct")
    parser.add_argument("--ollama-port", type=int, default=60050)
    parser.add_argument("--embedding-model", default="BAAI/bge-large-en-v1.5")
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--final-answer-tokens", type=int, default=384)
    parser.add_argument("--force-dataset", action="store_true")
    parser.add_argument(
        "--allow-nonreference-data",
        action="store_true",
        help="Accept different BankC CSV row counts/checksums.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not 1 <= args.ollama_port <= 65535:
        raise ValueError("--ollama-port must be between 1 and 65535")
    if args.final_answer_tokens < 1:
        raise ValueError("--final-answer-tokens must be positive")

    from yigraph.workspace import init_workspace

    workspace = init_workspace(args.workspace)
    config_path = workspace / "config" / "engine_config.yaml"
    configure_engine(
        config_path,
        ollama_model=args.ollama_model,
        ollama_port=args.ollama_port,
        embedding_model=args.embedding_model,
        embedding_device=args.embedding_device,
        final_answer_tokens=args.final_answer_tokens,
    )

    graph_dir = workspace / "datasets" / "data" / "AMLSimBankC" / "graph"
    if args.prepared_data_dir is not None:
        source_dir = args.prepared_data_dir.expanduser().resolve()
        for name in ("accounts.csv", "transactions.csv", "source_manifest.json"):
            source = source_dir / name
            if name == "source_manifest.json" and not source.exists():
                continue
            if not source.is_file():
                raise FileNotFoundError(f"Prepared dataset file is missing: {source}")
            copy_dataset_file(source, graph_dir / name, args.force_dataset)

    if graph_dir.is_dir():
        validate_reference_dataset(graph_dir, args.allow_nonreference_data)
        schema_source = (
            PROJECT_ROOT
            / "scripts"
            / "resources"
            / "amlsim_bank_c_graph_schemas.yaml"
        )
        schema_destination = (
            workspace
            / "datasets"
            / "dataset_schemas"
            / "AMLSimBankC"
            / "graph_schemas.yaml"
        )
        copy_dataset_file(schema_source, schema_destination, args.force_dataset)
        register_dataset(workspace / "datasets" / "dataset_schemas" / "datasets.yaml")
        dataset_status = "validated and registered"
    else:
        dataset_status = "not installed (copy or prepare it before preflight)"

    for cache_dir in (
        workspace / "cache" / "llama_index",
        workspace / "cache" / "nltk",
    ):
        cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"WORKSPACE={workspace}")
    print(f"ENGINE_CONFIG={config_path}")
    print(f"BANKC_DATASET={dataset_status}")
    print(f"OLLAMA_MODEL={args.ollama_model}")
    print(f"OLLAMA_PORT={args.ollama_port}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
