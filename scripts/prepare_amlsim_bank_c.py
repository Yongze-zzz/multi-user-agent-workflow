#!/usr/bin/env python3
"""Prepare the official AMLSim v2.1 ``bank_c`` graph for YiGraph.

The official archive stores ``bank_c`` in an older column layout, while the
same rows also occur in the canonical ``bank_mixed`` account and transaction
files.  This adapter selects those canonical rows by account/transaction ID,
validates the one-to-one mapping, and emits YiGraph-compatible CSV files.

The source archive is never modified or extracted in place.  A provenance
manifest with source/output checksums and row counts is written beside the
generated CSV files.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import tempfile
import zipfile
from contextlib import contextmanager
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import BinaryIO, Dict, Iterator, Mapping, Sequence, TextIO, Tuple


OFFICIAL_SOURCE_URL = (
    "https://www.dropbox.com/scl/fo/7g35w7wk7gglve627we3k/"
    "AHW14mRu8j3Xzp-CBFOd0Ic/banks/v2.1"
    "?rlkey=6ksx339ac9117onfx3l0g3fji&dl=1"
)
OFFICIAL_ARCHIVE_SHA256 = (
    "e36015be8c728dc0acdc437aa7ab494fdc24d3289c0090673b07de31ac12a5fa"
)
EXPECTED_ACCOUNT_COUNT = 10_000
EXPECTED_TRANSACTION_COUNT = 222_260

BANK_C_ACCOUNTS_MEMBER = "data/bank_c/accounts.csv.gz"
BANK_C_TRANSACTIONS_MEMBER = "data/bank_c/tx.csv.gz"
MIXED_ACCOUNTS_MEMBER = "data/bank_mixed/accounts.csv.gz"
MIXED_TRANSACTIONS_MEMBER = "data/bank_mixed/transactions.csv.gz"

BANK_C_ACCOUNT_COLUMNS = {"ACCOUNT_ID", "init_balance", "isSar"}
BANK_C_TRANSACTION_COLUMNS = {
    "TXN_ID",
    "ACCOUNT_ID",
    "COUNTER_PARTY_ACCOUNT_NUM",
    "TXN_SOURCE_TYPE_CODE",
    "TXN_AMOUNT_ORIG",
}
CANONICAL_ACCOUNT_COLUMNS = {
    "acct_id",
    "prior_sar_count",
    "initial_deposit",
    "bank_id",
}
CANONICAL_TRANSACTION_COLUMNS = {
    "tran_id",
    "orig_acct",
    "bene_acct",
    "tx_type",
    "base_amt",
    "tran_timestamp",
    "is_sar",
    "alert_id",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_bool(value: object) -> bool:
    normalized = str(value).strip().lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise ValueError(f"Unsupported boolean value: {value!r}")


def normalize_decimal(value: object) -> Decimal:
    try:
        return Decimal(str(value).strip()).normalize()
    except InvalidOperation as exc:
        raise ValueError(f"Unsupported decimal value: {value!r}") from exc


def require_columns(
    fieldnames: Sequence[str] | None,
    required: set[str],
    member_name: str,
) -> list[str]:
    if not fieldnames:
        raise ValueError(f"CSV member has no header: {member_name}")
    missing = required.difference(fieldnames)
    if missing:
        raise ValueError(
            f"CSV member {member_name} is missing required columns: "
            f"{sorted(missing)}"
        )
    return list(fieldnames)


@contextmanager
def open_gzip_csv_member(
    archive: zipfile.ZipFile,
    member_name: str,
) -> Iterator[csv.DictReader]:
    try:
        compressed: BinaryIO = archive.open(member_name)
    except KeyError as exc:
        raise ValueError(f"Archive is missing member: {member_name}") from exc

    with compressed:
        with gzip.GzipFile(fileobj=compressed) as gzip_stream:
            with io.TextIOWrapper(
                gzip_stream,
                encoding="utf-8-sig",
                newline="",
            ) as text_stream:
                yield csv.DictReader(text_stream)


def _temporary_csv(output_dir: Path, stem: str) -> Tuple[Path, TextIO]:
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        prefix=f".{stem}.",
        suffix=".tmp",
        dir=output_dir,
        delete=False,
    )
    return Path(handle.name), handle


def _write_json_atomic(path: Path, value: Mapping[str, object]) -> None:
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        prefix=f".{path.stem}.",
        suffix=".tmp",
        dir=path.parent,
        delete=False,
    )
    temporary_path = Path(handle.name)
    try:
        with handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def prepare_bank_c(
    archive_path: Path,
    output_dir: Path,
    *,
    expected_sha256: str | None = OFFICIAL_ARCHIVE_SHA256,
    expected_account_count: int = EXPECTED_ACCOUNT_COUNT,
    expected_transaction_count: int = EXPECTED_TRANSACTION_COUNT,
    overwrite: bool = False,
) -> Dict[str, object]:
    """Validate and adapt the official AMLSim v2.1 bank_c files."""

    archive_path = archive_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not archive_path.is_file():
        raise FileNotFoundError(f"AMLSim archive not found: {archive_path}")

    archive_sha256 = file_sha256(archive_path)
    if expected_sha256 and archive_sha256.lower() != expected_sha256.lower():
        raise ValueError(
            "AMLSim archive checksum mismatch: "
            f"expected={expected_sha256}, actual={archive_sha256}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    accounts_path = output_dir / "accounts.csv"
    transactions_path = output_dir / "transactions.csv"
    manifest_path = output_dir / "source_manifest.json"
    existing = [
        path
        for path in (accounts_path, transactions_path, manifest_path)
        if path.exists()
    ]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing prepared files without --force: "
            + ", ".join(str(path) for path in existing)
        )

    account_temp_path: Path | None = None
    transaction_temp_path: Path | None = None
    try:
        with zipfile.ZipFile(archive_path) as archive:
            source_account_sar: Dict[str, bool] = {}
            source_initial_deposit: Dict[str, Decimal] = {}
            with open_gzip_csv_member(
                archive, BANK_C_ACCOUNTS_MEMBER
            ) as reader:
                require_columns(
                    reader.fieldnames,
                    BANK_C_ACCOUNT_COLUMNS,
                    BANK_C_ACCOUNTS_MEMBER,
                )
                for row in reader:
                    account_id = row["ACCOUNT_ID"].strip()
                    if account_id in source_account_sar:
                        raise ValueError(
                            f"Duplicate bank_c account ID: {account_id}"
                        )
                    source_account_sar[account_id] = normalize_bool(row["isSar"])
                    source_initial_deposit[account_id] = normalize_decimal(
                        row["init_balance"]
                    )

            source_transactions: Dict[
                str, Tuple[str, str, str, Decimal]
            ] = {}
            endpoint_ids: set[str] = set()
            with open_gzip_csv_member(
                archive, BANK_C_TRANSACTIONS_MEMBER
            ) as reader:
                require_columns(
                    reader.fieldnames,
                    BANK_C_TRANSACTION_COLUMNS,
                    BANK_C_TRANSACTIONS_MEMBER,
                )
                for row in reader:
                    transaction_id = row["TXN_ID"].strip()
                    if transaction_id in source_transactions:
                        raise ValueError(
                            f"Duplicate bank_c transaction ID: {transaction_id}"
                        )
                    origin = row["ACCOUNT_ID"].strip()
                    beneficiary = row["COUNTER_PARTY_ACCOUNT_NUM"].strip()
                    endpoint_ids.update((origin, beneficiary))
                    source_transactions[transaction_id] = (
                        origin,
                        beneficiary,
                        row["TXN_SOURCE_TYPE_CODE"].strip(),
                        normalize_decimal(row["TXN_AMOUNT_ORIG"]),
                    )

            unknown_endpoints = endpoint_ids.difference(source_account_sar)
            if unknown_endpoints:
                sample = sorted(unknown_endpoints)[:10]
                raise ValueError(
                    "bank_c transactions reference unknown accounts: "
                    f"count={len(unknown_endpoints)}, sample={sample}"
                )
            if len(source_account_sar) != expected_account_count:
                raise ValueError(
                    "Unexpected bank_c account count: "
                    f"expected={expected_account_count}, "
                    f"actual={len(source_account_sar)}"
                )
            if len(source_transactions) != expected_transaction_count:
                raise ValueError(
                    "Unexpected bank_c transaction count: "
                    f"expected={expected_transaction_count}, "
                    f"actual={len(source_transactions)}"
                )

            account_temp_path, account_handle = _temporary_csv(
                output_dir, "accounts.csv"
            )
            selected_accounts: set[str] = set()
            with account_handle:
                with open_gzip_csv_member(
                    archive, MIXED_ACCOUNTS_MEMBER
                ) as reader:
                    account_fields = require_columns(
                        reader.fieldnames,
                        CANONICAL_ACCOUNT_COLUMNS,
                        MIXED_ACCOUNTS_MEMBER,
                    )
                    writer = csv.DictWriter(account_handle, fieldnames=account_fields)
                    writer.writeheader()
                    for row in reader:
                        account_id = row["acct_id"].strip()
                        if account_id not in source_account_sar:
                            continue
                        if account_id in selected_accounts:
                            raise ValueError(
                                "Duplicate canonical account ID: "
                                f"{account_id}"
                            )
                        if normalize_bool(row["prior_sar_count"]) != (
                            source_account_sar[account_id]
                        ):
                            raise ValueError(
                                "SAR label mismatch for account "
                                f"{account_id}"
                            )
                        if normalize_decimal(row["initial_deposit"]) != (
                            source_initial_deposit[account_id]
                        ):
                            raise ValueError(
                                "Initial-deposit mismatch for account "
                                f"{account_id}"
                            )
                        if row["bank_id"].strip() != "bank_c":
                            raise ValueError(
                                f"Account {account_id} is not in bank_c"
                            )
                        # Explicitly normalize the YiGraph node-classification
                        # label instead of depending on CSV boolean spelling.
                        row["prior_sar_count"] = (
                            "true" if source_account_sar[account_id] else "false"
                        )
                        writer.writerow(row)
                        selected_accounts.add(account_id)

            missing_accounts = set(source_account_sar).difference(selected_accounts)
            if missing_accounts:
                raise ValueError(
                    "Canonical bank_mixed accounts are missing bank_c IDs: "
                    f"count={len(missing_accounts)}, "
                    f"sample={sorted(missing_accounts)[:10]}"
                )

            transaction_temp_path, transaction_handle = _temporary_csv(
                output_dir, "transactions.csv"
            )
            selected_transactions: set[str] = set()
            sar_transaction_count = 0
            with transaction_handle:
                with open_gzip_csv_member(
                    archive, MIXED_TRANSACTIONS_MEMBER
                ) as reader:
                    transaction_fields = require_columns(
                        reader.fieldnames,
                        CANONICAL_TRANSACTION_COLUMNS,
                        MIXED_TRANSACTIONS_MEMBER,
                    )
                    writer = csv.DictWriter(
                        transaction_handle,
                        fieldnames=transaction_fields,
                    )
                    writer.writeheader()
                    for row in reader:
                        transaction_id = row["tran_id"].strip()
                        source_row = source_transactions.get(transaction_id)
                        if source_row is None:
                            continue
                        if transaction_id in selected_transactions:
                            raise ValueError(
                                "Duplicate canonical transaction ID: "
                                f"{transaction_id}"
                            )
                        expected_origin, expected_beneficiary, expected_type, (
                            expected_amount
                        ) = source_row
                        actual_mapping = (
                            row["orig_acct"].strip(),
                            row["bene_acct"].strip(),
                            row["tx_type"].strip(),
                            normalize_decimal(row["base_amt"]),
                        )
                        expected_mapping = (
                            expected_origin,
                            expected_beneficiary,
                            expected_type,
                            expected_amount,
                        )
                        if actual_mapping != expected_mapping:
                            raise ValueError(
                                "Canonical transaction mapping mismatch for "
                                f"transaction {transaction_id}: "
                                f"expected={expected_mapping}, "
                                f"actual={actual_mapping}"
                            )
                        if (
                            row["orig_acct"].strip() not in source_account_sar
                            or row["bene_acct"].strip()
                            not in source_account_sar
                        ):
                            raise ValueError(
                                "Canonical transaction crosses bank_c boundary: "
                                f"{transaction_id}"
                            )
                        if normalize_bool(row["is_sar"]):
                            sar_transaction_count += 1
                        writer.writerow(row)
                        selected_transactions.add(transaction_id)

            missing_transactions = set(source_transactions).difference(
                selected_transactions
            )
            if missing_transactions:
                raise ValueError(
                    "Canonical bank_mixed transactions are missing bank_c IDs: "
                    f"count={len(missing_transactions)}, "
                    f"sample={sorted(missing_transactions)[:10]}"
                )

        account_output_sha256 = file_sha256(account_temp_path)
        transaction_output_sha256 = file_sha256(transaction_temp_path)
        os.replace(account_temp_path, accounts_path)
        account_temp_path = None
        os.replace(transaction_temp_path, transactions_path)
        transaction_temp_path = None
        accounts_path.chmod(0o644)
        transactions_path.chmod(0o644)

        manifest: Dict[str, object] = {
            "dataset": "AMLSimBankC",
            "source": {
                "name": "IBM AMLSim v2.1 bank_c",
                "url": OFFICIAL_SOURCE_URL,
                "archive_path": str(archive_path),
                "archive_bytes": archive_path.stat().st_size,
                "archive_sha256": archive_sha256,
                "members": {
                    "bank_c_accounts": BANK_C_ACCOUNTS_MEMBER,
                    "bank_c_transactions": BANK_C_TRANSACTIONS_MEMBER,
                    "canonical_accounts": MIXED_ACCOUNTS_MEMBER,
                    "canonical_transactions": MIXED_TRANSACTIONS_MEMBER,
                },
            },
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mapping": {
                "node_id": "ACCOUNT_ID -> acct_id",
                "node_label": "isSar -> prior_sar_count",
                "edge_id": "TXN_ID -> tran_id",
                "edge_source": "ACCOUNT_ID -> orig_acct",
                "edge_target": (
                    "COUNTER_PARTY_ACCOUNT_NUM -> bene_acct"
                ),
            },
            "statistics": {
                "vertices": len(source_account_sar),
                "edges": len(source_transactions),
                "vertices_with_edges": len(endpoint_ids),
                "isolated_vertices": len(source_account_sar) - len(endpoint_ids),
                "sar_vertices": sum(source_account_sar.values()),
                "sar_edges": sar_transaction_count,
                "unknown_edge_endpoints": 0,
            },
            "outputs": {
                "accounts": {
                    "path": str(accounts_path),
                    "rows": len(source_account_sar),
                    "sha256": account_output_sha256,
                },
                "transactions": {
                    "path": str(transactions_path),
                    "rows": len(source_transactions),
                    "sha256": transaction_output_sha256,
                },
            },
        }
        _write_json_atomic(manifest_path, manifest)
        manifest_path.chmod(0o644)
        manifest["manifest_path"] = str(manifest_path)
        return manifest
    finally:
        if account_temp_path is not None:
            account_temp_path.unlink(missing_ok=True)
        if transaction_temp_path is not None:
            transaction_temp_path.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    runtime_root = Path(
        os.environ.get("YIGRAPH_HOME", Path.home() / ".yigraph")
    ).expanduser()
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the official AMLSim v2.1 bank_c dataset for YiGraph."
        )
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=(
            runtime_root
            / "datasets/raw_sources/AMLSim-v2.1/v2.1.zip"
        ),
        help="Path to the untouched official v2.1.zip archive.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(runtime_root / "datasets/data/AMLSimBankC/graph"),
        help="Directory for adapted accounts.csv and transactions.csv.",
    )
    parser.add_argument(
        "--expected-sha256",
        default=OFFICIAL_ARCHIVE_SHA256,
        help="Expected source archive SHA-256 (empty string disables check).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Atomically replace an existing prepared dataset.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    manifest = prepare_bank_c(
        args.archive,
        args.output_dir,
        expected_sha256=args.expected_sha256 or None,
        overwrite=args.force,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
