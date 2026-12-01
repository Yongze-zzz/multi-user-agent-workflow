import csv
import gzip
import io
import json
import zipfile

import pytest

from scripts.prepare_amlsim_bank_c import (
    BANK_C_ACCOUNTS_MEMBER,
    BANK_C_TRANSACTIONS_MEMBER,
    MIXED_ACCOUNTS_MEMBER,
    MIXED_TRANSACTIONS_MEMBER,
    file_sha256,
    prepare_bank_c,
)


def _gzip_csv(fieldnames, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return gzip.compress(buffer.getvalue().encode("utf-8"))


def _build_fixture_archive(path):
    bank_c_accounts = [
        {"ACCOUNT_ID": "10", "init_balance": "100.00", "isSar": "False"},
        {"ACCOUNT_ID": "11", "init_balance": "200.00", "isSar": "True"},
    ]
    bank_c_transactions = [
        {
            "TXN_ID": "101",
            "ACCOUNT_ID": "10",
            "COUNTER_PARTY_ACCOUNT_NUM": "11",
            "TXN_SOURCE_TYPE_CODE": "TRANSFER",
            "TXN_AMOUNT_ORIG": "12.50",
        },
        {
            "TXN_ID": "102",
            "ACCOUNT_ID": "11",
            "COUNTER_PARTY_ACCOUNT_NUM": "10",
            "TXN_SOURCE_TYPE_CODE": "TRANSFER",
            "TXN_AMOUNT_ORIG": "7.00",
        },
    ]
    mixed_accounts = [
        {
            "acct_id": "9",
            "prior_sar_count": "false",
            "initial_deposit": "50.00",
            "bank_id": "bank_b",
        },
        {
            "acct_id": "10",
            "prior_sar_count": "false",
            "initial_deposit": "100.00",
            "bank_id": "bank_c",
        },
        {
            "acct_id": "11",
            "prior_sar_count": "true",
            "initial_deposit": "200.00",
            "bank_id": "bank_c",
        },
    ]
    mixed_transactions = [
        {
            "tran_id": "100",
            "orig_acct": "9",
            "bene_acct": "10",
            "tx_type": "TRANSFER",
            "base_amt": "1.00",
            "tran_timestamp": "2017-01-01T00:00:00Z",
            "is_sar": "False",
            "alert_id": "-1",
        },
        {
            "tran_id": "101",
            "orig_acct": "10",
            "bene_acct": "11",
            "tx_type": "TRANSFER",
            "base_amt": "12.50",
            "tran_timestamp": "2017-01-02T00:00:00Z",
            "is_sar": "False",
            "alert_id": "-1",
        },
        {
            "tran_id": "102",
            "orig_acct": "11",
            "bene_acct": "10",
            "tx_type": "TRANSFER",
            "base_amt": "7.00",
            "tran_timestamp": "2017-01-03T00:00:00Z",
            "is_sar": "True",
            "alert_id": "2",
        },
    ]

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            BANK_C_ACCOUNTS_MEMBER,
            _gzip_csv(bank_c_accounts[0], bank_c_accounts),
        )
        archive.writestr(
            BANK_C_TRANSACTIONS_MEMBER,
            _gzip_csv(bank_c_transactions[0], bank_c_transactions),
        )
        archive.writestr(
            MIXED_ACCOUNTS_MEMBER,
            _gzip_csv(mixed_accounts[0], mixed_accounts),
        )
        archive.writestr(
            MIXED_TRANSACTIONS_MEMBER,
            _gzip_csv(mixed_transactions[0], mixed_transactions),
        )


def test_prepare_bank_c_selects_and_validates_canonical_rows(tmp_path):
    archive_path = tmp_path / "v2.1.zip"
    output_dir = tmp_path / "prepared"
    _build_fixture_archive(archive_path)

    manifest = prepare_bank_c(
        archive_path,
        output_dir,
        expected_sha256=file_sha256(archive_path),
        expected_account_count=2,
        expected_transaction_count=2,
    )

    with (output_dir / "accounts.csv").open(newline="") as stream:
        accounts = list(csv.DictReader(stream))
    with (output_dir / "transactions.csv").open(newline="") as stream:
        transactions = list(csv.DictReader(stream))
    stored_manifest = json.loads(
        (output_dir / "source_manifest.json").read_text(encoding="utf-8")
    )

    assert [row["acct_id"] for row in accounts] == ["10", "11"]
    assert [row["prior_sar_count"] for row in accounts] == ["false", "true"]
    assert [row["tran_id"] for row in transactions] == ["101", "102"]
    assert manifest["statistics"] == {
        "vertices": 2,
        "edges": 2,
        "vertices_with_edges": 2,
        "isolated_vertices": 0,
        "sar_vertices": 1,
        "sar_edges": 1,
        "unknown_edge_endpoints": 0,
    }
    assert stored_manifest["outputs"]["accounts"]["rows"] == 2
    assert stored_manifest["outputs"]["transactions"]["rows"] == 2


def test_prepare_bank_c_rejects_unexpected_archive(tmp_path):
    archive_path = tmp_path / "v2.1.zip"
    _build_fixture_archive(archive_path)

    with pytest.raises(ValueError, match="checksum mismatch"):
        prepare_bank_c(
            archive_path,
            tmp_path / "prepared",
            expected_sha256="0" * 64,
            expected_account_count=2,
            expected_transaction_count=2,
        )
