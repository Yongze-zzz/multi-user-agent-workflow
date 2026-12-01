import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from scripts.run_natural_language_native_stress import (
    build_parser,
    validate_final_answer,
)
from scripts.amlsim_scaled_topology import (
    build_scaled_amlsim_graph,
    load_amlsim_topology_profile,
)
from aag.utils.parse_json import extract_json_from_response, strip_thinking_blocks


def test_final_answer_budget_defaults_above_qwen_thinking_only_response() -> None:
    args = build_parser().parse_args(["--output-dir", "/tmp/yigraph-test"])

    assert args.final_answer_num_predict == 384


@pytest.mark.parametrize(
    "result",
    ["", "Unable to generate answer.", "Unable to generate answer from the algorithm result."],
)
def test_empty_final_answer_fallback_is_a_failed_request(result: str) -> None:
    with pytest.raises(RuntimeError, match="final natural-language report was empty"):
        validate_final_answer(result)


def test_nonempty_final_answer_is_preserved() -> None:
    assert validate_final_answer("# Result\n\nTop accounts") == "# Result\n\nTop accounts"


def test_final_answer_rejects_error_text_returned_as_a_normal_string() -> None:
    with pytest.raises(RuntimeError):
        validate_final_answer(
            "❌ Graph query failed: Graph query engine not initialized"
        )


def _write_amlsim_fixture(tmp_path: Path) -> tuple[Path, Path]:
    accounts = tmp_path / "accounts.csv"
    transactions = tmp_path / "transactions.csv"
    accounts.write_text(
        "acct_id,prior_sar_count,bank_id\n"
        "10,false,bank_c\n"
        "11,true,bank_c\n"
        "12,false,bank_c\n"
        "13,false,bank_c\n",
        encoding="utf-8",
    )
    transactions.write_text(
        "tran_id,orig_acct,bene_acct\n"
        "1,10,11\n"
        "2,10,11\n"
        "3,11,12\n"
        "4,12,13\n"
        "5,13,10\n",
        encoding="utf-8",
    )
    return accounts, transactions


def test_amlsim_profile_counts_unique_account_pairs(tmp_path: Path) -> None:
    accounts, transactions = _write_amlsim_fixture(tmp_path)

    profile = load_amlsim_topology_profile(accounts, transactions)

    assert profile.account_count == 4
    assert profile.transaction_rows == 5
    assert profile.unique_account_pairs == 4
    assert profile.in_degree.tolist() == [1, 1, 1, 1]
    assert profile.out_degree.tolist() == [1, 1, 1, 1]


def test_scaled_amlsim_graph_is_deterministic_and_preserves_budget(tmp_path: Path) -> None:
    accounts, transactions = _write_amlsim_fixture(tmp_path)

    first, metadata = build_scaled_amlsim_graph(
        accounts,
        transactions,
        scale_factor=3,
        degree_multiplier=2,
        seed=7,
    )
    second, _ = build_scaled_amlsim_graph(
        accounts,
        transactions,
        scale_factor=3,
        degree_multiplier=2,
        seed=7,
    )

    assert len(first.vertices) == 12
    assert len(first.edges) == 24
    assert metadata["source_transaction_rows"] == 5
    assert metadata["source_unique_account_pairs"] == 4
    assert metadata["self_loops"] == 0
    assert [(edge.src, edge.dst) for edge in first.edges] == [
        (edge.src, edge.dst) for edge in second.edges
    ]
    assert all(edge.src != edge.dst for edge in first.edges)
    assert sum(vertex.properties["prior_sar_count"] for vertex in first.vertices) == 3


def test_amlsim_cli_defaults_to_single_million_account_profile() -> None:
    args = build_parser().parse_args(
        ["--graph-profile", "amlsim-bankc", "--output-dir", "/tmp/yigraph-test"]
    )

    assert args.amlsim_scale_factor == 100
    assert args.amlsim_degree_multiplier == 2


def test_qwen_thinking_is_removed_before_json_parsing() -> None:
    response = (
        '<think>schema example: {"type":"general"}</think>\n'
        '{"type":"graph","reason":"two graph algorithms"}'
    )

    assert strip_thinking_blocks(response) == (
        '{"type":"graph","reason":"two graph algorithms"}'
    )
    assert extract_json_from_response(response) == {
        "type": "graph",
        "reason": "two graph algorithms",
    }
