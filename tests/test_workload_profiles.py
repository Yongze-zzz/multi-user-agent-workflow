"""Fast validation for controlled long-running benchmark workload text."""

from scripts.workload_benchmark_common import (
    cpu_triple_centrality_workload,
    heavy_betweenness_gat_workload,
    stress_cpu_gpu_workload,
)


def test_cpu_triple_profile_names_three_exact_algorithms_and_four_steps():
    workload = cpu_triple_centrality_workload()

    assert workload.name == "cpu_triple_centrality_dag"
    assert workload.requires_pyg is False
    assert "four-step DAG" in workload.query
    assert "`betweenness_centrality`" in workload.query
    assert "`closeness_centrality`" in workload.query
    assert "`pagerank`" in workload.query
    assert "Do not rerun any graph algorithm" in workload.query


def test_stress_gpu_profile_records_tunable_real_training_parameters():
    workload = stress_cpu_gpu_workload(
        "cuda:0",
        gcn_epochs=750,
        gcn_hidden_channels=192,
        gcn_layers=4,
    )

    assert workload.name == "hybrid_cpu_gpu_stress_dag"
    assert workload.requires_pyg is True
    assert "4 GCN layers" in workload.query
    assert "192 hidden channels" in workload.query
    assert "750 epochs" in workload.query
    assert "device `cuda:0`" in workload.query
    assert "Do not rerun either graph algorithm" in workload.query


def test_heavy_betweenness_gat_profile_records_all_controlled_parameters():
    workload = heavy_betweenness_gat_workload(
        "cuda:1",
        betweenness_k=768,
        gat_epochs=240,
        gat_hidden_channels=192,
        gat_layers=3,
    )

    assert workload.name == "hybrid_betweenness_gat_dag"
    assert workload.requires_pyg is True
    assert "exactly a three-step DAG" in workload.query
    assert "`betweenness_centrality`" in workload.query
    assert "`k=768`" in workload.query
    assert "`normalized=True`" in workload.query
    assert "`weight=None`" in workload.query
    assert "`endpoints=False`" in workload.query
    assert "`seed=42`" in workload.query
    assert "`gat_node_classification`" in workload.query
    assert "3 GAT layers" in workload.query
    assert "192 hidden channels" in workload.query
    assert "240 epochs" in workload.query
    assert "device `cuda:1`" in workload.query
    assert "Do not rerun either graph algorithm" in workload.query
