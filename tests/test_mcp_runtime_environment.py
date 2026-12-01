from aag.computing_engine.mcp_client import _mcp_runtime_environment


def test_mcp_runtime_environment_forwards_cuda_controls(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    monkeypatch.setenv("OMP_WAIT_POLICY", "PASSIVE")
    monkeypatch.setenv("OMP_PLACES", "cores")
    monkeypatch.setenv("OMP_PROC_BIND", "spread")
    monkeypatch.setenv("YIGRAPH_NATIVE_EXECUTION", "cpu")
    monkeypatch.setenv("YIGRAPH_NATIVE_CPU_THREADS", "8")
    monkeypatch.setenv("YIGRAPH_NATIVE_MAX_CONCURRENT_GPU_OPS", "2")
    monkeypatch.setenv("YIGRAPH_MCP_CPU_EXECUTOR_WORKERS", "3")
    monkeypatch.setenv("YIGRAPH_MCP_GPU_EXECUTOR_WORKERS", "2")
    monkeypatch.setenv("YIGRAPH_PYG_CPU_THREADS", "6")
    monkeypatch.setenv("UNRELATED_SECRET", "must-not-be-forwarded")

    environment = _mcp_runtime_environment()

    assert environment["CUDA_VISIBLE_DEVICES"] == "2"
    assert environment["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert environment["OMP_NUM_THREADS"] == "4"
    assert environment["OMP_WAIT_POLICY"] == "PASSIVE"
    assert environment["OMP_PLACES"] == "cores"
    assert environment["OMP_PROC_BIND"] == "spread"
    assert environment["YIGRAPH_NATIVE_EXECUTION"] == "cpu"
    assert environment["YIGRAPH_NATIVE_CPU_THREADS"] == "8"
    assert environment["YIGRAPH_NATIVE_MAX_CONCURRENT_GPU_OPS"] == "2"
    assert environment["YIGRAPH_MCP_CPU_EXECUTOR_WORKERS"] == "3"
    assert environment["YIGRAPH_MCP_GPU_EXECUTOR_WORKERS"] == "2"
    assert environment["YIGRAPH_PYG_CPU_THREADS"] == "6"
    assert "UNRELATED_SECRET" not in environment
