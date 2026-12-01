"""In-process NetworkX tool transport for reproducible native experiments.

The public algorithm/tool contract is the same one used by GraphMCPClient.
Only the unreliable Python 3.13 stdio transport and JSON encoding are removed;
native CPU/GPU admission remains controlled by NativeGraphExecutor.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from aag.computing_engine.code_executor import DynamicCodeExecutor
from aag.computing_engine.native.backend import execute_native_algorithm
from aag.computing_engine.networkx_server.graph_computation_processor import (
    GraphComputationProcessor,
)
from aag.config.data_upload_config import DatasetConfig
from aag.reasoner.async_call import call_blocking_async
from aag.utils.stage_tracing import log_stage_event, stage_timer


logger = logging.getLogger(__name__)


class InProcessNetworkXClient:
    """Minimal async tool client backed by one process-local immutable graph."""

    def __init__(self) -> None:
        self.processor = GraphComputationProcessor()
        self.code_executor = DynamicCodeExecutor(timeout=120, auto_install=True)
        self.available_tools = {
            name: {"name": name}
            for name in (
                "run_initialize_graph_from_snapshot",
                "run_get_graph_info",
                "run_pagerank",
                "run_betweenness_centrality",
            )
        }

    async def connect(self) -> bool:
        logger.info("✅ In-process NetworkX tool transport ready")
        return True

    async def disconnect(self) -> None:
        self.processor.graph = None
        logger.info("👋 In-process NetworkX tool transport closed")

    async def list_tools(self):
        return list(self.available_tools.values())

    @staticmethod
    def _resolve_snapshot(snapshot_dir: str) -> tuple[Path, dict[str, Any]]:
        allowed_value = os.environ.get("YIGRAPH_GRAPH_SNAPSHOT_ROOT", "").strip()
        if not allowed_value:
            raise RuntimeError("YIGRAPH_GRAPH_SNAPSHOT_ROOT is required")
        allowed_root = Path(allowed_value).expanduser().resolve(strict=True)
        resolved = Path(snapshot_dir).expanduser().resolve(strict=True)
        if resolved != allowed_root and allowed_root not in resolved.parents:
            raise ValueError("snapshot_dir is outside YIGRAPH_GRAPH_SNAPSHOT_ROOT")
        manifest = json.loads(
            (resolved / "manifest.json").read_text(encoding="utf-8")
        )
        if manifest.get("format") != "yigraph-indexed-edge-snapshot-v1":
            raise ValueError("unsupported graph snapshot format")
        return resolved, manifest

    def _initialize_snapshot(
        self,
        snapshot_dir: str,
        dataset_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        service_started_ns = time.time_ns()
        service_started = time.perf_counter()
        resolved, manifest = self._resolve_snapshot(snapshot_dir)
        load_started = time.perf_counter()
        sources = np.load(resolved / "sources.npy", mmap_mode="r", allow_pickle=False)
        targets = np.load(resolved / "targets.npy", mmap_mode="r", allow_pickle=False)
        vertex_count = int(manifest["vertex_count"])
        edge_count = int(manifest["edge_count"])
        if sources.shape != (edge_count,) or targets.shape != (edge_count,):
            raise ValueError("snapshot array shapes do not match the manifest")
        snapshot_load_wall_s = time.perf_counter() - load_started

        config = DatasetConfig.from_dict(dataset_config)
        directed = config.schema.graph_structure.directed
        multiedge = config.schema.graph_structure.multigraph
        if bool(manifest["directed"]) != directed:
            raise ValueError("snapshot directedness does not match dataset_config")
        if bool(manifest["multiedge"]) != multiedge:
            raise ValueError("snapshot multiedge setting does not match dataset_config")
        build_started = time.perf_counter()
        self.processor.create_graph_from_indexed_edges(
            vertex_count,
            sources,
            targets,
            directed,
            multiedge,
        )
        build_wall_s = time.perf_counter() - build_started
        info_started = time.perf_counter()
        info = self.processor.get_graph_info()
        info_wall_s = time.perf_counter() - info_started
        service_ended_ns = time.time_ns()
        return {
            "algorithm": "initialize_graph_from_snapshot",
            "success": True,
            "result": info,
            "summary": "Graph initialized from a compact local snapshot",
            "engine": "networkx",
            "device": "cpu",
            "execution_transport": "in_process",
            "worker_pid": os.getpid(),
            "vertex_count": vertex_count,
            "edge_count": edge_count,
            "graph_snapshot_load_wall_s": round(snapshot_load_wall_s, 6),
            "graph_decode_wall_s": 0.0,
            "graph_build_wall_s": round(build_wall_s, 6),
            "graph_info_wall_s": round(info_wall_s, 6),
            "graph_initialize_service_wall_s": round(
                time.perf_counter() - service_started, 6
            ),
            "server_service_started_ns": service_started_ns,
            "server_service_ended_ns": service_ended_ns,
        }

    def _execute_native(self, tool_name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if self.processor.graph is None:
            raise RuntimeError("Graph not initialized")
        algorithm = tool_name.removeprefix("run_")
        service_started_ns = time.time_ns()
        service_started = time.perf_counter()
        process_started = time.process_time()
        execution = execute_native_algorithm(
            algorithm,
            self.processor.graph,
            arguments,
        )
        if execution is None:
            raise RuntimeError(
                f"frozen in-process experiment has no native implementation for {algorithm}"
            )
        service_ended_ns = time.time_ns()
        metrics = dict(execution.metrics)
        response: Dict[str, Any] = {
            "algorithm": tool_name,
            "success": True,
            "result": execution.value,
            "summary": f"'{tool_name}' executed successfully",
            "execution_transport": "in_process",
            "worker_pid": metrics.get("native_worker_pid", os.getpid()),
            "result_serialization_items": len(execution.value),
            "result_python_serialize_wall_s": 0.0,
            "json_encode_wall_s": 0.0,
            "json_response_bytes": 0,
            "client_json_parse_wall_s": 0.0,
            "mcp_response_bytes": 0,
            "mcp_round_trip_s": 0.0,
            "server_service_started_ns": service_started_ns,
            "server_service_ended_ns": service_ended_ns,
            "server_pre_encode_wall_s": round(
                time.perf_counter() - service_started, 6
            ),
            "host_process_s": round(time.process_time() - process_started, 6),
            **metrics,
        }
        if metrics.get("execution_backend") == "native_cuda":
            response["task_wall_s"] = metrics.get("native_service_wall_s", 0.0)
            response["device"] = "cuda"
        else:
            response["cpu_kernel_wall_s"] = metrics.get(
                "native_kernel_wall_s", 0.0
            )
            response["cpu_kernel_process_s"] = response["host_process_s"]
            response["device"] = "cpu"
        return response

    @staticmethod
    def _log_initialize_metrics(tool_name: str, response: Dict[str, Any]) -> None:
        log_stage_event(
            logger,
            "metric",
            "graph.initialize_service_metrics",
            tool=tool_name,
            algorithm=response.get("algorithm"),
            engine=response.get("engine"),
            device=response.get("device"),
            execution_transport="in_process",
            worker_pid=response.get("worker_pid"),
            vertex_count=response.get("vertex_count"),
            edge_count=response.get("edge_count"),
            graph_snapshot_load_wall_s=response.get("graph_snapshot_load_wall_s"),
            graph_build_wall_s=response.get("graph_build_wall_s"),
            graph_info_wall_s=response.get("graph_info_wall_s"),
            graph_initialize_service_wall_s=response.get(
                "graph_initialize_service_wall_s"
            ),
            client_to_service_start_s=0.0,
            service_to_client_resume_s=0.0,
            mcp_round_trip_s=0.0,
        )

    @staticmethod
    def _log_kernel_metrics(tool_name: str, response: Dict[str, Any]) -> None:
        metric_names = (
            "device", "worker_pid", "execution_transport", "execution_backend",
            "native_operator", "native_threads", "native_kernel_wall_s",
            "native_service_wall_s", "native_score_finalize_wall_s",
            "native_execution_started_ns", "native_execution_ended_ns",
            "native_worker_pid", "native_worker_tid", "native_worker_thread",
            "native_graph_conversion_wall_s", "native_graph_cache_hit",
            "native_build_wall_s", "native_admission_wait_s",
            "native_admission_limit", "native_admission_resource",
            "native_library", "native_iterations", "gpu_graph_h2d_ms",
            "gpu_graph_h2d_bytes", "gpu_kernel_ms", "gpu_result_d2h_ms",
            "gpu_result_d2h_bytes", "gpu_result_d2h_reduced", "task_wall_s",
            "host_process_s", "cpu_kernel_wall_s", "cpu_kernel_process_s",
            "native_result_mode_requested", "native_result_mode_effective",
            "native_full_result_items", "native_returned_items",
            "native_result_conversion_items", "native_result_conversion_wall_s",
            "native_topk_k", "native_topk_selection_wall_s",
            "native_topk_location", "native_topk_operation_count",
            "native_graph_algorithm_call_count", "result_serialization_items",
            "result_python_serialize_wall_s", "json_encode_wall_s",
            "json_response_bytes", "client_json_parse_wall_s",
            "mcp_response_bytes", "mcp_round_trip_s",
        )
        metrics = {name: response[name] for name in metric_names if name in response}
        log_stage_event(
            logger,
            "metric",
            "compute.kernel_metrics",
            tool=tool_name,
            algorithm=response.get("algorithm"),
            **metrics,
        )

    async def call_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        post_processing_code: Optional[str] = None,
        global_graph: Any = None,
        validate: bool = True,
    ) -> Dict[str, Any]:
        del validate
        with stage_timer(
            logger,
            "inprocess.wait",
            tool=tool_name,
            execution_transport="in_process",
        ):
            if tool_name == "run_initialize_graph_from_snapshot":
                response = await call_blocking_async(
                    self._initialize_snapshot,
                    arguments["snapshot_dir"],
                    arguments["dataset_config"],
                )
                self._log_initialize_metrics(tool_name, response)
            elif tool_name == "run_get_graph_info":
                info = await call_blocking_async(self.processor.get_graph_info)
                response = {
                    "algorithm": "get_graph_info",
                    "success": bool(info),
                    "result": info,
                    "summary": "Graph information",
                    "execution_transport": "in_process",
                }
            elif tool_name in {"run_pagerank", "run_betweenness_centrality"}:
                response = await call_blocking_async(
                    self._execute_native,
                    tool_name,
                    arguments,
                )
                self._log_kernel_metrics(tool_name, response)
            else:
                raise ValueError(f"unsupported in-process tool: {tool_name}")

        if post_processing_code:
            processed = await call_blocking_async(
                self.code_executor.execute,
                post_processing_code,
                response.get("result"),
                global_graph=global_graph,
            )
            response["result"] = processed
            response["summary"] += " (Local post-processing applied)"
        return response
