"""Lazy native graph execution backend.

The Python side owns node identifiers and converts a NetworkX graph to one
stable CSR representation.  Compute-heavy operators cross a small C ABI and
run in OpenMP or CUDA without holding the Python GIL.  Unsupported parameter
combinations deliberately return ``None`` from :func:`execute_native_algorithm`
so the existing NetworkX implementation remains the correctness fallback.
"""

from __future__ import annotations

import ctypes
import hashlib
import logging
import os
import random
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import networkx as nx
import numpy as np

from aag.utils.path_utils import RUNTIME_ROOT

logger = logging.getLogger(__name__)

_SOURCE_DIR = Path(__file__).resolve().parent / "src"
_ERROR_CAPACITY = 4096
_INT64_POINTER = ctypes.POINTER(ctypes.c_int64)
_DOUBLE_POINTER = ctypes.POINTER(ctypes.c_double)
_UINT64_POINTER = ctypes.POINTER(ctypes.c_uint64)

_RESULT_MODE_PARAMETER = "yigraph_result_mode"
_TOP_K_PARAMETER = "yigraph_top_k"
_DEVICE_PARAMETER = "yigraph_device"


class NativeBackendUnavailable(RuntimeError):
    """Raised when a requested native toolchain or shared library is absent."""


@dataclass(frozen=True)
class NativeExecutionResult:
    value: Any
    metrics: dict[str, Any]


@dataclass(frozen=True)
class CSRGraph:
    nodes: tuple[Any, ...]
    offsets: np.ndarray
    neighbors: np.ndarray
    incoming_offsets: np.ndarray
    incoming_neighbors: np.ndarray
    directed: bool

    @classmethod
    def from_networkx(cls, graph: nx.Graph) -> "CSRGraph":
        nodes = tuple(graph.nodes)
        node_to_index = {node: index for index, node in enumerate(nodes)}
        offsets = np.zeros(len(nodes) + 1, dtype=np.int64)
        neighbor_parts: list[int] = []
        for index, node in enumerate(nodes):
            # NetworkX Multi(Graph/DiGraph) adjacency is keyed first by unique
            # neighbor, matching NetworkX's unweighted shortest-path behavior.
            neighbor_parts.extend(node_to_index[item] for item in graph[node])
            offsets[index + 1] = len(neighbor_parts)
        neighbors = np.ascontiguousarray(neighbor_parts, dtype=np.int64)

        incoming_parts: list[list[int]] = [[] for _ in nodes]
        for source in range(len(nodes)):
            for edge in range(int(offsets[source]), int(offsets[source + 1])):
                incoming_parts[int(neighbors[edge])].append(source)
        incoming_offsets = np.zeros(len(nodes) + 1, dtype=np.int64)
        flat_incoming: list[int] = []
        for index, sources in enumerate(incoming_parts):
            flat_incoming.extend(sources)
            incoming_offsets[index + 1] = len(flat_incoming)

        return cls(
            nodes=nodes,
            offsets=np.ascontiguousarray(offsets),
            neighbors=neighbors,
            incoming_offsets=np.ascontiguousarray(incoming_offsets),
            incoming_neighbors=np.ascontiguousarray(flat_incoming, dtype=np.int64),
            directed=graph.is_directed(),
        )


def _source_digest(*paths: Path) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _run_compiler(command: list[str]) -> float:
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        rendered = " ".join(command)
        raise NativeBackendUnavailable(
            f"native compiler failed ({rendered}):\n{completed.stdout.strip()}"
        )
    return elapsed


class NativeLibraryBuilder:
    """Build versioned standalone shared libraries into the runtime cache."""

    def __init__(self, cache_dir: Optional[Path] = None):
        configured = os.getenv("YIGRAPH_NATIVE_CACHE_DIR")
        self.cache_dir = Path(configured) if configured else (
            cache_dir or RUNTIME_ROOT / ".cache" / "native"
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def cpu_library(self) -> tuple[Path, float]:
        source = _SOURCE_DIR / "cpu_graph_ops.cpp"
        header = _SOURCE_DIR / "yigraph_native.h"
        digest = _source_digest(source, header)
        output = self.cache_dir / f"libyigraph_cpu_{digest}.so"
        if output.exists():
            return output, 0.0
        compiler = shutil.which(os.getenv("CXX", "g++"))
        if not compiler:
            raise NativeBackendUnavailable("g++ is required for native CPU operators")
        temporary = output.with_suffix(f"{output.suffix}.tmp-{os.getpid()}")
        command = [
            compiler,
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-shared",
            "-fopenmp",
            str(source),
            "-o",
            str(temporary),
        ]
        elapsed = _run_compiler(command)
        temporary.replace(output)
        return output, elapsed

    def cuda_library(self) -> tuple[Path, float]:
        source = _SOURCE_DIR / "cuda_graph_ops.cu"
        header = _SOURCE_DIR / "yigraph_native.h"
        digest = _source_digest(source, header)
        output = self.cache_dir / f"libyigraph_cuda_{digest}.so"
        if output.exists():
            return output, 0.0
        configured_compiler = os.getenv("NVCC")
        compiler = shutil.which(configured_compiler or "nvcc")
        if not compiler:
            cuda_home = os.getenv("CUDA_HOME")
            candidates = [
                Path(cuda_home) / "bin" / "nvcc" if cuda_home else None,
                Path("/usr/local/cuda/bin/nvcc"),
            ]
            compiler = next(
                (str(candidate) for candidate in candidates if candidate and candidate.is_file()),
                None,
            )
        if not compiler:
            raise NativeBackendUnavailable("nvcc is required for native CUDA operators")
        temporary = output.with_suffix(f"{output.suffix}.tmp-{os.getpid()}")
        architecture = os.getenv("YIGRAPH_CUDA_ARCH", "86")
        command = [
            compiler,
            "-O3",
            "-std=c++17",
            "--default-stream=per-thread",
            "--shared",
            "-Xcompiler=-fPIC",
            f"-gencode=arch=compute_{architecture},code=sm_{architecture}",
            str(source),
            "-o",
            str(temporary),
        ]
        elapsed = _run_compiler(command)
        temporary.replace(output)
        return output, elapsed


class _CpuLibrary:
    def __init__(self, builder: NativeLibraryBuilder):
        library_path, build_wall_s = builder.cpu_library()
        self.path = library_path
        self.build_wall_s = build_wall_s
        self.library = ctypes.CDLL(str(library_path))
        self.library.yigraph_cpu_version.restype = ctypes.c_char_p
        self.version = self.library.yigraph_cpu_version().decode("utf-8")

        self.library.yigraph_cpu_betweenness_unweighted.argtypes = [
            ctypes.c_int64,
            _INT64_POINTER,
            _INT64_POINTER,
            ctypes.c_int64,
            _INT64_POINTER,
            ctypes.c_int,
            ctypes.c_int,
            _DOUBLE_POINTER,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.library.yigraph_cpu_betweenness_unweighted.restype = ctypes.c_int

        self.library.yigraph_cpu_pagerank_unweighted.argtypes = [
            ctypes.c_int64,
            _INT64_POINTER,
            _INT64_POINTER,
            _INT64_POINTER,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            _DOUBLE_POINTER,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.library.yigraph_cpu_pagerank_unweighted.restype = ctypes.c_int

        self.library.yigraph_select_topk_stable.argtypes = [
            ctypes.c_int64,
            _DOUBLE_POINTER,
            ctypes.c_int64,
            _INT64_POINTER,
            _DOUBLE_POINTER,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.library.yigraph_select_topk_stable.restype = ctypes.c_int


class _CudaLibrary:
    def __init__(self, builder: NativeLibraryBuilder):
        library_path, build_wall_s = builder.cuda_library()
        self.path = library_path
        self.build_wall_s = build_wall_s
        self.library = ctypes.CDLL(str(library_path))
        self.library.yigraph_cuda_version.restype = ctypes.c_char_p
        self.version = self.library.yigraph_cuda_version().decode("utf-8")
        self.library.yigraph_cuda_pagerank_unweighted.argtypes = [
            ctypes.c_int64,
            _INT64_POINTER,
            _INT64_POINTER,
            _INT64_POINTER,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_int,
            _DOUBLE_POINTER,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
            _UINT64_POINTER,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            _UINT64_POINTER,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.library.yigraph_cuda_pagerank_unweighted.restype = ctypes.c_int
        self.library.yigraph_cuda_betweenness_unweighted.argtypes = [
            ctypes.c_int64,
            _INT64_POINTER,
            _INT64_POINTER,
            ctypes.c_int64,
            _INT64_POINTER,
            ctypes.c_int,
            ctypes.c_int,
            _DOUBLE_POINTER,
            ctypes.POINTER(ctypes.c_float),
            _UINT64_POINTER,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            _UINT64_POINTER,
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        self.library.yigraph_cuda_betweenness_unweighted.restype = ctypes.c_int


def _int64_pointer(value: np.ndarray) -> _INT64_POINTER:
    return value.ctypes.data_as(_INT64_POINTER)


def _double_pointer(value: np.ndarray) -> _DOUBLE_POINTER:
    return value.ctypes.data_as(_DOUBLE_POINTER)


def _result_request(parameters: Mapping[str, Any]) -> tuple[str, Optional[int]]:
    raw_mode = parameters.get(_RESULT_MODE_PARAMETER)
    mode = "full" if raw_mode is None else str(raw_mode).strip().lower()
    if mode not in {"full", "topk"}:
        raise ValueError(f"{_RESULT_MODE_PARAMETER} must be full or topk")
    if mode == "full":
        return mode, None
    raw_k = parameters.get(_TOP_K_PARAMETER)
    if not isinstance(raw_k, int) or isinstance(raw_k, bool) or raw_k < 0:
        raise ValueError(f"{_TOP_K_PARAMETER} must be a non-negative integer")
    return mode, raw_k


def _thread_count() -> int:
    raw = os.getenv("YIGRAPH_NATIVE_CPU_THREADS", "0").strip()
    try:
        value = int(raw)
    except ValueError as exception:
        raise ValueError("YIGRAPH_NATIVE_CPU_THREADS must be an integer") from exception
    if value < 0:
        raise ValueError("YIGRAPH_NATIVE_CPU_THREADS cannot be negative")
    return value


def _native_concurrency_limit() -> int:
    raw = os.getenv("YIGRAPH_NATIVE_MAX_CONCURRENT_OPS", "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError as exception:
            raise ValueError(
                "YIGRAPH_NATIVE_MAX_CONCURRENT_OPS must be a positive integer"
            ) from exception
        if value <= 0:
            raise ValueError("YIGRAPH_NATIVE_MAX_CONCURRENT_OPS must be positive")
        return value
    cpu_count = os.cpu_count() or 1
    threads_per_operator = _thread_count() or cpu_count
    return max(1, cpu_count // threads_per_operator)


def _native_gpu_concurrency_limit() -> int:
    raw = os.getenv("YIGRAPH_NATIVE_MAX_CONCURRENT_GPU_OPS", "1").strip()
    try:
        value = int(raw)
    except ValueError as exception:
        raise ValueError(
            "YIGRAPH_NATIVE_MAX_CONCURRENT_GPU_OPS must be a positive integer"
        ) from exception
    if value <= 0:
        raise ValueError("YIGRAPH_NATIVE_MAX_CONCURRENT_GPU_OPS must be positive")
    return value


class NativeGraphExecutor:
    """Process-local native operator runtime with cached graph conversion."""

    def __init__(self, cache_dir: Optional[Path] = None):
        self.builder = NativeLibraryBuilder(cache_dir)
        self._cpu: Optional[_CpuLibrary] = None
        self._cuda: Optional[_CudaLibrary] = None
        self._graph_object: Optional[nx.Graph] = None
        self._graph_shape: Optional[tuple[int, int]] = None
        self._csr: Optional[CSRGraph] = None
        self._lock = threading.RLock()
        self._cpu_admission_limit = _native_concurrency_limit()
        self._gpu_admission_limit = _native_gpu_concurrency_limit()
        # Fixed host workers are important: merely placing a semaphore around
        # calls made by arbitrary request threads lets every request thread
        # create and retain its own OpenMP team. Reusing these host workers also
        # reuses their OpenMP teams and bounds thread stacks across queue waves.
        self._cpu_workers = ThreadPoolExecutor(
            max_workers=self._cpu_admission_limit,
            thread_name_prefix="yigraph-native-cpu",
        )
        self._gpu_workers = ThreadPoolExecutor(
            max_workers=self._gpu_admission_limit,
            thread_name_prefix="yigraph-native-gpu",
        )

    def _cpu_library(self) -> _CpuLibrary:
        with self._lock:
            if self._cpu is None:
                self._cpu = _CpuLibrary(self.builder)
            return self._cpu

    def _cuda_library(self) -> _CudaLibrary:
        with self._lock:
            if self._cuda is None:
                self._cuda = _CudaLibrary(self.builder)
            return self._cuda

    def csr(self, graph: nx.Graph) -> tuple[CSRGraph, float, bool]:
        with self._lock:
            if (
                os.getenv("YIGRAPH_NATIVE_ASSUME_IMMUTABLE_GRAPH", "0")
                .strip()
                .lower()
                in {"1", "true", "yes", "on"}
                and self._graph_object is graph
                and self._csr is not None
            ):
                return self._csr, 0.0, True
        # NetworkX computes number_of_edges() by traversing its degree view.
        # Keep that mutation check for general callers; bypass it only under
        # the explicit immutable-graph contract used by preloaded experiments.
        shape = (graph.number_of_nodes(), graph.number_of_edges())
        with self._lock:
            if self._graph_object is graph and self._graph_shape == shape and self._csr:
                return self._csr, 0.0, True
            started = time.perf_counter()
            converted = CSRGraph.from_networkx(graph)
            elapsed = time.perf_counter() - started
            self._graph_object = graph
            self._graph_shape = shape
            self._csr = converted
            return converted, elapsed, False

    def clear_graph_cache(self) -> None:
        """Release cached Python graph/CSR storage between large datasets."""
        with self._lock:
            self._graph_object = None
            self._graph_shape = None
            self._csr = None

    def shutdown(self) -> None:
        """Join fixed admission workers after an isolated benchmark/runtime."""
        self._cpu_workers.shutdown(wait=True)
        self._gpu_workers.shutdown(wait=True)

    @staticmethod
    def _run_admitted(
        workers: ThreadPoolExecutor,
        operation,
    ) -> tuple[Any, float, float, int, int, int, int, str]:
        submitted = time.perf_counter()

        def run():
            admission_wait_s = time.perf_counter() - submitted
            started = time.perf_counter()
            started_ns = time.time_ns()
            result = operation()
            ended_ns = time.time_ns()
            return (
                result,
                time.perf_counter() - started,
                admission_wait_s,
                started_ns,
                ended_ns,
                os.getpid(),
                threading.get_native_id(),
                threading.current_thread().name,
            )

        return workers.submit(run).result()

    @staticmethod
    def _rescale_betweenness(
        output: np.ndarray,
        *,
        vertex_count: int,
        sources: np.ndarray,
        sampled: bool,
        normalized: bool,
        endpoints: bool,
        directed: bool,
    ) -> None:
        """Apply NetworkX 3.5+'s sampled-node-aware rescaling in place."""
        possible_nodes = vertex_count if endpoints else vertex_count - 1
        if possible_nodes < 2:
            return
        sampled_count = len(sources) if sampled else None
        source_count = possible_nodes if sampled_count is None else sampled_count
        if sampled_count is None or endpoints:
            if normalized:
                scale = 1.0 / (source_count * (possible_nodes - 1))
            else:
                correction = 1 if directed else 2
                scale = possible_nodes / (source_count * correction)
            output *= scale
            return

        source_mask = np.zeros(vertex_count, dtype=bool)
        source_mask[sources] = True
        if normalized:
            source_scale = (
                1.0 / ((source_count - 1) * (possible_nodes - 1))
                if source_count > 1
                else float("nan")
            )
            nonsource_scale = 1.0 / (source_count * (possible_nodes - 1))
        else:
            correction = 1 if directed else 2
            source_scale = (
                possible_nodes / ((source_count - 1) * correction)
                if source_count > 1
                else float("nan")
            )
            nonsource_scale = possible_nodes / (source_count * correction)
        output[source_mask] *= source_scale
        output[~source_mask] *= nonsource_scale

    def _materialize_scores(
        self,
        csr: CSRGraph,
        output: np.ndarray,
        *,
        result_mode: str,
        top_k: Optional[int],
    ) -> tuple[dict[Any, float], dict[str, Any]]:
        """Convert score storage to either a full mapping or compact C++ Top-K."""
        vertex_count = len(csr.nodes)
        metrics: dict[str, Any] = {
            "native_result_mode_requested": result_mode,
            "native_full_result_items": vertex_count,
            "native_graph_algorithm_call_count": 1,
            "native_topk_operation_count": 0,
        }
        if result_mode == "full":
            conversion_started = time.perf_counter()
            value = {
                node: float(output[index]) for index, node in enumerate(csr.nodes)
            }
            metrics.update(
                {
                    "native_result_mode_effective": "full",
                    "native_returned_items": len(value),
                    "native_result_conversion_items": len(value),
                    "native_result_conversion_wall_s": round(
                        time.perf_counter() - conversion_started, 6
                    ),
                    "native_topk_selection_wall_s": 0.0,
                    "native_topk_location": "none",
                }
            )
            return value, metrics

        assert top_k is not None
        selected_capacity = min(vertex_count, top_k)
        selection_started = time.perf_counter()
        # Python's current stable sort has no total ordering for NaN. Preserve
        # that exact legacy path instead of silently imposing a new order.
        nan_count = int(np.count_nonzero(np.isnan(output)))
        if nan_count:
            selection_wall_s = time.perf_counter() - selection_started
            conversion_started = time.perf_counter()
            value = {
                node: float(output[index]) for index, node in enumerate(csr.nodes)
            }
            metrics.update(
                {
                    "native_result_mode_effective": "full",
                    "native_result_fallback_reason": "nan_preserves_legacy_python_sort",
                    "native_nonfinite_count": int(
                        np.count_nonzero(~np.isfinite(output))
                    ),
                    "native_returned_items": len(value),
                    "native_result_conversion_items": len(value),
                    "native_result_conversion_wall_s": round(
                        time.perf_counter() - conversion_started, 6
                    ),
                    "native_topk_selection_wall_s": round(selection_wall_s, 6),
                    "native_topk_location": "host_cpp_fallback_full",
                }
            )
            return value, metrics

        indices = np.empty(selected_capacity, dtype=np.int64)
        values = np.empty(selected_capacity, dtype=np.float64)
        selected_count = ctypes.c_int64(0)
        error = ctypes.create_string_buffer(_ERROR_CAPACITY)
        library = self._cpu_library()
        status = library.library.yigraph_select_topk_stable(
            vertex_count,
            _double_pointer(output),
            top_k,
            _int64_pointer(indices),
            _double_pointer(values),
            ctypes.byref(selected_count),
            error,
            _ERROR_CAPACITY,
        )
        selection_wall_s = time.perf_counter() - selection_started
        if status:
            raise RuntimeError(
                error.value.decode("utf-8") or f"native Top-K status {status}"
            )
        returned = int(selected_count.value)
        conversion_started = time.perf_counter()
        value = {
            csr.nodes[int(indices[rank])]: float(values[rank])
            for rank in range(returned)
        }
        metrics.update(
            {
                "native_result_mode_effective": "topk",
                "native_topk_k": top_k,
                "native_topk_operation_count": 1,
                "native_returned_items": returned,
                "native_result_conversion_items": returned,
                "native_result_conversion_wall_s": round(
                    time.perf_counter() - conversion_started, 6
                ),
                "native_topk_selection_wall_s": round(selection_wall_s, 6),
                "native_topk_location": "host_cpp_after_full_score_vector",
            }
        )
        return value, metrics

    def betweenness_centrality(
        self,
        graph: nx.Graph,
        *,
        k: Optional[int] = None,
        normalized: bool = True,
        weight: Optional[str] = None,
        endpoints: bool = False,
        seed: Any = None,
        device: str = "cpu",
        result_mode: str = "full",
        top_k: Optional[int] = None,
    ) -> NativeExecutionResult:
        if weight is not None:
            raise NotImplementedError("native betweenness currently supports weight=None")
        if device not in {"cpu", "cuda"}:
            raise ValueError("betweenness device must be cpu or cuda")
        csr, conversion_wall_s, cache_hit = self.csr(graph)
        vertex_count = len(csr.nodes)
        if k is not None and (not isinstance(k, int) or isinstance(k, bool)):
            raise TypeError("k must be an integer or None")
        if k is not None and (k <= 0 or k > vertex_count):
            raise ValueError("Sample larger than population or is negative")

        # NetworkX 3.5+ treats k == n as exact computation. Besides avoiding
        # sampling overhead, this selects the exact (non-sampled) rescale path.
        if k == vertex_count:
            k = None
        sampled = k is not None
        if k is None:
            sources = np.arange(vertex_count, dtype=np.int64)
        else:
            if seed is None:
                sampled = random.sample(range(vertex_count), k)
            elif isinstance(seed, int) and not isinstance(seed, bool):
                sampled = random.Random(seed).sample(range(vertex_count), k)
            else:
                raise NotImplementedError(
                    "native betweenness supports integer or None seeds"
                )
            sources = np.ascontiguousarray(sampled, dtype=np.int64)

        output = np.zeros(vertex_count, dtype=np.float64)
        actual_threads = ctypes.c_int(1)
        error = ctypes.create_string_buffer(_ERROR_CAPACITY)
        workers = self._gpu_workers if device == "cuda" else self._cpu_workers
        admission_limit = (
            self._gpu_admission_limit if device == "cuda" else self._cpu_admission_limit
        )
        graph_h2d_ms = ctypes.c_float(0.0)
        graph_h2d_bytes = ctypes.c_uint64(0)
        kernel_ms = ctypes.c_float(0.0)
        result_d2h_ms = ctypes.c_float(0.0)
        result_d2h_bytes = ctypes.c_uint64(0)

        if device == "cuda":
            library = self._cuda_library()
            build_wall_s = library.build_wall_s
            library.build_wall_s = 0.0

            def invoke_kernel():
                return library.library.yigraph_cuda_betweenness_unweighted(
                    vertex_count,
                    _int64_pointer(csr.offsets),
                    _int64_pointer(csr.neighbors),
                    len(sources),
                    _int64_pointer(sources),
                    int(endpoints),
                    int(os.getenv("YIGRAPH_NATIVE_CUDA_DEVICE", "0")),
                    _double_pointer(output),
                    ctypes.byref(graph_h2d_ms),
                    ctypes.byref(graph_h2d_bytes),
                    ctypes.byref(kernel_ms),
                    ctypes.byref(result_d2h_ms),
                    ctypes.byref(result_d2h_bytes),
                    error,
                    _ERROR_CAPACITY,
                )

            base_metrics: dict[str, Any] = {
                "execution_backend": "native_cuda",
                "device": f"cuda:{int(os.getenv('YIGRAPH_NATIVE_CUDA_DEVICE', '0'))}",
            }
        else:
            library = self._cpu_library()
            build_wall_s = library.build_wall_s
            library.build_wall_s = 0.0
            requested_threads = _thread_count()

            def invoke_kernel():
                return library.library.yigraph_cpu_betweenness_unweighted(
                    vertex_count,
                    _int64_pointer(csr.offsets),
                    _int64_pointer(csr.neighbors),
                    len(sources),
                    _int64_pointer(sources),
                    int(endpoints),
                    requested_threads,
                    _double_pointer(output),
                    ctypes.byref(actual_threads),
                    error,
                    _ERROR_CAPACITY,
                )

            base_metrics = {
                "execution_backend": "native_cpu_openmp",
                "device": "cpu",
                "native_threads": actual_threads,
            }

        def invoke():
            algorithm_started = time.perf_counter()
            status = invoke_kernel()
            algorithm_wall_s = time.perf_counter() - algorithm_started
            if status:
                return status, algorithm_wall_s, 0.0, None, {}
            finalize_started = time.perf_counter()
            self._rescale_betweenness(
                output,
                vertex_count=vertex_count,
                sources=sources,
                sampled=sampled,
                normalized=normalized,
                endpoints=endpoints,
                directed=csr.directed,
            )
            finalize_wall_s = time.perf_counter() - finalize_started
            value, result_metrics = self._materialize_scores(
                csr,
                output,
                result_mode=result_mode,
                top_k=top_k,
            )
            return status, algorithm_wall_s, finalize_wall_s, value, result_metrics

        (
            invocation,
            service_wall_s,
            admission_wait_s,
            execution_started_ns,
            execution_ended_ns,
            worker_pid,
            worker_tid,
            worker_thread,
        ) = self._run_admitted(
            workers,
            invoke,
        )
        status, kernel_wall_s, finalize_wall_s, value, result_metrics = invocation
        if status:
            raise RuntimeError(error.value.decode("utf-8") or f"native status {status}")

        if device == "cpu":
            base_metrics["native_threads"] = actual_threads.value
        else:
            base_metrics.update(
                {
                    "gpu_graph_h2d_ms": round(graph_h2d_ms.value, 3),
                    "gpu_graph_h2d_bytes": int(graph_h2d_bytes.value),
                    "gpu_kernel_ms": round(kernel_ms.value, 3),
                    "gpu_result_d2h_ms": round(result_d2h_ms.value, 3),
                    "gpu_result_d2h_bytes": int(result_d2h_bytes.value),
                    "gpu_result_d2h_reduced": False,
                }
            )
        base_metrics.update(
            {
                "native_operator": "betweenness_centrality_unweighted",
                "native_kernel_wall_s": round(kernel_wall_s, 6),
                "native_service_wall_s": round(service_wall_s, 6),
                "native_score_finalize_wall_s": round(finalize_wall_s, 6),
                "native_execution_started_ns": execution_started_ns,
                "native_execution_ended_ns": execution_ended_ns,
                "native_worker_pid": worker_pid,
                "native_worker_tid": worker_tid,
                "native_worker_thread": worker_thread,
                "native_graph_conversion_wall_s": round(conversion_wall_s, 6),
                "native_graph_cache_hit": cache_hit,
                "native_build_wall_s": round(build_wall_s, 6),
                "native_admission_wait_s": round(admission_wait_s, 6),
                "native_admission_limit": admission_limit,
                "native_admission_resource": "gpu" if device == "cuda" else "cpu",
                "native_library": library.version,
                **result_metrics,
            }
        )
        return NativeExecutionResult(value=value, metrics=base_metrics)

    def pagerank(
        self,
        graph: nx.Graph,
        *,
        alpha: float = 0.85,
        max_iter: int = 100,
        tol: float = 1.0e-6,
        device: str = "cpu",
        result_mode: str = "full",
        top_k: Optional[int] = None,
    ) -> NativeExecutionResult:
        csr, conversion_wall_s, cache_hit = self.csr(graph)
        vertex_count = len(csr.nodes)
        if vertex_count == 0:
            return NativeExecutionResult(value={}, metrics={"execution_backend": "native_cpu_openmp"})
        output = np.zeros(vertex_count, dtype=np.float64)
        iterations = ctypes.c_int(0)
        converged = ctypes.c_int(0)
        error = ctypes.create_string_buffer(_ERROR_CAPACITY)
        workers = self._gpu_workers if device == "cuda" else self._cpu_workers
        admission_limit = (
            self._gpu_admission_limit if device == "cuda" else self._cpu_admission_limit
        )
        if device == "cuda":
            library = self._cuda_library()
            build_wall_s = library.build_wall_s
            library.build_wall_s = 0.0
            graph_h2d_ms = ctypes.c_float(0.0)
            graph_h2d_bytes = ctypes.c_uint64(0)
            kernel_ms = ctypes.c_float(0.0)
            result_d2h_ms = ctypes.c_float(0.0)
            result_d2h_bytes = ctypes.c_uint64(0)

            def invoke():
                algorithm_started = time.perf_counter()
                status = library.library.yigraph_cuda_pagerank_unweighted(
                    vertex_count,
                    _int64_pointer(csr.offsets),
                    _int64_pointer(csr.incoming_offsets),
                    _int64_pointer(csr.incoming_neighbors),
                    alpha,
                    max_iter,
                    tol,
                    int(os.getenv("YIGRAPH_NATIVE_CUDA_DEVICE", "0")),
                    _double_pointer(output),
                    ctypes.byref(iterations),
                    ctypes.byref(converged),
                    ctypes.byref(graph_h2d_ms),
                    ctypes.byref(graph_h2d_bytes),
                    ctypes.byref(kernel_ms),
                    ctypes.byref(result_d2h_ms),
                    ctypes.byref(result_d2h_bytes),
                    error,
                    _ERROR_CAPACITY,
                )
                algorithm_wall_s = time.perf_counter() - algorithm_started
                if status or not converged.value:
                    return status, algorithm_wall_s, None, {}
                value, result_metrics = self._materialize_scores(
                    csr,
                    output,
                    result_mode=result_mode,
                    top_k=top_k,
                )
                return status, algorithm_wall_s, value, result_metrics

            metrics = {
                "execution_backend": "native_cuda",
                "device": f"cuda:{int(os.getenv('YIGRAPH_NATIVE_CUDA_DEVICE', '0'))}",
                "native_operator": "pagerank_unweighted",
                "native_library": library.version,
            }
        else:
            library = self._cpu_library()
            build_wall_s = library.build_wall_s
            library.build_wall_s = 0.0
            actual_threads = ctypes.c_int(1)
            requested_threads = _thread_count()

            def invoke():
                algorithm_started = time.perf_counter()
                status = library.library.yigraph_cpu_pagerank_unweighted(
                    vertex_count,
                    _int64_pointer(csr.offsets),
                    _int64_pointer(csr.incoming_offsets),
                    _int64_pointer(csr.incoming_neighbors),
                    alpha,
                    max_iter,
                    tol,
                    requested_threads,
                    _double_pointer(output),
                    ctypes.byref(iterations),
                    ctypes.byref(converged),
                    ctypes.byref(actual_threads),
                    error,
                    _ERROR_CAPACITY,
                )
                algorithm_wall_s = time.perf_counter() - algorithm_started
                if status or not converged.value:
                    return status, algorithm_wall_s, None, {}
                value, result_metrics = self._materialize_scores(
                    csr,
                    output,
                    result_mode=result_mode,
                    top_k=top_k,
                )
                return status, algorithm_wall_s, value, result_metrics

            metrics = {
                "execution_backend": "native_cpu_openmp",
                "device": "cpu",
                "native_operator": "pagerank_unweighted",
                "native_library": library.version,
            }

        (
            invocation,
            service_wall_s,
            admission_wait_s,
            execution_started_ns,
            execution_ended_ns,
            worker_pid,
            worker_tid,
            worker_thread,
        ) = self._run_admitted(
            workers,
            invoke,
        )
        status, kernel_wall_s, value, result_metrics = invocation
        if device == "cuda":
            metrics["gpu_graph_h2d_ms"] = round(graph_h2d_ms.value, 3)
            metrics["gpu_graph_h2d_bytes"] = int(graph_h2d_bytes.value)
            metrics["gpu_kernel_ms"] = round(kernel_ms.value, 3)
            metrics["gpu_result_d2h_ms"] = round(result_d2h_ms.value, 3)
            metrics["gpu_result_d2h_bytes"] = int(result_d2h_bytes.value)
            metrics["gpu_result_d2h_reduced"] = False
            metrics["gpu_timing_scope"] = (
                "h2d_ms covers CSR copies; kernel_ms excludes transfers; d2h_ms "
                "measures the full rank-vector copy on the default stream"
            )
        else:
            metrics["native_threads"] = actual_threads.value
        if status:
            raise RuntimeError(error.value.decode("utf-8") or f"native status {status}")
        if not converged.value:
            raise nx.PowerIterationFailedConvergence(max_iter)
        metrics.update(
            {
                "native_iterations": iterations.value,
                "native_kernel_wall_s": round(kernel_wall_s, 6),
                "native_service_wall_s": round(service_wall_s, 6),
                "native_execution_started_ns": execution_started_ns,
                "native_execution_ended_ns": execution_ended_ns,
                "native_worker_pid": worker_pid,
                "native_worker_tid": worker_tid,
                "native_worker_thread": worker_thread,
                "native_graph_conversion_wall_s": round(conversion_wall_s, 6),
                "native_graph_cache_hit": cache_hit,
                "native_build_wall_s": round(build_wall_s, 6),
                "native_admission_wait_s": round(admission_wait_s, 6),
                "native_admission_limit": admission_limit,
                "native_admission_resource": "gpu" if device == "cuda" else "cpu",
                **result_metrics,
            }
        )
        return NativeExecutionResult(
            value=value,
            metrics=metrics,
        )


_DEFAULT_EXECUTOR: Optional[NativeGraphExecutor] = None
_DEFAULT_EXECUTOR_LOCK = threading.Lock()
_WARNED_FAILURES: set[tuple[str, str]] = set()


def _default_executor() -> NativeGraphExecutor:
    global _DEFAULT_EXECUTOR
    with _DEFAULT_EXECUTOR_LOCK:
        if _DEFAULT_EXECUTOR is None:
            _DEFAULT_EXECUTOR = NativeGraphExecutor()
        return _DEFAULT_EXECUTOR


def execute_native_algorithm(
    algorithm: str,
    graph: nx.Graph,
    parameters: Mapping[str, Any],
) -> Optional[NativeExecutionResult]:
    """Execute a supported native operator or return ``None`` for fallback."""
    mode = os.getenv("YIGRAPH_NATIVE_EXECUTION", "auto").strip().lower()
    if mode in {"", "off", "false", "0", "networkx"}:
        return None
    if mode not in {"auto", "cpu", "cuda"}:
        raise ValueError("YIGRAPH_NATIVE_EXECUTION must be off, auto, cpu, or cuda")

    executor = _default_executor()
    requested_device = parameters.get(_DEVICE_PARAMETER)
    if requested_device is None:
        requested_device = "cuda" if mode == "cuda" else "cpu"
    requested_device = str(requested_device).strip().lower()
    if requested_device == "gpu":
        requested_device = "cuda"
    if requested_device == "auto":
        requested_device = "cuda" if mode == "cuda" else "cpu"
    if requested_device not in {"cpu", "cuda"}:
        raise ValueError(f"{_DEVICE_PARAMETER} must be auto, cpu, or cuda")
    explicit_device = parameters.get(_DEVICE_PARAMETER) not in {None, "auto"}
    try:
        result_mode, top_k = _result_request(parameters)
        if algorithm == "betweenness_centrality":
            if parameters.get("weight") is not None:
                return None
            return executor.betweenness_centrality(
                graph,
                k=parameters.get("k"),
                normalized=parameters.get("normalized", True),
                weight=parameters.get("weight"),
                endpoints=parameters.get("endpoints", False),
                seed=parameters.get("seed"),
                device=requested_device,
                result_mode=result_mode,
                top_k=top_k,
            )
        if algorithm == "pagerank":
            # Personalization, starting vectors, weighted edges and custom
            # dangling distributions retain NetworkX semantics via fallback.
            unsupported = ("personalization", "nstart", "dangling")
            if any(parameters.get(name) is not None for name in unsupported):
                return None
            weight = parameters.get("weight", "weight")
            if weight is not None:
                # NetworkX treats a missing weight attribute as 1. Preserve
                # that common default and use the unweighted native kernel
                # whenever every explicit value is also exactly one.
                for _source, _target, data in graph.edges(data=True):
                    if data.get(weight, 1) != 1:
                        return None
            return executor.pagerank(
                graph,
                alpha=parameters.get("alpha", 0.85),
                max_iter=parameters.get("max_iter", 100),
                tol=parameters.get("tol", 1.0e-6),
                device=requested_device,
                result_mode=result_mode,
                top_k=top_k,
            )
    except (NativeBackendUnavailable, NotImplementedError, OSError) as exception:
        if explicit_device:
            raise RuntimeError(
                f"explicit native device '{requested_device}' is unavailable for "
                f"{algorithm}: {exception}"
            ) from exception
        key = (algorithm, str(exception))
        if key not in _WARNED_FAILURES:
            logger.warning("Native %s unavailable; using NetworkX: %s", algorithm, exception)
            _WARNED_FAILURES.add(key)
        return None
    return None
