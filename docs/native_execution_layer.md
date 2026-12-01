# Native graph execution layer

YiGraph keeps its MCP and Python scheduling API, but supported graph operators
can execute through a standalone C ABI over a cached CSR graph. This separates
Python orchestration time from the compute kernel and makes CPU/GPU resource
placement measurable.

## Current operators

| Operator | CPU | GPU | Fallback conditions |
| --- | --- | --- | --- |
| `betweenness_centrality` | C++17/OpenMP, parallel over sampled sources | — | weighted edges or non-integer random-state objects |
| `pagerank` | C++17/OpenMP pull kernel | CUDA pull kernel | non-unit weights, personalization, custom start or dangling vector |
| PyG GCN/GAT | PyTorch/PyG compiled CPU or CUDA kernels | PyTorch/PyG CUDA kernels | existing PyG path |

NetworkX/PyG remain the correctness fallback. Adding an operator therefore does
not require changing the scheduler, algorithm catalog, or MCP tool schema.

## Runtime controls

- `YIGRAPH_NATIVE_EXECUTION=auto|cpu|cuda|off`: `auto` and `cpu` select the
  native CPU implementation; `cuda` selects a CUDA implementation when the
  chosen operator has one; `off` forces the original NetworkX path.
- `YIGRAPH_NATIVE_CPU_THREADS=N`: OpenMP threads assigned to one operator. `0`
  (default) uses the OpenMP maximum.
- `YIGRAPH_NATIVE_MAX_CONCURRENT_OPS=N`: maximum native operators admitted in
  one MCP process. If omitted, YiGraph derives `floor(cpu_count / threads)` so
  concurrent users do not blindly oversubscribe the CPU. Admitted operations
  run on a fixed host-worker pool, which reuses OpenMP teams instead of creating
  one persistent team for every incoming request thread.
- `YIGRAPH_NATIVE_MAX_CONCURRENT_GPU_OPS=N`: independent GPU-operator admission
  limit (default `1`). CPU and GPU use separate semaphores, so a CPU kernel does
  not prevent an independent GPU kernel from running at the same time.
- `YIGRAPH_NATIVE_CUDA_DEVICE=N`: logical CUDA device, after applying
  `CUDA_VISIBLE_DEVICES`.
- `YIGRAPH_CUDA_ARCH=86`: CUDA architecture used by lazy compilation.
- `YIGRAPH_NATIVE_CACHE_DIR=PATH`: shared-library build cache.
- `YIGRAPH_PYG_CPU_THREADS=N` and `YIGRAPH_PYG_INTEROP_THREADS=N`: C++
  intra-op/inter-op thread pools used by PyTorch/PyG CPU operators. PyG results
  report both values and identify `torch_pyg_cpu` versus `torch_pyg_cuda`.
- `OMP_WAIT_POLICY=PASSIVE`: recommended for multi-user runs so completed
  OpenMP teams sleep instead of consuming CPU while waiting for more work.

The first supported request compiles a versioned shared library into the cache.
Responses report the one-time build/CSR conversion cost separately from
`native_kernel_wall_s`. They also include `native_threads`, admission wait,
admission limit, backend, device, and GPU kernel time where applicable.

## CPU strong-scaling check

Run an isolated kernel sweep before a multi-user workflow:

```bash
OMP_WAIT_POLICY=PASSIVE .venv/bin/python scripts/benchmark_native_graph_ops.py \
  --nodes 4000 --edges 32000 --k 512 \
  --threads 1,2,4,8,16 --repeats 3 --networkx-baseline
```

`effective_cpu_cores = process_cpu_time / wall_time`. This must rise with the
thread count for genuine intra-operator parallelism. Speedup without a matching
rise is usually caching, less work, or a measurement-boundary error.

For multi-user experiments, sweep both user concurrency and the per-operator
thread budget. On a 40-core host, useful starting points are `(threads,
max_concurrent_ops) = (40,1), (20,2), (10,4), (5,8)`. Keep the total admitted
CPU thread budget near the physical-core count, then run the CPU operator and
GPU inference as independent DAG branches to measure overlap.

For a larger graph-size, thread, and memory sweep:

```bash
.venv/bin/python scripts/stress_native_graph_scaling.py \
  --sizes 4000:32000,16000:128000,64000:512000,128000:1024000,256000:2048000 \
  --k 512 --size-threads 16 --thread-sweep 1,2,4,8,16,32 --repeats 3
```

For concurrent users under a fixed total thread budget:

```bash
OMP_PROC_BIND=false .venv/bin/python scripts/stress_native_graph_concurrency.py \
  --nodes 256000 --edges 2048000 --k 512 \
  --configurations 1:32,2:16,4:8,8:4 --repeats 2
```
