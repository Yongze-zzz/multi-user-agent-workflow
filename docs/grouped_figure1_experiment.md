# Introduction Figure 1: per-user resource groups

## Neu Box four-GPU run (2026-12-01)

The current paper run replaces the historical thinking-only `qwen3:4b` tag
with `qwen3:4b-instruct-2507-q4_K_M`.  The frozen local artifact is Q4_K_M,
4.02B parameters, model digest
`sha256:85e4a5b7b8ef0e48af0e8658f5aaab9c2324c76c1641493f4d1e25fce54b18b9`.
Representative A/B/C/D replays passed planner/history semantics with no
thinking output using 768-token planner and history limits.  The formal runner
therefore freezes generation limits at 768/768/512 for planner/history/final.

The host GPUs are now allocated by Neu Box rather than accessed from an
unconfined shell.  Submit `scripts/run_grouped_figure1_neubox.sh` as one
four-device task.  The entry point derives the four assigned UUIDs inside the
sandbox, rejects pre-existing compute clients, runs the N=4 smoke test, then
the N=1/2/4 placement precheck and formal matrix without releasing the fixed
allocation between stages.  Results are written to
`results/grouped-figure1-four-gpu-instruct-20261201`.

## Four-whole-GPU continuation (2026-11-30)

The paper run now uses `--resource-mode whole-gpu` and does not reuse the
single-GPU MPS measurements below.  The observed host has four identical RTX
A5000 cards (24,564 MiB each) and driver 570.133.20.  This is the measured
driver for the new manifest; 570.195.03 remains only a historical observation.
The fixed 32-core budget is physical CPU IDs `0-15,20-35`.

The whole-GPU assignment is:

- N=1: one 32-core group owns GPU 0-3; LLM uses GPU 0, graph CUDA uses GPU 1,
  and GPU 2-3 are explicitly idle under the frozen selection rule.
- N=2: user 0 owns GPU 0-1 and CPUs `0-15`; user 1 owns GPU 2-3 and CPUs
  `20-35`.  The first GPU in each group hosts its LLM and the second hosts
  graph CUDA.
- N=4: users receive CPUs `0-7`, `8-15`, `20-27`, and `28-35` and one whole
  GPU each.  LLM and graph CUDA therefore share that user's card.

MPS is disabled in this mode.  Every user has an independent Ollama service
and YiGraph process, and the runner records assigned, LLM, graph, and idle GPU
UUIDs plus process IDs.  A preflight check rejects a case if any of the four
assigned GPUs already has a compute client; it never terminates another user's
process.

The local `qwen3:4b` tag resolves to model digest
`sha256:3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f`.
Its GGUF metadata identifies **Qwen3 4B Thinking 2507**, a thinking-only model.
Controlled replays showed that `think:false`, `/no_think`, and an empty
`<think></think>` assistant prefix do not disable its reasoning.  The earlier
768-token cap truncated planner output.  Full A/B/C/D validation instead
freezes planner/history/final budgets at 7000/4096/512 tokens; a 12-request
validation completed 12/12 with no DAG drift at
`results/grouped-figure1-four-gpu-20261130/semantic-budget-validation-v2`.

The four-GPU formal matrix is intentionally not mixed with other users' work.
At the last preflight, GPU 1 and GPU 2 still hosted external llama-server
clients, so only free-GPU diagnostics were run.  This is an execution blocker,
not a completed paper result.

After the provisional GPU0/GPU3 MPS replay, driver 570.133.20 stopped exposing
both diagnostic cards through NVML even though both PCI functions remained
present and bound to the `nvidia` kernel module.  No YiGraph or MPS process was
left running.  The exact evidence is in
`results/grouped-figure1-four-gpu-20261130/gpu_nvml_blocker.json`.  No GPU reset,
driver reload, host reboot, or termination of unrelated clients was attempted.
An administrator must recover the cards and verify four UUIDs with a minimal
CUDA context test before any paper run resumes.

Once the host is recovered and all four cards are free, resume with MPS
disabled:

```bash
nvidia-smi -L

env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy \
  -u HTTPS_PROXY -u https_proxy NO_PROXY=127.0.0.1,localhost \
  .venv/bin/python scripts/run_grouped_figure1.py \
  --resource-mode whole-gpu --stage smoke --smoke-users 4 \
  --smoke-requests 3 \
  --root results/grouped-figure1-four-gpu-20261130

env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy \
  -u HTTPS_PROXY -u https_proxy NO_PROXY=127.0.0.1,localhost \
  .venv/bin/python scripts/run_grouped_figure1.py \
  --resource-mode whole-gpu --stage precheck \
  --root results/grouped-figure1-four-gpu-20261130

env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy \
  -u HTTPS_PROXY -u https_proxy NO_PROXY=127.0.0.1,localhost \
  .venv/bin/python scripts/run_grouped_figure1.py \
  --resource-mode whole-gpu --stage formal \
  --root results/grouped-figure1-four-gpu-20261130

MPLCONFIGDIR=/tmp/yigraph-fig1-four-gpu-matplotlib \
  .venv/bin/python scripts/analyze_grouped_figure1.py \
  --root results/grouped-figure1-four-gpu-20261130
```

## Implementation gap closed by this experiment

| Concern | Previous global-pool experiment | Figure 1 grouped configuration |
|---|---|---|
| CPU ownership | One 32-core executor shared by all tenants | 32 physical cores are split into equal, disjoint `taskset` masks; each user has one YiGraph process and one Ollama service constrained to its mask |
| GPU ownership | All requests submit freely to one graph GPU; one shared Ollama service | One RTX A5000 is shared through CUDA MPS; every user receives the same per-client active-thread percentage and an independently measured effective SM count |
| Strength of GPU isolation | No tenant partition | Soft MPS quota only. RTX A5000 has no MIG, MPS does not provide a hard aggregate group partition or a memory quota, and the result must not be described as exclusive SM ownership |
| LLM service | One Ollama instance with a global semaphore | One Ollama server/model runner per user, `OLLAMA_NUM_PARALLEL=1`, with independent port and conversation state |
| Graph execution | Shared CPU/GPU executors | One in-process graph executor per user; CPU and CUDA calls cannot borrow another user's CPU mask or YiGraph executor |
| Device placement | One global fixed mapping or global Agentic state | Static mapping or Agentic state is local to each user's YiGraph process |
| GUST-style admission | One global host coordinator | One coordinator per user; it can order only that user's visible Ollama and graph submissions and cannot control CUDA kernels inside Ollama |
| Workload | Continuous shared service windows | Fixed paired batches: 12 requests per user, covering four independent A/B/C/D sessions of three turns each |

The MPS percentage applies to each CUDA client process, not to a hard user-level
aggregate.  YiGraph has one in-flight request per user and its LLM and graph
phases are normally dependency-separated, so the percentage is a useful soft
compute cap.  Any overlap created by the DAG or GUST-style admission can make
the sum of two same-user clients exceed the nominal group share.  The resource
proof therefore records both client PIDs, their reported SM counts, MPS client
state, and device utilization.  This limitation is part of the result, not an
exclusive-SM claim.

## Frozen workload unit and batch size

One request is one natural-language question from submission through return of
the complete answer. Every user runs exactly four independent sessions in the
order A, B, C, D. Each session has three ordered turns, retains history only
inside that session, and resets history before the next session. Preload and
warm-up calls are not formal requests. Therefore the formal batch contains 12
requests for N=1, 24 for N=2, and 48 for N=4.

Rows are uniquely identified by `client_slot_id + session_id + turn_id`.
System throughput for each repeat is
`60 * successful unique formal requests / batch_wall_s`, where `batch_wall_s`
runs from the earliest formal submission across all users to the latest formal
completion across all users. Failed requests remain in the planned denominator
reported as `success/planned`, but do not enter the successful-throughput
numerator.

## Frozen resource layout

The frozen physical CPU budget is logical CPU IDs 0--31, which are 32 distinct
physical cores on this host.  The split is socket-balanced:

- N=1: user 0 gets `0-31`; MPS cap 100%, nominal 64 SMs.
- N=2: user 0 gets `0-9,20-25`, user 1 gets `10-19,26-31`; each CUDA client has a 50% MPS cap and nominally reports 32 SMs.
- N=4: user 0 gets `0-4,20-22`, user 1 gets `5-9,23-25`, user 2 gets `10-14,26-28`, user 3 gets `15-19,29-31`; each CUDA client has a 25% MPS cap and nominally reports 16 SMs.

The experiment GPU is
`GPU-3f8ac26d-3ebf-faff-17b4-08cd766a4764` (RTX A5000, 24 GiB,
64 physical SMs). The historical 32K-context configuration allocated a 4.5-GiB
KV cache per `qwen3:4b` replica, so four full replicas did not fit. N=4 capacity
diagnostics with 9 and 25 GPU layers used 8.64 and 20.40 GiB respectively, but
both incurred pathological per-token CPU/GPU layer-transfer overhead; at 25
layers the four planning calls produced only about 63 output tokens before the
900-second timeout. A complete CPU-offload diagnostic likewise spent minutes
in the warm-up planning call while leaving the GPU idle. These invalid runs are
retained under `results/grouped-figure1-20261130` and are not paper data.

The candidate formal configuration freezes an 8192-token context for every N.
It exceeds the observed per-call requirement of the fixed A/B/C/D workload and
reduces each fully resident model to about 3.88 GB VRAM. All N request full
model GPU offload (`num_gpu=999`), and `/api/ps` is checked before the gate;
silent CPU fallback is now a hard error.

N=4 remains blocked specifically by the combination of the installed MPS stack
and multiple llama-server CUDA clients, not by plain multi-client CUDA or VRAM
capacity. The minimal 25% test passed with 1, 2, and 4 ordinary CUDA clients in
both process-level and per-context modes; every client reported 16 SMs and
completed the gated kernel with no CUDA error. With MPS disabled, four direct
qwen3:4b servers simultaneously loaded 37/37 layers plus an 1152-MiB CUDA0 KV
cache each, occupied 15776 MiB after the fourth load, and all returned 16 output
tokens during the concurrent test. The same four-model topology had previously
failed only when combined with 25% MPS. Its specific root cause is still
unresolved, so no N=4 formal result is admitted until that combination is fixed
or the 1/N partition rule is explicitly relaxed.

The task requested driver 570.195.03, matching the earlier blocker record, but
the machine reported 570.133.20 during the minimal rerun. The new evidence must
therefore be attributed to the observed driver, not relabeled as 570.195.03.
The historical evidence remains in `n4_capacity_blocker.json`; the controlled
rerun is under `results/grouped-figure1-n4-minimal-diagnostics-20261130`.

## Reproduction

Run each command only while the selected GPU has no compute clients:

```bash
env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy \
  -u HTTPS_PROXY -u https_proxy NO_PROXY=127.0.0.1,localhost \
  .venv/bin/python scripts/run_grouped_figure1.py \
  --stage smoke --root results/grouped-figure1-ctx8k-20261130

env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy \
  -u HTTPS_PROXY -u https_proxy NO_PROXY=127.0.0.1,localhost \
  .venv/bin/python scripts/run_grouped_figure1.py \
  --stage precheck --root results/grouped-figure1-ctx8k-20261130

env -u ALL_PROXY -u all_proxy -u HTTP_PROXY -u http_proxy \
  -u HTTPS_PROXY -u https_proxy NO_PROXY=127.0.0.1,localhost \
  .venv/bin/python scripts/run_grouped_figure1.py \
  --stage formal --root results/grouped-figure1-ctx8k-20261130

MPLCONFIGDIR=/tmp/yigraph-fig1-matplotlib \
  python scripts/analyze_grouped_figure1.py \
  --root results/grouped-figure1-ctx8k-20261130
```

The precheck runs all four placements with the same 12-request A/B/C/D batch.
If the leading two placements are within 5%, both are repeated once before the
winner is frozen. Formal cases comprise Best static, Agentic, and GUST-style
for N=1/2/4, three independent repeats each, in a deterministic shuffled order.

The response-time breakdown is a disjoint partition of each measured request
wall clock. Every observed interval is assigned once with priority
`scheduler/probe > business LLM > graph execution > queue > residual other`.
Consequently parallel DAG branches are not added twice and every stacked bar
matches the measured mean response time.

Audit the already collected N=1/N=2 prechecks without modifying their raw
directories:

```bash
python scripts/audit_grouped_figure1_workload.py \
  --source results/grouped-figure1-ctx8k-20261130 \
  --output results/grouped-figure1-n4-minimal-diagnostics-20261130/workload-audit
```

Run the two N=4 diagnostics in their independent result directory:

```bash
python scripts/diagnose_n4_minimal.py --stage mps \
  --root results/grouped-figure1-n4-minimal-diagnostics-20261130

python scripts/diagnose_n4_minimal.py --stage models \
  --root results/grouped-figure1-n4-minimal-diagnostics-20261130
```
