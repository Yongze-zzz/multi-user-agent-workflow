# YiGraph BankC 多用户 CPU–GPU 扩展性实验：远程部署与运行手册

这份手册用于在一台没有 Codex 的 Linux GPU 服务器上，手工复现当前
AMLSimBankC 同构/异构多用户实验。所有运行命令均由仓库脚本提供，不需要现场修改
Python 文件。

## 1. 这次需要迁移什么

不能只在新服务器执行 `git clone https://github.com/iDC-NEU/YiGraph.git`。
当前实验依赖尚未进入上游 `main` 的请求级 Scheduler 隔离、阶段追踪、PyG 修复和
benchmark 脚本。当前成功结果的 manifest 也记录了 `git_dirty=true`。必须迁移当前
工作树快照。

需要迁移三类内容：

1. 当前 YiGraph 源码快照，不复制 `.venv`、旧 `results` 或 `.git`。
2. 运行工作区中的算法知识库、AMLSimBankC CSV、Schema 和数据集索引。运行配置由
   bootstrap 重新生成，避免把现有配置中的凭据带入压缩包。
3. 若目标机不能访问 Hugging Face，再迁移约 1.3 GiB 的
   `BAAI/bge-large-en-v1.5` cache 和约 11 MiB 的 NLTK cache。

Ollama 模型不在上述压缩包内。目标服务器需要能执行
`ollama pull qwen2.5:1.5b-instruct`，或者由管理员预先导入该模型。

## 2. 参考环境和硬件前提

本轮已成功运行的参考环境为：

- Linux x86-64；
- Python 3.13.11；
- PyTorch 2.7.1+cu126，PyG 2.6.1；
- NetworkX 3.7，SciPy 1.18.1，MCP 1.30.0；
- NVIDIA RTX A5000 24 GiB，驱动能够运行 CUDA 12.6 wheel；
- Ollama `qwen2.5:1.5b-instruct`，本地端口 60050；
- AMLSimBankC：10,000 个账户节点、222,260 条交易边。

上述 GPU 型号不是硬性要求，但跨服务器比较性能时，应在结果中记录 GPU、驱动、
CPU、内存和软件版本。目标机通常不需要单独安装 `nvcc`，但 NVIDIA 驱动必须支持
所安装的 PyTorch CUDA wheel。

`bootstrap_bankc_benchmark.sh` 的 `validated` 模式固定当前关键版本，因此需要
Python 3.12+，推荐 Python 3.13。项目本身支持 Python 3.11；若目标机只有 3.11，
可以使用 `--install-mode requirements`，但这会使用仓库中较旧的依赖快照，所得性能
不能视为与当前服务器严格同环境。

## 3. 在当前服务器制作迁移包

在当前 YiGraph 根目录执行：

```bash
cd /home/hdd/yongze/YiGraph

bash scripts/package_bankc_remote_bundle.sh \
  --workspace /home/hdd/yongze/yigraph-workspace \
  --output-dir /home/hdd/yongze/yigraph-remote-bundle \
  --include-model-cache
```

该命令只读源码和工作区，生成：

- `yigraph-source-*.tar.gz`：当前源码工作树；
- `yigraph-bankc-workspace-*.tar.gz`：知识库、数据与 Schema（不包含凭据配置）；
- `yigraph-model-cache-*.tar.gz`：可选的 BGE/NLTK 离线 cache；
- `source-provenance-*.txt`：Git HEAD 和工作树状态；
- `SHA256SUMS-*`：传输校验。

若目标服务器可以访问 Hugging Face，可以去掉 `--include-model-cache`，减少约
1.3 GiB 的传输。

将整个目录传到目标服务器，例如：

```bash
scp -r /home/hdd/yongze/yigraph-remote-bundle USER@REMOTE:/data/USER/
```

也可以直接使用 `rsync` 迁移当前工作树和 workspace，但不要复制 `.venv`；Python
虚拟环境不能可靠地跨机器搬运。

## 4. 在目标服务器解包

以下示例统一安装到 `/data/USER/yigraph-deploy`。将 `USER` 替换为实际用户名：

```bash
mkdir -p /data/USER/yigraph-deploy
cd /data/USER/yigraph-remote-bundle

sha256sum -c SHA256SUMS-YYYYMMDD-HHMMSS

tar -xzf yigraph-source-YYYYMMDD-HHMMSS.tar.gz \
  -C /data/USER/yigraph-deploy

mkdir -p /data/USER/yigraph-deploy/yigraph-workspace
tar -xzf yigraph-bankc-workspace-YYYYMMDD-HHMMSS.tar.gz \
  -C /data/USER/yigraph-deploy/yigraph-workspace

# 仅在制作了 cache 包时执行：
tar -xzf yigraph-model-cache-YYYYMMDD-HHMMSS.tar.gz \
  -C /data/USER/yigraph-deploy/yigraph-workspace
```

解包后应存在：

```text
/data/USER/yigraph-deploy/YiGraph
/data/USER/yigraph-deploy/yigraph-workspace/datasets/data/AMLSimBankC/graph
```

`config/engine_config.yaml` 会在下一步 bootstrap 时创建并写入本实验所需的
Ollama/BGE 配置。

确保 cache 由实际运行用户拥有，并且不可被 group/world 写入。NLTK 会拒绝使用权限
过宽的 pickle/cache 路径：

```bash
if [[ -d /data/USER/yigraph-deploy/yigraph-workspace/cache ]]; then
  chmod -R go-w /data/USER/yigraph-deploy/yigraph-workspace/cache
fi
```

## 5. 创建 Python 环境并配置 YiGraph

推荐严格复现当前关键版本：

```bash
cd /data/USER/yigraph-deploy/YiGraph

bash scripts/bootstrap_bankc_benchmark.sh \
  --python python3.13 \
  --venv /data/USER/yigraph-deploy/YiGraph/.venv \
  --workspace /data/USER/yigraph-deploy/yigraph-workspace \
  --install-mode validated \
  --ollama-model qwen2.5:1.5b-instruct \
  --ollama-port 60050
```

该步骤会：

- 创建 `.venv`，安装当前验证过的 PyTorch cu126、PyG 和关键依赖版本；
- 以 editable 方式安装本次迁移的源码快照；
- 初始化缺失的 workspace 资源，但不覆盖已有数据；
- 将 provider 配置为 Ollama、BGE 配置为 CPU；
- 校验并注册 AMLSimBankC；
- 保存 `yigraph-workspace/bootstrap.log`。

若目标机无法访问 PyPI/PyTorch wheel index，需要提前制作适配该服务器的 wheelhouse；
不要从另一台机器直接复制 `.venv`。

## 6. 启动 Ollama

仓库不会安装或守护 Ollama。先确认命令存在：

```bash
command -v ollama
```

在目标服务器启动独立服务：

```bash
mkdir -p /data/USER/yigraph-deploy/yigraph-workspace/logs

OLLAMA_HOST=127.0.0.1:60050 \
OLLAMA_NUM_PARALLEL=1 \
OLLAMA_MAX_QUEUE=512 \
nohup ollama serve \
  > /data/USER/yigraph-deploy/yigraph-workspace/logs/ollama.log 2>&1 &

echo $! > /data/USER/yigraph-deploy/yigraph-workspace/logs/ollama.pid

OLLAMA_HOST=http://127.0.0.1:60050 \
ollama pull qwen2.5:1.5b-instruct

curl -fsS http://127.0.0.1:60050/api/tags
```

YiGraph 客户端实际连接 `localhost:<engine_config.yaml 中的 port>`，仅设置
`OLLAMA_HOST` 不能改变 YiGraph 的连接端口。脚本默认把两处都设为 60050。

这里显式固定 `OLLAMA_NUM_PARALLEL=1`，用于复现当前实验的单模型 LLM 排队基线；
后续若研究 LLM server parallelism，应把它作为独立自变量，而不是在跨服务器复现时
顺手改变。

配置文件中的 `ollama.device` 也不负责把 Ollama 固定到某张 GPU；Ollama 使用哪些
GPU 由 Ollama 服务进程的环境和部署方式决定。

单 GPU 实验会让 Ollama 与 PyG 共享该 GPU，这正是当前 CPU–GPU–LLM 竞争实验的
默认设置。双 GPU 服务器若希望隔离 LLM 与图学习，可让 Ollama 只看物理 GPU 0，
benchmark 只看物理 GPU 1：

```bash
CUDA_VISIBLE_DEVICES=0 OLLAMA_HOST=127.0.0.1:60050 ollama serve

# 后面的 benchmark 使用：--cuda-visible-devices 1 --pyg-device cuda:0
```

这里的 `cuda:0` 是 benchmark 可见集合中的逻辑 GPU 0，即物理 GPU 1。

## 7. 每次运行前做 fail-fast 验收

```bash
cd /data/USER/yigraph-deploy/YiGraph

export YIGRAPH_HOME=/data/USER/yigraph-deploy/yigraph-workspace
export LLAMA_INDEX_CACHE_DIR="$YIGRAPH_HOME/cache/llama_index"
export NLTK_DATA="$YIGRAPH_HOME/cache/nltk"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

.venv/bin/python scripts/check_bankc_benchmark_env.py \
  --workspace "$YIGRAPH_HOME" \
  --repo /data/USER/yigraph-deploy/YiGraph \
  --pyg-device cuda:0 \
  --json-output /tmp/yigraph-bankc-preflight.json
```

预检只有在以下条件都成立时才返回 0：

- 使用 Python 3.11+ 且所需包均可 import；
- 当前源码包含请求级 Scheduler 隔离和 BankC heavy workload；
- BankC 行数和 SHA-256 与参考数据一致，并已注册 Schema；
- PyTorch 能在指定 GPU 上真实分配 tensor 并完成矩阵运算；
- Ollama 端口可达并已安装指定模型。

suite 调用 preflight 时还会发送一次空的 `/api/generate` 请求，在正式计时前加载模型并
设置 `keep_alive=-1`。这避免把冷模型装载混入 1-user 请求 latency；模型仍会占用其
实际使用的 GPU/CPU 内存，因此后续资源竞争是真实的。

BGE/NLTK cache 不完整会产生 warning；有外网时首次运行可下载，无外网时应先复制
cache。CUDA 不可用、Ollama 不可达或数据不一致均为 error，不能开始正式实验。

## 8. 先做单用户 smoke test

先只跑同构 1 用户，确认完整的“自然语言规划 → CPU betweenness → GPU GAT → LLM
汇总”链路：

```bash
cd /data/USER/yigraph-deploy/YiGraph

bash scripts/run_bankc_scalability_suite.sh \
  --mode homogeneous \
  --users 1 \
  --repetitions 1 \
  --workspace /data/USER/yigraph-deploy/yigraph-workspace \
  --python /data/USER/yigraph-deploy/YiGraph/.venv/bin/python \
  --cuda-visible-devices 0 \
  --pyg-device cuda:0
```

成功标准：

- `suite-status.tsv` 中 homogeneous 的 `exit_code` 为 0；
- `homogeneous/manifest.json` 的状态为 completed；
- `homogeneous/summary.csv` 中 failed 为 0；
- `execution.log` 中能看到 `betweenness_centrality` 和
  `gat_node_classification`，且 GAT 设备为 `cuda:0`；
- `resources/resources.csv` 中有 GPU 采样。

## 9. 正式运行 1/2/4/8 用户同构与异构实验

单用户通过后执行：

```bash
cd /data/USER/yigraph-deploy/YiGraph

bash scripts/run_bankc_scalability_suite.sh \
  --mode all \
  --users 1,2,4,8 \
  --repetitions 1 \
  --workspace /data/USER/yigraph-deploy/yigraph-workspace \
  --python /data/USER/yigraph-deploy/YiGraph/.venv/bin/python \
  --cuda-visible-devices 0 \
  --pyg-device cuda:0
```

默认 workload 与本轮已完成实验一致：

- 同构：每个用户执行相同的三步 DAG，CPU sampled betweenness `k=128` 与 GPU
  GAT（2 层、32 hidden、10 epochs）并行，最后汇总；
- 异构：每个用户发出 3 个请求，等比例混合
  `betweenness + PageRank`、`PageRank + GCN`、`betweenness + GAT`；
- 两者均使用 `shared` 真并发模式、request-scoped Scheduler、
  `--reuse-engine-across-scales` 和 preload-global 图复用；
- final answer 上限为 384 tokens，避免异常长输出造成 head-of-line blocking；
- 默认分别使用 600 秒和 900 秒 per-request timeout。

若只运行异构：

```bash
bash scripts/run_bankc_scalability_suite.sh \
  --mode heterogeneous \
  --users 1,2,4,8 \
  --workspace /data/USER/yigraph-deploy/yigraph-workspace \
  --cuda-visible-devices 0 \
  --pyg-device cuda:0
```

## 10. 输出目录与日志

脚本每次创建新的
`results/bankc-scalability-YYYYMMDD-HHMMSS/`，已有目录不会被覆盖：

```text
bankc-scalability-.../
├── suite.log
├── suite-status.tsv
├── preflight.json
├── machine.txt
├── pip-freeze.txt
├── git-head.txt
├── git-status.txt
├── homogeneous/
│   ├── command.sh
│   ├── launcher.log
│   ├── execution.log
│   ├── manifest.json
│   ├── summary.csv
│   ├── raw/
│   ├── resources/resources.csv
│   ├── resources/resources.jsonl
│   ├── stage-summary/request_stage_summary.csv
│   ├── stage-summary/operator_metrics.csv
│   ├── scale-summary/scale_stage_summary.csv
│   └── scale-summary/scale_workload_stage_summary.csv
└── heterogeneous/
    └── 同上
```

关键文件含义：

- `command.sh`：完整、可复制的实际命令；
- `execution.log`：完整控制台、自然语言 workload、LLM/MCP/算子阶段事件与报错；
- `manifest.json`：参数、版本、CUDA 设备、每个 scale 的结果；
- `summary.csv`：吞吐、平均/P50/P95/P99 latency、成功率和最大并发；
- `request_stage_summary.csv`：每个请求的 LLM、图初始化、CPU、GPU 和后处理时间；
- `operator_metrics.csv`：每个算法、执行引擎、设备和耗时；
- `resources.csv/jsonl`：主进程及 MCP 子进程的 CPU/RSS/线程，以及所有可见 GPU
  的利用率、显存和 GPU process PID；
- `scale_stage_summary.csv`：按照用户数汇总的 LLM/CPU/GPU/关键路径时间。

Ollama 是独立 daemon，不是 benchmark 进程的子进程。因此
`process_tree_cpu_percent` 不包含 Ollama 自身 CPU；host CPU 和 GPU process 列表会包含
它，而 LLM 推理阶段耗时由 `YIGRAPH_STAGE` 事件记录。

## 11. 常见故障

### `ModuleNotFoundError: sympy`

使用了系统 Python。所有命令必须显式使用当前源码下的 `.venv/bin/python`，不要只写
`python`。

### `torch.cuda.is_available() is False`

依次检查：

```bash
nvidia-smi
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
```

若 PyTorch 显示 `+cpu`，安装了 CPU wheel；重新使用 bootstrap 的 `validated` 模式。
若 `nvidia-smi` 本身失败，先修复驱动/容器 GPU 映射。

### Ollama 可访问，但 preflight 说模型不存在

检查端口和模型名必须完全一致：

```bash
curl -fsS http://127.0.0.1:60050/api/tags
OLLAMA_HOST=http://127.0.0.1:60050 ollama pull qwen2.5:1.5b-instruct
```

### 只复制了 CSV，YiGraph 报 dataset not found

数据集发现还依赖：

- `datasets/dataset_schemas/datasets.yaml` 中的 AMLSimBankC 条目；
- `datasets/dataset_schemas/AMLSimBankC/graph_schemas.yaml`；
- CSV 的相对路径布局。

重新运行 `configure_bankc_benchmark_workspace.py` 会校验并注册它们。

### 第一次启动停在 embedding 下载

目标机没有完整 BGE cache。复制 model-cache 包，或允许服务器下载约 1.3 GiB 模型。
只有 cache 完整后才能启用 `HF_HUB_OFFLINE=1` 或
`TRANSFORMERS_OFFLINE=1`。

### 某个 scale 失败后是否还保留结果

保留。benchmark 每完成一个 scale 就刷新 raw report、manifest 和 summary；suite 也会
继续尝试另一个 workload，并在 `suite-status.tsv` 记录各自退出码。不要在失败后复用
同一个输出目录，修复问题后重新启动一次新 run。
