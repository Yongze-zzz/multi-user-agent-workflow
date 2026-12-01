"""
PyG algorithm-level tool registry.

每个工具 = backbone× task
工具名格式：run_{backbone}_{task}，例如 run_gcn_node_classification

"""

import logging
import os
import time
from typing import Callable, Dict, Any, Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv

from aag.computing_engine.networkx_server.dynamic_tool_registry import GenericToolOutput
from aag.computing_engine.pyg.dynamic_tool_registry import GraphDataConverter
from aag.utils.stage_tracing import log_stage_event, stage_timer

logger = logging.getLogger(__name__)


def _configure_torch_cpu_runtime() -> None:
    """Apply explicit C++ thread-pool budgets before the first PyG operator."""
    intraop = os.getenv("YIGRAPH_PYG_CPU_THREADS")
    interop = os.getenv("YIGRAPH_PYG_INTEROP_THREADS")
    if intraop:
        threads = int(intraop)
        if threads <= 0:
            raise ValueError("YIGRAPH_PYG_CPU_THREADS must be positive")
        torch.set_num_threads(threads)
    if interop:
        threads = int(interop)
        if threads <= 0:
            raise ValueError("YIGRAPH_PYG_INTEROP_THREADS must be positive")
        try:
            torch.set_num_interop_threads(threads)
        except RuntimeError as exception:
            # PyTorch permits setting this only before inter-op work starts.
            logger.warning("Unable to set PyG inter-op threads: %s", exception)


_configure_torch_cpu_runtime()


def _device_placement(device: torch.device) -> Dict[str, Any]:
    """Return process and CUDA-visibility metadata for placement auditing."""
    placement: Dict[str, Any] = {
        "worker_pid": os.getpid(),
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "execution_backend": (
            "torch_pyg_cuda" if device.type == "cuda" else "torch_pyg_cpu"
        ),
        "torch_intraop_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
    }
    if device.type != "cuda":
        return placement

    logical_index = device.index
    if logical_index is None:
        logical_index = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(logical_index)
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    selectors = [item.strip() for item in visible.split(",")] if visible else []
    placement.update(
        {
            "cuda_logical_index": int(logical_index),
            "cuda_device_name": properties.name,
            "cuda_device_uuid": str(getattr(properties, "uuid", "")) or None,
            "cuda_physical_selector": (
                selectors[logical_index] if logical_index < len(selectors) else None
            ),
        }
    )
    return placement


def _resolve_torch_device(requested_device: Optional[str] = None) -> torch.device:
    """Resolve the PyG execution device, preferring CUDA with a CPU fallback."""
    configured_device = (requested_device or "auto").strip().lower()
    if not configured_device:
        configured_device = "auto"

    if configured_device == "auto":
        configured_device = os.getenv("YIGRAPH_PYG_DEVICE", "auto").strip().lower()
    if not configured_device or configured_device == "auto":
        configured_device = "cuda:0" if torch.cuda.is_available() else "cpu"

    device = torch.device(configured_device)
    if device.type != "cuda":
        return device

    if not torch.cuda.is_available():
        logger.warning(
            "⚠️ Requested PyG device '%s', but CUDA is unavailable; falling back to CPU",
            configured_device,
        )
        return torch.device("cpu")

    device_index = device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    if device_index >= torch.cuda.device_count():
        logger.warning(
            "⚠️ Requested PyG device '%s', but only %s CUDA device(s) are visible; "
            "falling back to CPU",
            configured_device,
            torch.cuda.device_count(),
        )
        return torch.device("cpu")

    return device


def _extract_numeric_features(graph, node_ids: list, exclude_fields: set) -> torch.Tensor:
    """
    从节点属性中自动提取数值特征矩阵。
    跳过标签字段、ID 字段和无法转换为 float 的列。
    若无可用属性列，回退到节点度作为特征。
    """
    if not node_ids:
        return torch.zeros((0, 1), dtype=torch.float)

    # 收集所有节点的属性字典
    all_props = []
    for nid in node_ids:
        attrs = graph.nodes[nid]
        props = attrs.get("properties", attrs)
        all_props.append(props)

    # 找出可以转为 float 的列（排除 label 字段）
    sample = all_props[0] if all_props else {}
    numeric_cols = []
    for col in sample:
        if col in exclude_fields:
            continue
        try:
            float(sample[col])
            numeric_cols.append(col)
        except (ValueError, TypeError):
            pass

    if not numeric_cols:
        # 回退：节点度
        degrees = dict(graph.degree())
        return torch.tensor([[float(degrees[n])] for n in node_ids], dtype=torch.float)

    rows = []
    for props in all_props:
        row = []
        for col in numeric_cols:
            try:
                row.append(float(props.get(col, 0.0) or 0.0))
            except (ValueError, TypeError):
                row.append(0.0)
        rows.append(row)

    feat = torch.tensor(rows, dtype=torch.float)

    # 对每一列做 min-max 归一化，避免量纲差异
    col_min = feat.min(dim=0).values
    col_max = feat.max(dim=0).values
    col_range = (col_max - col_min).clamp(min=1e-8)
    feat = (feat - col_min) / col_range

    logger.info(f"✅ 自动提取 {len(numeric_cols)} 个数值特征列: {numeric_cols}")
    return feat


# ============================================================================
# 配置表：backbone 和 task
# ============================================================================

BACKBONE_CONFIGS = {
    "gcn": {
        "conv_class": GCNConv,
        "conv_kwargs": {},
        "description": "GCN (Graph Convolutional Network) - 适合同质图，计算高效",
    },
    "gat": {
        "conv_class": GATConv,
        # concat=False：多头输出取均值而非拼接，保持输出维度统一
        "conv_kwargs": {"heads": 4, "concat": False},
        "description": "GAT (Graph Attention Network) - 通过注意力机制自适应聚合邻居",
    },
    "graphsage": {
        "conv_class": SAGEConv,
        "conv_kwargs": {},
        "description": "GraphSAGE - 邻居采样聚合，支持大图归纳学习",
    },
}

TASK_NAMES = ["node_classification", "link_prediction"]

TASK_DESCRIPTIONS = {
    "node_classification": (
        "使用 {backbone} backbone 进行节点分类。"
        "必须提供 node_labels_field 参数（节点属性字段名字符串，如 \"prior_sar_count\" 或 \"is_fraud\"），"
        "系统将自动从图中读取该字段作为分类标签。请勿传入 node_labels 字典，应使用 node_labels_field 字段名。"
        "自动划分训练/测试集，返回测试准确率和每个已标注节点的预测类别。"
        "device 可指定 auto、cpu 或 cuda:N；默认 auto 优先使用 CUDA。"
    ),
    "link_prediction": (
        "使用 {backbone} backbone 进行链接预测（预测图中未来可能出现的边）。"
        "无需外部标签，自动从现有边划分训练/测试集并采样负例。"
        "返回 AUC 评分和 Top-10 最可能出现的新边。"
        "device 可指定 auto、cpu 或 cuda:N；默认 auto 优先使用 CUDA。"
    ),
}

# ============================================================================
# 多层 GNN backbone
# ============================================================================

class MultiLayerGNN(nn.Module):
    """
    通用多层 GNN backbone。

    层结构：
      第 1 层：conv(in_channels → hidden_channels) + ReLU + Dropout
      第 2..N-1 层：conv(hidden_channels → hidden_channels) + ReLU + Dropout
      第 N 层：conv(hidden_channels → hidden_channels)  # 最后一层不加激活，由 task head 决定
    """

    def __init__(
        self,
        conv_class,
        in_channels: int,
        hidden_channels: int,
        num_layers: int,
        **conv_kwargs,
    ):
        super().__init__()
        assert num_layers >= 1, "num_layers 至少为 1"

        self.convs = nn.ModuleList()
        self.convs.append(conv_class(in_channels, hidden_channels, **conv_kwargs))
        for _ in range(num_layers - 1):
            self.convs.append(conv_class(hidden_channels, hidden_channels, **conv_kwargs))

        self.dropout = nn.Dropout(p=0.5)

    def forward(self, x, edge_index):
        for i, conv_layer in enumerate(self.convs):
            x = conv_layer(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = self.dropout(x)
        return x


# ============================================================================
# 工具执行函数
# ============================================================================

def _execute_node_classification(
    backbone_name: str,
    conv_class,
    conv_kwargs: dict,
    processor_getter: Callable,
    kwargs: dict,
) -> str:
    """节点分类执行逻辑：多层 GNN + Linear head + CrossEntropy loss"""
    algo_name = f"{backbone_name}_node_classification"
    task_started = time.perf_counter()
    try:
        processor = processor_getter()
        if processor.graph is None:
            return GenericToolOutput(
                algorithm=algo_name, success=False,
                error="Graph not initialized",
                summary="请先调用 run_initialize_graph",
            ).model_dump_json()

        # 参数
        num_layers      = kwargs["num_layers"]
        hidden_channels = kwargs["hidden_channels"]
        epochs          = kwargs["epochs"]
        lr              = kwargs["lr"]
        train_ratio     = kwargs["train_ratio"]
        node_features       = kwargs["node_features"]
        node_labels         = kwargs["node_labels"]
        node_labels_field   = kwargs.get("node_labels_field", "")
        device              = _resolve_torch_device(kwargs.get("device"))
        device_placement    = _device_placement(device)
        logger.info("🖥️ [%s] PyG execution device: %s", algo_name, device)
        log_stage_event(
            logger,
            "instant",
            "compute.device",
            algorithm=algo_name,
            engine="pyg",
            device=str(device),
            **device_placement,
        )

        # 从图节点属性自动读取标签
        if not node_labels and node_labels_field:
            raw = {}
            for nid, attrs in processor.graph.nodes(data=True):
                props = attrs.get("properties", attrs)
                if node_labels_field in props:
                    raw[str(nid)] = props[node_labels_field]
            if raw:
                def _to_int_label(v):
                    # numpy scalar → Python native
                    if hasattr(v, 'item'):
                        v = v.item()
                    if isinstance(v, bool):
                        return int(v)
                    if isinstance(v, (int, float)):
                        return int(v)
                    if isinstance(v, str):
                        low = v.strip().lower()
                        if low in ('true', '1', 'yes'):
                            return 1
                        if low in ('false', '0', 'no', ''):
                            return 0
                        return int(float(low))
                    raise ValueError(f"Cannot convert {type(v)} to int label")

                try:
                    node_labels = {k: _to_int_label(v) for k, v in raw.items()}
                except (ValueError, TypeError):
                    categories = sorted(set(str(v) for v in raw.values()))
                    cat_map = {c: i for i, c in enumerate(categories)}
                    node_labels = {k: cat_map[str(v)] for k, v in raw.items()}

        if not node_labels:
            return GenericToolOutput(
                algorithm=algo_name, success=False,
                error="node_labels_field is required for node classification",
                summary='请提供 node_labels_field 参数（节点属性字段名，如 "prior_sar_count" 或 "is_fraud"），系统将自动从图中提取标签。',
            ).model_dump_json()

        label_dist = {}
        for v in node_labels.values():
            label_dist[v] = label_dist.get(v, 0) + 1
        logger.info(f"[{algo_name}] label distribution: {label_dist}, num_classes={len(label_dist)}")

        # 节点 ID → 索引映射（先建好，特征提取要用）
        # PyG's from_networkx() uses NetworkX insertion order for edge_index.
        # Keep exactly that order so features, labels, and reported node IDs align.
        node_ids = list(processor.graph.nodes())

        # 图数据转换：若未提供特征，自动从节点属性提取数值列
        if node_features:
            feat_tensor = torch.tensor(node_features, dtype=torch.float)
        else:
            feat_tensor = _extract_numeric_features(
                processor.graph, node_ids, exclude_fields={node_labels_field}
            )
        pyg_data = GraphDataConverter.networkx_to_pyg(processor.graph, feat_tensor)
        id_to_idx = {str(nid): idx for idx, nid in enumerate(node_ids)}
        num_nodes = len(node_ids)

        # 构建标签 tensor（-1 表示无标签节点）
        y = torch.full((num_nodes,), -1, dtype=torch.long)
        for nid, label in node_labels.items():
            if str(nid) in id_to_idx:
                y[id_to_idx[str(nid)]] = int(label)

        labeled_indices = (y >= 0).nonzero(as_tuple=True)[0]
        if len(labeled_indices) < 2:
            return GenericToolOutput(
                algorithm=algo_name, success=False,
                error="Not enough labeled nodes (need >= 2)",
                summary="标注节点数量不足，至少需要 2 个",
            ).model_dump_json()

        # 训练 / 测试 mask
        perm = torch.randperm(len(labeled_indices))
        train_size = max(1, int(len(labeled_indices) * train_ratio))
        train_idx = labeled_indices[perm[:train_size]]
        test_idx  = labeled_indices[perm[train_size:]]

        train_mask = torch.zeros(num_nodes, dtype=torch.bool)
        test_mask  = torch.zeros(num_nodes, dtype=torch.bool)
        train_mask[train_idx] = True
        test_mask[test_idx]   = True

        # PyG Data, labels, and masks must reside on the same device as the model.
        with stage_timer(
            logger,
            "gpu.transfer_h2d",
            algorithm=algo_name,
            device=str(device),
        ):
            pyg_data  = pyg_data.to(device)
            y         = y.to(device)
            train_mask = train_mask.to(device)
            test_mask  = test_mask.to(device)

        # 构建模型
        num_classes = len(set(node_labels.values()))
        in_channels = pyg_data.x.size(1)

        backbone  = MultiLayerGNN(
            conv_class, in_channels, hidden_channels, num_layers, **conv_kwargs
        ).to(device)
        head      = nn.Linear(hidden_channels, num_classes).to(device)
        optimizer = torch.optim.Adam(
            list(backbone.parameters()) + list(head.parameters()), lr=lr
        )

        # 类别权重
        train_labels = y[train_mask]
        class_counts = torch.bincount(train_labels, minlength=num_classes).float()
        class_counts = class_counts.clamp(min=1)
        class_weights = (1.0 / class_counts)
        class_weights = class_weights / class_weights.sum() * num_classes

        # 训练循环
        backbone.train()
        head.train()
        loss_history = []

        gpu_start = gpu_end = None
        if device.type == "cuda":
            gpu_start = torch.cuda.Event(enable_timing=True)
            gpu_end = torch.cuda.Event(enable_timing=True)
            gpu_start.record()
        kernel_wall_started = time.perf_counter()

        for epoch in range(epochs):
            optimizer.zero_grad()
            emb    = backbone(pyg_data.x, pyg_data.edge_index)
            logits = head(emb)
            loss   = F.cross_entropy(logits[train_mask], y[train_mask], weight=class_weights)
            loss.backward()
            optimizer.step()
            loss_history.append(round(loss.item(), 4))

            if (epoch + 1) % 50 == 0:
                logger.info(f"[{algo_name}] Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

        # 评估
        backbone.eval()
        head.eval()
        with torch.no_grad():
            emb    = backbone(pyg_data.x, pyg_data.edge_index)
            logits = head(emb)
            pred   = logits.argmax(dim=1)

        test_acc = 0.0
        if test_mask.any().item():
            test_acc = (pred[test_mask] == y[test_mask]).float().mean().item()

        gpu_kernel_ms = 0.0
        if gpu_start is not None and gpu_end is not None:
            gpu_end.record()
            gpu_end.synchronize()
            gpu_kernel_ms = float(gpu_start.elapsed_time(gpu_end))
        kernel_wall_s = time.perf_counter() - kernel_wall_started
        peak_memory_bytes = (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else 0
        )
        log_stage_event(
            logger,
            "end",
            "gpu.kernel" if device.type == "cuda" else "pyg.kernel",
            algorithm=algo_name,
            engine="pyg",
            device=str(device),
            wall_s=round(kernel_wall_s, 6),
            gpu_kernel_ms=round(gpu_kernel_ms, 3),
            peak_memory_bytes=peak_memory_bytes,
            peak_memory_scope="process_device",
            gpu_timing_scope="cuda_event_default_stream_elapsed",
        )

        pred_cpu = pred.detach().cpu()
        y_cpu = y.detach().cpu()

        # 汇总结果：只返回有标签节点的预测
        labeled_mask = y_cpu >= 0
        predictions = {
            str(node_ids[i]): {
                "predicted": pred_cpu[i].item(),
                "true": y_cpu[i].item(),
            }
            for i in range(num_nodes)
            if labeled_mask[i]
        }

        # 全图所有节点的预测（含无标签节点）
        all_predictions = {
            str(node_ids[i]): pred_cpu[i].item()
            for i in range(num_nodes)
        }

        # 预测类别 != 0 的节点（0 视为"正常"），返回 list 方便 post-processing
        suspicious_node_ids = [
            nid for nid, cls in all_predictions.items() if cls != 0
        ]

        result = {
            "backbone":             backbone_name,
            "task":                 "node_classification",
            "device":               str(device),
            "gpu_kernel_ms":         round(gpu_kernel_ms, 3),
            "task_wall_s":           round(time.perf_counter() - task_started, 6),
            "peak_memory_bytes":     peak_memory_bytes,
            "peak_memory_scope":     "process_device",
            "gpu_timing_scope":      "cuda_event_default_stream_elapsed",
            **device_placement,
            "num_layers":           num_layers,
            "num_classes":          num_classes,
            "num_features":         int(pyg_data.x.size(1)),
            "train_nodes":          int(train_mask.sum().item()),
            "test_nodes":           int(test_mask.sum().item()),
            "test_accuracy":        round(test_acc, 4),
            "final_loss":           loss_history[-1] if loss_history else 0.0,
            "suspicious_nodes":     suspicious_node_ids,
            "suspicious_count":     len(suspicious_node_ids),
            "all_predictions":      all_predictions,
            "labeled_predictions":  predictions,
        }

        return GenericToolOutput(
            algorithm=algo_name, success=True, result=result,
            summary=(
                f"{backbone_name.upper()} 节点分类完成，测试准确率: {test_acc:.2%}，"
                f"识别可疑节点: {len(suspicious_node_ids)} 个，设备: {device}"
            ),
        ).model_dump_json()

    except Exception as e:
        logger.error(f"❌ {algo_name} error: {e}", exc_info=True)
        return GenericToolOutput(
            algorithm=algo_name, success=False,
            error=str(e), summary=f"{algo_name} 执行失败",
        ).model_dump_json()


def _execute_link_prediction(
    backbone_name: str,
    conv_class,
    conv_kwargs: dict,
    processor_getter: Callable,
    kwargs: dict,
) -> str:
    """链接预测执行逻辑：多层 GNN + 点积解码器 + BCE loss"""
    algo_name = f"{backbone_name}_link_prediction"
    task_started = time.perf_counter()
    try:
        processor = processor_getter()
        if processor.graph is None:
            return GenericToolOutput(
                algorithm=algo_name, success=False,
                error="Graph not initialized",
                summary="请先调用 run_initialize_graph",
            ).model_dump_json()

        # 参数
        num_layers      = kwargs["num_layers"]
        hidden_channels = kwargs["hidden_channels"]
        epochs          = kwargs["epochs"]
        lr              = kwargs["lr"]
        train_ratio     = kwargs["train_ratio"]
        node_features   = kwargs["node_features"]
        device          = _resolve_torch_device(kwargs.get("device"))
        device_placement = _device_placement(device)
        logger.info("🖥️ [%s] PyG execution device: %s", algo_name, device)
        log_stage_event(
            logger,
            "instant",
            "compute.device",
            algorithm=algo_name,
            engine="pyg",
            device=str(device),
        )

        # 图数据转换：若未提供特征，自动从节点属性提取数值列
        node_ids = list(processor.graph.nodes())
        if node_features:
            feat_tensor = torch.tensor(node_features, dtype=torch.float)
        else:
            feat_tensor = _extract_numeric_features(processor.graph, node_ids, exclude_fields=set())
        pyg_data = GraphDataConverter.networkx_to_pyg(processor.graph, feat_tensor)
        with stage_timer(
            logger,
            "gpu.transfer_h2d",
            algorithm=algo_name,
            device=str(device),
        ):
            pyg_data = pyg_data.to(device)

        edge_index = pyg_data.edge_index
        num_edges  = edge_index.size(1)
        num_nodes  = pyg_data.num_nodes

        if num_edges < 4:
            return GenericToolOutput(
                algorithm=algo_name, success=False,
                error="Not enough edges (need >= 4)",
                summary="边数量不足，至少需要 4 条边",
            ).model_dump_json()

        # 划分训练 / 测试正样本边
        perm       = torch.randperm(num_edges, device=device)
        train_size = max(2, int(num_edges * train_ratio))

        train_edge_index    = edge_index[:, perm[:train_size]]
        test_pos_edge_index = edge_index[:, perm[train_size:]]

        # 已有边集合（用于负采样排除）
        edge_index_cpu = edge_index.detach().cpu()
        existing_edges = set(
            zip(edge_index_cpu[0].tolist(), edge_index_cpu[1].tolist())
        )

        def _sample_neg_edges(n: int) -> torch.Tensor:
            """随机采样 n 条不存在的边"""
            neg = []
            attempts = 0
            while len(neg) < n and attempts < n * 20:
                src = torch.randint(0, num_nodes, (1,)).item()
                dst = torch.randint(0, num_nodes, (1,)).item()
                if src != dst and (src, dst) not in existing_edges:
                    neg.append([src, dst])
                attempts += 1
            if not neg:
                return torch.zeros((2, 0), dtype=torch.long, device=device)
            return torch.tensor(neg, dtype=torch.long, device=device).t()

        def _decode(z: torch.Tensor, ei: torch.Tensor) -> torch.Tensor:
            """点积解码器：节点对 embedding 内积"""
            return (z[ei[0]] * z[ei[1]]).sum(dim=1)

        # 构建模型
        in_channels = pyg_data.x.size(1)
        backbone    = MultiLayerGNN(
            conv_class, in_channels, hidden_channels, num_layers, **conv_kwargs
        ).to(device)
        optimizer   = torch.optim.Adam(backbone.parameters(), lr=lr)

        # 训练循环
        backbone.train()
        loss_history = []

        gpu_start = gpu_end = None
        if device.type == "cuda":
            gpu_start = torch.cuda.Event(enable_timing=True)
            gpu_end = torch.cuda.Event(enable_timing=True)
            gpu_start.record()
        kernel_wall_started = time.perf_counter()

        for epoch in range(epochs):
            optimizer.zero_grad()

            z        = backbone(pyg_data.x, train_edge_index)
            pos_pred = _decode(z, train_edge_index)
            neg_ei   = _sample_neg_edges(train_edge_index.size(1))
            neg_pred = (
                _decode(z, neg_ei)
                if neg_ei.size(1) > 0
                else torch.empty((0,), dtype=pos_pred.dtype, device=device)
            )

            preds  = torch.cat([pos_pred, neg_pred])
            labels = torch.cat([
                torch.ones_like(pos_pred),
                torch.zeros_like(neg_pred),
            ])
            loss = F.binary_cross_entropy_with_logits(preds, labels)
            loss.backward()
            optimizer.step()
            loss_history.append(round(loss.item(), 4))

            if (epoch + 1) % 50 == 0:
                logger.info(f"[{algo_name}] Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")

        # 评估
        backbone.eval()
        with torch.no_grad():
            z = backbone(pyg_data.x, train_edge_index)

            pos_pred = _decode(z, test_pos_edge_index).sigmoid()
            neg_ei   = _sample_neg_edges(test_pos_edge_index.size(1))
            neg_pred = (
                _decode(z, neg_ei).sigmoid()
                if neg_ei.size(1) > 0
                else torch.empty((0,), dtype=pos_pred.dtype, device=device)
            )

        gpu_kernel_ms = 0.0
        if gpu_start is not None and gpu_end is not None:
            gpu_end.record()
            gpu_end.synchronize()
            gpu_kernel_ms = float(gpu_start.elapsed_time(gpu_end))
        kernel_wall_s = time.perf_counter() - kernel_wall_started
        peak_memory_bytes = (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else 0
        )
        log_stage_event(
            logger,
            "end",
            "gpu.kernel" if device.type == "cuda" else "pyg.kernel",
            algorithm=algo_name,
            engine="pyg",
            device=str(device),
            wall_s=round(kernel_wall_s, 6),
            gpu_kernel_ms=round(gpu_kernel_ms, 3),
            peak_memory_bytes=peak_memory_bytes,
            peak_memory_scope="process_device",
            gpu_timing_scope="cuda_event_default_stream_elapsed",
        )

        # AUC
        auc = 0.5
        if neg_pred.size(0) > 0:
            try:
                from sklearn.metrics import roc_auc_score
                all_preds  = torch.cat([pos_pred, neg_pred]).detach().cpu().numpy()
                all_labels = torch.cat([
                    torch.ones_like(pos_pred),
                    torch.zeros_like(neg_pred),
                ]).detach().cpu().numpy()
                auc = float(roc_auc_score(all_labels, all_preds))
            except Exception:
                pass

        # Top-10 预测新边（从负样本中取概率最高的）
        node_ids = list(processor.graph.nodes())
        top_links = []
        if neg_ei.size(1) > 0:
            probs = neg_pred.detach().cpu().tolist()
            neg_ei_cpu = neg_ei.detach().cpu()
            for i, prob in enumerate(probs):
                top_links.append({
                    "src": str(node_ids[neg_ei_cpu[0, i].item()]),
                    "dst": str(node_ids[neg_ei_cpu[1, i].item()]),
                    "probability": round(prob, 4),
                })
            top_links.sort(key=lambda x: x["probability"], reverse=True)
            top_links = top_links[:10]

        result = {
            "backbone":           backbone_name,
            "task":               "link_prediction",
            "device":             str(device),
            "gpu_kernel_ms":       round(gpu_kernel_ms, 3),
            "task_wall_s":         round(time.perf_counter() - task_started, 6),
            "peak_memory_bytes":   peak_memory_bytes,
            "peak_memory_scope":   "process_device",
            "gpu_timing_scope":    "cuda_event_default_stream_elapsed",
            **device_placement,
            "num_layers":         num_layers,
            "train_edges":        int(train_size),
            "test_edges":         int(test_pos_edge_index.size(1)),
            "auc":                round(auc, 4),
            "final_loss":         loss_history[-1] if loss_history else 0.0,
            "top_predicted_links": top_links,
        }

        return GenericToolOutput(
            algorithm=algo_name, success=True, result=result,
            summary=(
                f"{backbone_name.upper()} 链接预测完成，AUC: {auc:.4f}，设备: {device}"
            ),
        ).model_dump_json()

    except Exception as e:
        logger.error(f"❌ {algo_name} error: {e}", exc_info=True)
        return GenericToolOutput(
            algorithm=algo_name, success=False,
            error=str(e), summary=f"{algo_name} 执行失败",
        ).model_dump_json()


# ============================================================================
# 工具工厂函数（闭包，不使用 exec）
# ============================================================================

def _create_algorithm_tool_function(
    backbone_name: str,
    task_name: str,
    conv_class,
    conv_kwargs: dict,
    processor_getter: Callable,
    post_processing_decorator: Callable,
) -> Callable:
    """
    用闭包捕获 backbone_name / task_name / conv_class / conv_kwargs，
    生成具体的工具函数。参数签名固定，不需要 exec。
    """

    def _tool_impl(
        num_layers: int = 2,
        hidden_channels: int = 64,
        epochs: int = 200,
        lr: float = 0.01,
        train_ratio: float = 0.8,
        node_features: Optional[List] = None,
        node_labels: Optional[Dict] = None,
        node_labels_field: str = "",
        device: str = "auto",
    ) -> str:
        kwargs = dict(
            num_layers=num_layers,
            hidden_channels=hidden_channels,
            epochs=epochs,
            lr=lr,
            train_ratio=train_ratio,
            node_features=node_features,
            node_labels=node_labels,
            node_labels_field=node_labels_field,
            device=device,
        )
        if task_name == "node_classification":
            return _execute_node_classification(
                backbone_name, conv_class, conv_kwargs, processor_getter, kwargs
            )
        else:
            return _execute_link_prediction(
                backbone_name, conv_class, conv_kwargs, processor_getter, kwargs
            )

    return post_processing_decorator(_tool_impl)


# ============================================================================
# 注册入口
# ============================================================================

def register_pyg_algorithm_tools(
    mcp,
    processor_getter: Callable,
    post_processing_decorator: Callable,
) -> int:
    """
    动态注册所有 backbone × task 组合工具到 MCP 服务器。
    每次新增 backbone 只需在 BACKBONE_CONFIGS 里加一条；
    每次新增 task 只需在 TASK_NAMES 和对应执行函数里扩展。
    """
    logger.info("🚀 开始注册 PyG 算法级工具...")
    registered_count = 0

    for backbone_name, backbone_cfg in BACKBONE_CONFIGS.items():
        for task_name in TASK_NAMES:
            tool_name = f"run_{backbone_name}_{task_name}"
            try:
                conv_class  = backbone_cfg["conv_class"]
                conv_kwargs = backbone_cfg["conv_kwargs"]
                description = TASK_DESCRIPTIONS[task_name].format(
                    backbone=backbone_cfg["description"]
                )

                tool_func = _create_algorithm_tool_function(
                    backbone_name=backbone_name,
                    task_name=task_name,
                    conv_class=conv_class,
                    conv_kwargs=conv_kwargs,
                    processor_getter=processor_getter,
                    post_processing_decorator=post_processing_decorator,
                )
                tool_func.__doc__ = description

                mcp.tool(name=tool_name, description=description)(tool_func)

                registered_count += 1
                logger.info(f"✅ 已注册算法工具: {tool_name}")

            except Exception as e:
                logger.error(f"❌ 注册失败 '{tool_name}': {e}", exc_info=True)

    logger.info(f"📊 算法级工具注册统计: ✅ {registered_count} 成功")
    return registered_count
