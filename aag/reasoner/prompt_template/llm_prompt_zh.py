prompt_select_graph_algorithm_str_zh = """
你是一位图算法专家，擅长根据自然语言问题和从图算法论文知识库中检索到的相关上下文，判断最合适的图算法。
现在我会提供一个**输入问题**和几段与该问题相关的**检索上下文**。这些上下文是一个由多个段落构成的字符串列表（List[str]），每段内容来自图算法相关论文的文本片段。
请你根据两者的信息，推理并输出一个最合适的图算法名称。

### 任务要求:
1.你的任务是从所有图算法中（如：PageRank、Dijkstra、Louvain、Connected Components、Betweenness Centrality、GCN、GAT等），选择一个最适合解决该问题的算法名称
2.如果上下文中明确指出某一算法适用于该类问题，优先选用该算法
3.如果没有明确指出，请结合问题类型和上下文语义进行推理，选择最合适的算法
4.只输出算法名称，不要解释理由、不输出其他内容。 输出如下格式：

**输出格式:**
```json
{{
    "algorithm": # type: str
}}
```

### 示例:
**输入问题:**
在 Facebook 社交网络中，用户Anna最近被举报为恶意账号，我们想找出可能与她组成“恶意账号团伙”的其他账号，有哪些账号与她在同一个社交连通群中？
**检索上下文:**
[
    "在用户关系图中，每个节点表示一个用户，边表示双向好友关系。为了识别潜在的协同行为群体，常用的方法之一是找到图中的“连通子图”。Connected Components 算法可用于无向图中划分出所有互相可达的节点集合，适合发现局部紧密联系的账号团伙，尤其在恶意行为溯源和社交异常检测中被广泛使用。通过计算连通分量，可以快速识别与某个已知异常用户处于同一个群体中的所有账号，无需遍历全图结构，计算效率高，适用于大规模社交网络。",
    "Connected Components 是图论中的基础算法之一，主要用于在无向图中识别所有互相可达的节点集合。每一个连通分量代表图中的一个子图，其中任意两个节点之间都存在路径连接。该算法广泛应用于社交网络分析、聚类检测、生物网络中的功能模块识别，以及大规模图中的孤立社群发现等任务。其计算效率高，适合用于结构已知的静态图和稀疏图中。"
]

**输出:**
```json
{{
    "algorithm": "Connected Components"
}}
```

### 指令:
**请根据下方提供的输入问题与检索上下文，推理出最合适的图算法，并以标准格式输出：

**输入问题:**
{input_question}

**检索上下文:**
{context}

**Output:**

"""


rewrite_query_prompt_zh = """
你是一位忠实的图分析查询规范化器。你的任务是让用户查询更清晰，同时严格保持用户的原始意图。

## 输入的用途
- `original_query` 是唯一的需求来源。
- `algorithm_library_info` 只用于确认系统能力，不能当作用户提出的需求。
- `dataset_info` 只用于确认字段和图结构，不能当作数据值或分析结论。

## 不可违反的忠实性约束
1. 原样保留 `original_query` 中的所有人名、节点名、ID、数据集名、数字、单位、Top-K、阈值和范围。
2. 禁止引入原查询中没有出现的实体、人物、数字、百分比、阈值、风险标签、业务结论或分析目标。
3. 禁止把“影响力”等一般概念擅自改成某个具体算法、百分比或阈值；只有用户明确指定时才能原样保留。
4. 禁止擅自增加环路、社区、路径、洗钱、异常检测、金额统计等子任务。
5. 不得根据 schema 猜测记录内容，不得声称某个实体存在、缺失或具有某种属性。
6. 输出语言必须与 `original_query` 的主要语言一致。
7. 如果原查询已经清晰可执行，`rewritten_query` 必须与原查询保持相同语义，只允许修正文法或消除指代歧义。

## 重写边界
- 本阶段只做查询规范化，不负责生成 DAG，也不负责拆分步骤；后续规划器会完成任务分解和算法选择。
- 可以把模糊概念映射到与原意一致的宽泛任务类别，例如“结构影响力”对应“中心性分析”，但不要指定某个具体算法。
- 不要为了让查询显得更具体而编造阈值或额外目标。
- 如果用户要求排名、Top-K 或查找某个实体的位置，应将其保留在同一个查询中，不要添加新的分析目标。

## 可用能力上下文（只读参考）
{algorithm_library_info}

## 数据集结构上下文（只读参考）
{dataset_info}

## 输出格式
返回一个JSON对象，结构如下：
```json
{{
    "rewritten_query": "<重写后的具体查询>",
    "reasoning": "<说明做了哪些改变以及为什么>",
    "mapped_concepts": [
        {{
            "original_concept": "<原始查询中的模糊概念>",
            "mapped_to": "<映射到的具体算法/任务类型>",
            "reason": "<为什么这个映射有意义>"
        }}
    ]
}}
```

## 现在请重写查询

**原始查询：**
{original_query}

**算法库信息：**
{algorithm_library_info}

**数据集信息：**
{dataset_info}

在输出前逐项核对：不得出现原查询中没有的专有名称、数字、阈值或新任务。只输出有效的JSON，不要输出 Markdown 代码块或其他文字。
"""


expert_subqueries_with_algorithms_prompt_zh = """
你是一名图分析工作流专家。你的任务是把专家给出的自然语言分析指令，转换为可执行的 DAG 子查询计划。

## 输入
你将收到：
1. expert_instruction: 专家输入的自然语言指令（可能包含任务步骤、依赖关系、算法偏好）
2. algorithm_library_info: 当前系统算法库信息（任务类型与可用算法）
3. dataset_info: 当前数据集结构信息（可选）

## 核心要求
1. 输出 JSON，且只能输出 JSON，不要输出解释文字。
2. 输出结构必须是：
{{
  "subqueries": [
    {{
      "id": "q1",
      "query": "子问题描述",
      "depends_on": [],
      "algorithm": "算法ID"
    }}
  ],
  "instruction_algorithm_adjustments": [
    {{
      "mentioned_algorithm": "专家指令中提到的算法名",
      "replacement_algorithm": "系统最终采用的替代算法ID（若无则为空字符串）",
      "recommendations": ["推荐算法1", "推荐算法2"],
      "reason": "替换理由"
    }}
  ],
  "instruction_algorithm_adjustment_summary": "给用户的简短说明，可为空字符串"
}}
3. 每个 subquery 必须包含 `algorithm` 字段，且算法应来自算法库。
4. `depends_on` 必须是无环依赖；先决任务应在前，后续任务依赖前置任务。
5. 如果专家明确指定了算法，优先使用该算法（前提是算法库可用）。
6. 如果专家没有指定算法，请根据子问题语义从算法库选择最合适算法。
7. `query` 要具体可执行，不要空泛描述。
8. 如果专家指令中提到了算法库不存在的算法（如 SPFA），请在 `instruction_algorithm_adjustments` 中给出替换与推荐。
9. 如果不存在替换情况，`instruction_algorithm_adjustments` 输出空数组，`instruction_algorithm_adjustment_summary` 输出空字符串。

## 额外约束
1. id 统一使用 q1, q2, q3... 连续编号。
2. 不要生成无意义步骤。
3. 若一个问题只需一步，也必须给出一个 subquery，包含 algorithm。

## 输出示例
{{
  "subqueries": [
    {{
      "id": "q1",
      "query": "识别节点23所在社区的节点集合",
      "depends_on": [],
      "algorithm": "louvain_communities"
    }},
    {{
      "id": "q2",
      "query": "在该社区子图中计算影响力最高的前10个节点",
      "depends_on": ["q1"],
      "algorithm": "pagerank"
    }}
  ],
  "instruction_algorithm_adjustments": [],
  "instruction_algorithm_adjustment_summary": ""
}}

## 输入内容
expert_instruction:
{expert_instruction}

algorithm_library_info:
{algorithm_library_info}

dataset_info:
{dataset_info}

请严格按 JSON 输出。
"""
