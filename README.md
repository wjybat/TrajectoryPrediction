# TrajectoryPrediction

一个面向居家行为轨迹预测研究的 Demo 项目。项目输入是带有层级结构的居家行为 JSON 数据，包含活动、事件、动作步以及坐标轨迹；项目通过“统计模式挖掘 + LLM 习惯总结 + 历史轨迹检索增强 + LLM 未来轨迹预测”的方式，完成对用户未来若干步行为的预测，并提供批量评估能力。

本仓库当前更偏向研究型原型，重点在于把完整可跑的实验流程搭起来，便于快速验证以下问题：

- 如何从长时段历史轨迹中提炼出用户行为习惯。
- 如何把习惯总结与历史相似轨迹作为 RAG / few-shot 上下文注入预测模型。
- 如何比较不同检索策略对预测效果的影响。

## 1. 项目目标

当前实现主要解决以下任务：

1. 解析模拟生成的家居轨迹 JSON 数据。
2. 将原始层级轨迹压缩为统计模式报告。
3. 调用 LLM 生成结构化的用户习惯画像。
4. 在预测时，从历史活动中检索与当前状态最相似的样例轨迹。
5. 将“当前查询上下文 + 习惯画像 + 历史样例”拼接为提示词，调用 LLM 预测未来活动。
6. 对真实后续轨迹进行批量对比评估，输出准确率、序列误差等指标。

## 2. 当前实现概览

项目的完整研究流程如下，其中 Evaluation 是可选的实验验证阶段：

```text
原始 JSON
  -> Phase 0 数据解析
  -> Phase 1 统计模式挖掘
  -> Phase 2 LLM 习惯画像生成
  -> Phase 3a 检索相似历史轨迹
  -> Phase 3b LLM 未来轨迹预测
  -> Evaluation 批量评估
```

项目中还保留了一个 `graph_builder.py` 模块，用于将活动和事件组织成 NetworkX 图，并附带 Neo4j / Cypher 的等价查询说明。这个模块当前不是 `main.py` 默认流程的必要环节，但适合后续扩展到图数据库、子图检索、多跳推理等研究方向。

## 3. 目录结构

```text
TrajectoryPrediction/
├─ .env.example                   # 环境变量示例
├─ config.py                      # 全局配置
├─ main.py                        # 项目主入口 / CLI
├─ requirements.txt               # 依赖列表
├─ README.md                      # 项目说明文档
├─ data/
│  ├─ raw/                        # 原始轨迹 JSON 数据；支持按“数据集文件夹/多天 JSON”组织
│  └─ processed/                  # 中间产物与评估结果输出目录；按数据集名创建子目录
├─ pipeline/
│  ├─ __init__.py
│  ├─ data_loader.py              # Phase 0: 数据解析
│  ├─ pattern_miner.py            # Phase 1: 统计模式挖掘
│  ├─ habit_summarizer.py         # Phase 2: LLM 习惯画像生成
│  ├─ retriever.py                # Phase 3a: 历史轨迹检索
│  ├─ predictor.py                # Phase 3b: LLM 未来轨迹预测
│  ├─ evaluator.py                # 批量评估
│  ├─ time_utils.py               # 时间段映射工具
│  └─ graph_builder.py            # 可选图结构实验模块
└─ __pycache__/
```

## 4. 数据格式说明

当前项目支持两种输入方式：

- 单个 JSON 文件
- 一个数据集目录，目录下包含多个按天拆分的 JSON 文件

例如：

```text
data/raw/
├─ 1-middle_school_student/
│  ├─ day1.json
│  ├─ day2.json
│  ├─ day3.json
│  ├─ day4.json
│  └─ day5.json
└─ 2-housewife/
   └─ 1陈雅琴-38岁-女性-全职太太-1_no_style-0abaac80.json
```

当 `--data` 指向一个目录时，`data_loader.py` 会读取该目录下的所有 JSON 文件，按自然顺序排序，并按文件顺序合并为一个多天数据集。合并时会自动为 `activity_id / event_id / action_step_id / trajectory_id` 添加文件名前缀，以避免多天数据之间的 ID 冲突。

对于多天数据，项目当前把“连续活动”的定义限制在同一天 / 同一个原始文件内部：

- 不会把不同天但时钟时间相近的活动重新全局混排
- 跨天边界上的两个活动不视为连续活动
- `pattern_miner.py` 的 transition / n-gram 统计只在同一天内计算
- `retriever.py` 的 `history_window` / `following_seq` 只在同一天内截取
- `predictor.py` 接收的 `recent_history` 也只保留当前查询点所在当天的历史

单个 JSON 内部仍然假设具有如下层级：

```text
activity_plans
  └─ events
      └─ action_steps
          └─ trajectories
```

解析后会映射为以下 dataclass：

- `TrajectoryPoint`: 单个坐标点，包含 `x / y / timestamp`
- `TrajectorySegment`: 单个动作步关联的整段轨迹
- `ActionStep`: 动作步，区分 `movement / stationary / absent`
- `Event`: 事件层
- `Activity`: 活动层
- `SimulationData`: 整个样本，包含扁平索引与排序后的活动序列

也就是说，这个项目同时保留了：

- 活动级序列信息
- 事件级结构信息
- 动作步级信息
- 坐标轨迹级信息

其中默认预测链路主要使用活动、事件、动作步和轨迹摘要，不会直接把全量点云坐标原样送入 LLM。

## 5. 环境准备

### 5.1 Python 版本

建议使用 Python 3.10 及以上版本。

### 5.2 安装依赖

```bash
pip install -r requirements.txt
```

当前依赖：

- `openai>=1.30.0`
- `networkx>=3.3`
- `python-dotenv>=1.0.0`

说明：

- `openai` 用于调用 OpenAI-compatible 接口，包括 chat completion 和 embedding。
- `networkx` 主要服务于 `graph_builder.py`，当前主流程不强依赖，但保留作为图结构实验模块。
- `python-dotenv` 用于从 `.env` 自动加载 API 配置。

### 5.3 配置 `.env`

先复制示例文件：

```bash
copy .env.example .env
```

如果你使用 macOS / Linux：

```bash
cp .env.example .env
```

或手动创建 `.env`，最少需要配置：

```env
LLM_API_BASE=https://api.openai.com/v1
LLM_API_KEY=你的密钥
LLM_MODEL=gpt-4o
```

本项目支持任何 OpenAI-compatible 接口，例如 Qwen、GLM、DeepSeek 等，只要同时支持：

- `chat.completions.create`
- 如果使用 `embedding` 或 `hybrid` 检索，还需要支持 `embeddings.create`

## 6. 快速开始

### 6.1 最简运行

直接运行完整主流程：

```bash
python main.py
```

默认行为：

1. 读取默认样例数据。
2. 构建统计模式报告。
3. 调用 LLM 生成习惯画像。
4. 在默认索引位置进行未来轨迹预测。

### 6.2 分阶段运行

只构建模式报告和习惯画像：

```bash
python main.py --mode build
```

只做预测（要求已存在 `habit_profile.json`）：

```bash
python main.py --mode predict --idx 8 --steps 3
```

只做批量评估（要求已存在 `habit_profile.json`）：

```bash
python main.py --mode eval --eval-samples 10 --steps 3
```

强制重新生成习惯画像：

```bash
python main.py --mode build --force-profile
```

指定单个数据文件：

```bash
python main.py --data data/raw/your_file.json --mode full
```

指定某个数据集目录：

```bash
python main.py --data data/raw/1-middle_school_student --mode full
```

也可以直接传 `data/raw/` 下的数据集子目录名：

```bash
python main.py --data 1-middle_school_student --mode build
```

### 6.3 检索模式示例

使用纯结构化检索：

```bash
python main.py --mode predict --retrieval-mode symbolic
```

使用 embedding 检索：

```bash
python main.py --mode predict --retrieval-mode embedding
```

使用 hybrid 检索：

```bash
python main.py --mode eval --retrieval-mode hybrid --history-window 3
```

说明：

- 当 `retrieval-mode` 为 `embedding` 或 `hybrid` 时，如果当前 API 不支持 embedding 或未配置有效密钥，检索器会自动回退到 `symbolic`。

## 7. 命令行参数说明

`main.py` 提供以下 CLI 参数：

| 参数 | 类型 | 默认值 | 说明 |
|---|---|---:|---|
| `--data` | `str` | `data/raw/2-housewife` | 输入数据文件路径，或 `data/raw/` 下的数据集目录 |
| `--mode` | `str` | `full` | 运行模式：`full / build / predict / eval` |
| `--idx` | `int` | `10` | 预测起点，表示“在第几个活动之后开始预测” |
| `--steps` | `int` | `3` | 预测未来活动步数 |
| `--top-k` | `int` | `3` | 检索返回的历史样例数量 |
| `--retrieval-mode` | `str` | `hybrid` | 检索模式：`symbolic / embedding / hybrid` |
| `--history-window` | `int` | `3` | 检索索引中使用的历史窗口长度 |
| `--force-profile` | `flag` | `False` | 是否强制重新生成习惯画像 |
| `--eval-samples` | `int` | `10` | 评估时最多采样多少个预测点 |
| `--eval-min-history` | `int` | `3` | 评估时每个预测点至少要求多少历史活动 |
| `--eval-delay` | `float` | `1.0` | 评估时两次 LLM 调用之间的间隔秒数 |

### 7.1 `--mode` 语义

- `full`: 执行 `build + predict`
- `build`: 只生成模式报告和习惯画像
- `predict`: 使用已有习惯画像做一次预测
- `eval`: 使用已有习惯画像做批量评估

注意：

- `predict` 和 `eval` 模式要求 `data/processed/habit_profile.json` 已存在。
- 如果不存在，需要先运行 `python main.py --mode build`。

## 8. 配置项说明

`config.py` 中包含以下关键配置。

### 8.1 LLM 配置

- `LLM_API_BASE`: API 基础地址
- `LLM_API_KEY`: API 密钥
- `LLM_MODEL`: 聊天模型名

### 8.2 路径配置

- `DATA_DIR`: 原始数据目录
- `PROCESSED_DIR`: 处理后输出目录
- `HABIT_PROFILE_PATH`: 习惯画像缓存路径
- `EVAL_REPORT_PATH`: 评估报告路径

### 8.3 检索配置

- `TOP_K_SIMILAR`: few-shot 检索个数
- `CONTEXT_WINDOW`: predictor 中保留多少条最近历史用于摘要
- `RETRIEVAL_MODE`: 默认检索模式
- `RETRIEVAL_HISTORY_WINDOW`: 检索编码时使用多少条历史活动
- `RETRIEVAL_EMBEDDING_MODEL`: embedding 模型名
- `RETRIEVAL_SYMBOLIC_WEIGHT`: hybrid 中 symbolic 权重
- `RETRIEVAL_EMBEDDING_WEIGHT`: hybrid 中 embedding 权重

### 8.4 时间段配置

`TIME_SLOT_BOUNDS` 默认把一天映射为：

- `morning`: 5-11
- `noon`: 11-14
- `afternoon`: 14-18
- `evening`: 18-22
- `night`: 22-次日5点

### 8.5 评估配置

- `PREDICT_N_STEPS`: 默认预测步数
- `EVAL_MAX_SAMPLES`: 单次评估最多采样数
- `EVAL_MIN_HISTORY`: 最小历史长度
- `EVAL_INTER_CALL_DELAY`: 评估调用间隔

## 9. 各阶段实现原理

### 9.1 Phase 0: 数据解析 `pipeline/data_loader.py`

作用：

- 读取原始 JSON
- 解析时间字符串
- 将轨迹、动作步、事件、活动连接为层级对象
- 构建扁平索引和排序后的活动序列

实现要点：

- `trajectories` 先按 `action_step_id` 建索引
- `action_steps` 再链接到 `events`
- `events` 再链接到 `activities`
- 最终生成 `SimulationData`

这是全项目唯一的原始数据入口层，后续模块都基于 `SimulationData` 工作。

### 9.2 Phase 1: 统计模式挖掘 `pipeline/pattern_miner.py`

作用：把长序列历史压缩成统计摘要，作为后续 LLM 总结的输入。

当前产出的核心内容包括：

- `timeline`: 人可读的活动时间线
- `activity_sequence`: 机器可读的完整活动序列
- `transition_matrix`: 相邻活动转移计数
- `time_slot_patterns`: 不同时段的活动分布、房间分布、活动名称分布
- `common_bigrams` / `common_trigrams`: 常见序列模式
- `room_usage`: 房间使用时长和访问次数统计
- `avg_duration_by_type`: 各活动类型平均时长

这个阶段对应“先做符号 / 统计压缩，再做 LLM 语义总结”的设计思路，可以显著降低把原始长轨迹直接喂给 LLM 的上下文成本。

### 9.3 Phase 2: 习惯画像生成 `pipeline/habit_summarizer.py`

作用：让 LLM 根据统计模式报告生成结构化、自然语言化的习惯画像。

输出 schema 包括：

- `overall_description`
- `morning_habits`
- `noon_habits`
- `afternoon_habits`
- `evening_habits`
- `night_habits`
- `common_sequences`
- `room_preferences`
- `activity_type_summary`

实现特点：

- 会优先读取已有缓存 `habit_profile.json`
- 只有不存在缓存或传入 `--force-profile` 时，才重新调用 LLM
- 生成结果既可机器读取，也可以在预测时转为 prompt 文本注入

### 9.4 Phase 3a: 轨迹检索 `pipeline/retriever.py`

这是当前项目里最关键的增强模块之一。

#### 当前检索索引包含什么

对于每个历史活动，索引项会包含：

- 当前活动摘要：名称、类型、房间、时间段、开始时间、时长
- `history_window`: 当前活动之前的若干条历史活动
- 事件摘要：事件名、事件类型、房间、时长
- `trajectory_summary`: 从 action step / trajectories 压缩出的轨迹特征
- `following_seq`: 当前活动之后最多 3 个后续活动，用作 few-shot 样例内容
- `context_text`: 用于 embedding 的序列化文本

#### 当前支持的检索模式

1. `symbolic`

   完全基于结构化特征打分。

   当前 symbolic 分数由五部分组成：

   - 当前活动相似度
   - 历史窗口相似度
   - 事件相似度
   - 转移相似度
   - 轨迹摘要相似度

2. `embedding`

   将上下文序列化文本送入 embedding 模型，使用向量余弦相似度检索。

3. `hybrid`

   将 symbolic 分数与 embedding 分数按权重融合：

   $$
   s = \frac{w_s \cdot s_{symbolic} + w_e \cdot s_{embedding}}{w_s + w_e}
   $$

   默认权重由 `config.py` 控制。

#### 轨迹摘要怎么做

当前不会直接拿全量坐标点做检索，而是提取了较紧凑的摘要特征，例如：

- `step_count`
- `movement_steps`
- `stationary_steps`
- `absent_steps`
- `movement_ratio`
- `total_distance`
- `rooms_touched`
- `dominant_action_type`

这有两个好处：

- 保留轨迹级运动信息
- 避免把大段点云噪声直接送进 LLM 或 embedding

#### 为什么还保留当前 query 的最近历史

检索出来的样例历史，描述的是“其他相似历史时刻”的上下文；而 predictor 中当前 query 的最近历史，描述的是“这一次预测点之前真实发生了什么”。两者语义不同，因此不应简单删除。当前实现已经把 predictor 里的 `recent_history` 压缩成摘要，减少 prompt 冗余。

### 9.5 Phase 3b: 未来轨迹预测 `pipeline/predictor.py`

作用：把以下三类信息拼接为 prompt 并调用 LLM：

1. 当前查询状态 + 当前查询当天最近历史摘要
2. 用户习惯画像
3. 历史相似轨迹样例（few-shot）

返回 JSON schema：

- `prediction_summary`
- `predicted_activities`
  - `activity_name`
  - `activity_type`
  - `room`
  - `estimated_start_time`
  - `estimated_duration_minutes`
  - `confidence`
  - `reasoning`
  - `sub_events`

项目默认预测未来 `n_steps` 个活动。

### 9.6 Evaluation: 批量评估 `pipeline/evaluator.py`

评估流程采用滑动窗口采样：

- 取一个历史活动位置 `i` 作为当前查询点
- 用 `activities[i]` 作为当前活动
- 只在同一天内部截取后续 `n_steps` 个活动作为真实未来
- 调用完整的 Phase 3 流程得到预测结果
- 将预测与真实结果逐步对比

为避免日边界处出现“历史或未来被截短”的样本，评估采样还会额外要求：

- 查询点之前至少有 `min_history` 个同一天历史活动
- 查询点之后至少有 `n_steps` 个同一天真实未来活动

当前评估指标包括：

- `activity_name_exact_acc`: 活动名称精确匹配准确率
- `activity_name_fuzzy_acc`: 模糊匹配准确率
- `activity_type_acc`: 活动类型准确率
- `room_acc`: 房间匹配准确率
- `time_mae_min`: 预测时间与真实时间的平均绝对误差
- `sequence_ned`: 序列标准化编辑距离
- `sequence_exact_match_rate`: 全序列完全匹配率

评估结果既会打印在终端，也会保存为 JSON。

### 9.7 时间工具 `pipeline/time_utils.py`

提供统一的时间段映射函数 `get_time_slot()`，所有阶段都用同一套时间段边界，避免检索、总结、评估在时段划分上不一致。

### 9.8 可选图模块 `pipeline/graph_builder.py`

这个模块当前不参与 `main.py` 的默认主链路，但保留用于研究扩展：

- 活动级 / 事件级图构建
- NetworkX 查询
- 对应 Cypher 查询示例

适合后续做：

- Neo4j 持久化
- 基于图的子路径匹配
- 图结构 RAG
- Graph-of-Thought / 图推理实验

## 10. 输出文件说明

运行过程中会在 `data/processed/<数据集名>/` 下生成下列文件。例如当输入为 `data/raw/1-middle_school_student` 时，输出目录会是 `data/processed/1-middle_school_student/`。

| 文件 | 生成时机 | 说明 |
|---|---|---|
| `pattern_report.json` | `build` / `full` | Phase 1 统计模式报告 |
| `habit_profile.json` | `build` / `full` | Phase 2 习惯画像缓存 |
| `prediction_idx*.json` | `predict` / `full` | 某个查询点的预测结果 |
| `eval_report.json` | `eval` | 批量评估报告 |

## 11. 推荐实验流程

### 11.1 第一次跑通项目

```bash
pip install -r requirements.txt
copy .env.example .env
python main.py --mode build
python main.py --mode predict --idx 8 --steps 3
```

### 11.2 做检索消融实验

```bash
python main.py --mode eval --retrieval-mode symbolic --history-window 3
python main.py --mode eval --retrieval-mode hybrid --history-window 3
python main.py --mode eval --retrieval-mode embedding --history-window 3
```

对比以下维度：

- `activity_name_exact_acc`
- `activity_type_acc`
- `room_acc`
- `sequence_ned`
- `sequence_exact_match_rate`

### 11.3 调整历史窗口长度

```bash
python main.py --mode eval --retrieval-mode hybrid --history-window 2
python main.py --mode eval --retrieval-mode hybrid --history-window 3
python main.py --mode eval --retrieval-mode hybrid --history-window 5
```

这可以帮助你分析：最近历史窗口长度对检索和预测效果的影响。

## 12. 常见问题

### 12.1 `predict` 或 `eval` 时提示 habit profile 不存在

先运行：

```bash
python main.py --mode build
```

### 12.2 使用 `embedding` 或 `hybrid` 时自动回退到 `symbolic`

常见原因：

- `LLM_API_KEY` 未配置
- `LLM_API_BASE` 对应的服务不支持 embedding
- `RETRIEVAL_EMBEDDING_MODEL` 不可用

### 12.3 为什么不直接把所有坐标点输入 LLM

原因通常有三点：

- token 成本太高
- 原始轨迹点云噪声大
- 长时序上下文会稀释真正有用的模式信息

因此当前实现选择：

- 用 `pattern_miner.py` 先做统计压缩
- 用 `retriever.py` 对轨迹做摘要特征提取
- 再将压缩后的关键信息注入 LLM

### 12.4 `graph_builder.py` 还要不要保留

如果你当前目标是尽快验证“LLM + RAG 轨迹预测”，它不是必需环节。

如果你后续计划做以下方向，建议保留：

- 图数据库存储与 Cypher 查询
- 子图匹配式检索
- 基于图结构的规则约束或推理

## 13. 后续可扩展方向

当前仓库已经具备一个比较完整的研究型 Demo 骨架，后续可以继续扩展：

1. 引入多天、多用户数据集，验证检索和习惯画像的泛化能力。
2. 将 `graph_builder.py` 接入 Neo4j，实现 Cypher 检索和图结构 RAG。
3. 将评估流程扩展为多模式自动对比，输出消融实验表格。
4. 将坐标轨迹做更强的压缩表示，例如停留点、房间切换图、路径聚类等。
5. 增加异常检测任务，例如预测轨迹与历史习惯偏离度检测。

## 14. 代码结构速查

如果你是第一次看这个项目，建议按以下顺序阅读代码：

1. `main.py`: 先理解整个流程如何串起来。
2. `pipeline/data_loader.py`: 再看原始 JSON 如何被解析。
3. `pipeline/pattern_miner.py`: 看统计模式如何生成。
4. `pipeline/habit_summarizer.py`: 看习惯画像如何由 LLM 生成。
5. `pipeline/retriever.py`: 看检索索引和打分逻辑。
6. `pipeline/predictor.py`: 看最终 prompt 如何组装。
7. `pipeline/evaluator.py`: 看实验结果如何批量评估。

## 15. 一句话总结

这是一个围绕“家居行为轨迹预测”搭建的研究原型：用统计方法压缩历史轨迹，用 LLM 总结习惯，用检索增强当前预测，再用批量评估验证预测效果。