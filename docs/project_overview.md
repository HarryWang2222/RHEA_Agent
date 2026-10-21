# RHEA_Agent 项目全貌说明书

> 读者：项目 owner。本文档假设你有材料学背景、了解项目目标，但不必熟悉软件开发细节。
> 遇到框架名词时，文中会用一两句大白话解释。
> 相关文档：[docs/test_manual.md](test_manual.md)（IDE 操作手册）、
> [docs/adaptation_plan.md](adaptation_plan.md)（迁移适配方案）、
> [AGENTS.md](../AGENTS.md)（面向 AI 助手的工程指南）。

---

## 1. 项目背景与目标

### 1.1 RHEA_Kimi 是什么

`D:\project\KimiCode\RHEA_Kimi\` 是一套已经过验证的难熔高熵合金
（RHEA，Hf-Nb-Ta-Ti-Zr 体系）多模态数据处理流水线，处理 UFH1 样品的三大类实验数据：

- **纳米压痕（NanoInd）**：9000 个压痕点的硬度 H、模量 M、载荷跌落硬度 L；
- **能谱（EDS）**：3GB 的 EDAX 原始谱图（.spd），经 NNLS 解混 + eZAF 定量得到逐像素原子百分比；
- **背散射电子衍射（EBSD）**：晶体取向数据，经 MATLAB/MTEX 预处理后入库。

流水线的终点是一个 DuckDB 分析型数据库（`data/database/ufh1.db`，9 张表、
约 170 万行），并在此之上做物性描述符计算（20 个）、特征筛选和机器学习性能预测。

### 1.2 为什么要 Agent 化

原流水线是一批需要人工按固定顺序手动执行的脚本。Agent 化的目标是建立一个
**可控的执行闭环**：用户用自然语言下达科研任务（如"检查数据库一致性"），
由大语言模型（LLM）理解任务、选择合适的工具、生成合法参数，由本地确定性程序
真正执行计算，再把结构化结果与质量检查（QC）结论反馈回来决定下一步。

关键原则（来自 `D:\project\KimiCode\AgentInstruction.md`）：
**LLM 只做决策和表达，绝不碰数值计算**。所有科学数字都由原流水线代码产生，
质量是否合格由确定性规则判定，不接受 LLM 的"觉得没问题"。

### 1.3 锁定的技术路线

AgentInstruction.md §4 锁定的初版技术组合：

| 组件 | 角色 | 大白话解释 |
|---|---|---|
| **LangGraph** | 工作流引擎 | 把流水线画成一张"流程图"，每个节点完成后存检查点，中断可恢复 |
| **LangChain** | 模型接入与工具包装 | 统一的大模型调用接口，换供应商不用改业务代码 |
| **Pydantic** | 参数/结果校验 | 工具的输入输出都有"标准表格"，填错格式当场拒收 |
| **DeepSeek API** | 初版唯一 LLM | OpenAI 兼容接口，支持工具调用（tool calling） |

### 1.4 初版范围（阶段 1–3，已全部完成）

- **阶段 1 工具标准化**：把原有脚本封装为受控工具（统一入参校验、
  统一结果格式、统一审计；初版 11 个，feature_engineering / prediction
  后经 owner 决策剥离，现为 9 个），并完成与原流程的数值一致性对照；
- **阶段 2 最小 Agent 闭环**：`agent_loop.py`——LLM 选工具 → 参数校验 →
  本地执行 → 结果回传 → 继续或结束，带步数/重试/超时上限；
- **阶段 3 显式状态化工作流**：`workflow/`——建库全流程迁移为 LangGraph
  显式工作流，带质量门、人工确认点、断点恢复。

未做（指导文件明确不在初版范围）：对话/网页界面、批处理入口、Skill/SOP 整理、
MCP 兼容层、多模型对比。

---

## 2. 项目迁移的实现方式

### 2.1 迁移原则

1. **原项目零改动**：`RHEA_Kimi/` 全程只读，所有迁移都是"复制"而非"移动"；
2. **算法零改动**：`codes_for_rhea/` 下 19 个 .py 文件（含包标记 `__init__.py`）和 `batchProcessEBSD.m`
   原样复制（跳过 `__pycache__`、日志和 `.bak` 文件），一个字符的算法都没改
   （注：其中 Feature_Engineering.py / Prediction.py 后经 owner 决策剥离，现为 17 个）；
3. **configs 原样复制**：`configs/config.json`（含 `active_sample=UFH1` 和全部
   工艺参数）与 `configs/elements.json`（元素物性数据）逐字节复制。
   已确认其中没有任何指向 E:\ 或 D:\ 的绝对路径，无需改写。

### 2.2 关键技巧：影子运行根（shadow runroot）

原脚本内部大量使用 `../data/...` 相对路径。为了不修改脚本又能让重跑
不污染正式数据，采用了**影子运行根**机制（`rhea_agent/runtime/runroot.py`）：

```
tmp/run_<run_id>/root/
├── codes_for_rhea/    # 脚本副本
├── configs/           # 配置副本
├── data/
│   ├── NanoInd/UFH1       ──► 目录联接（junction）到真实只读原始数据
│   ├── EDS/UFH1_raw       ──► 同上（3GB 谱图不需复制，junction 是零成本快捷方式）
│   ├── NanoInd/UFH1_mech/    # 真实目录（可写，种子复制 NanoMech.csv）
│   ├── EDS/UFH1_rel/         # 真实目录（可写）
│   └── database/             # 真实目录（可写，种子复制 ufh1.db）
└── output/  cache/
```

（示意图从略：实际还有三处只读挂载——`NanoInd/UFH1_axis`、`EDS/UFH1`、`EBSD`，
与 `rhea_agent/runtime/runroot.py` 中的 `READONLY_JUNCTIONS` 清单一一对应。）

原理：脚本以 `cwd=<影子根>/codes_for_rhea` 运行时，`../data` 自然解析到影子根的
data——只读目录通过 Windows 目录联接（`mklink /J`，无需管理员权限）挂进来，
可写产出落在副本里。**正式数据物理上不可能被碰到**。

### 2.3 环境构建（如实记录）

- Python 3.12.4，依赖由 uv 管理：`python -m uv venv` 创建 `.venv`，
  `python -m uv pip install -e .` 安装（依赖清单见 `pyproject.toml`）。
- **已知的意外**（如实汇报）：首次安装时因未激活 venv，uv 把依赖装进了
  Anaconda base 环境（`E:\anaconda3`），其中 `zstandard` 从 0.22.0 被升到 0.25.0。
  发现后立即改用 `--python .venv/Scripts/python.exe` 显式装入项目 venv 并验证通过。
  base 环境的污染**未回滚**（卸载有连锁风险），如介意可日后手动处理；
  项目本身完全运行在独立 `.venv` 中，不受影响。
- 后续为 LangGraph 检查点功能补装了 `langgraph-checkpoint-sqlite`
  （已写入 `pyproject.toml` 依赖清单）。

---

## 3. 当前项目结构

```
RHEA_Agent/
├── codes_for_rhea/          # 确定性流水线脚本（从 RHEA_Kimi 原样复制，只读算法资产）
│   ├── *.py                 #   17 个 .py 文件（含包标记 __init__.py）：IndentData_processing / NanoInd_EDS_merge /
│   │                        #   Data_preprocessing / calc_db_descriptors / ebsd_* / init_schema / db_inspector / ...
│   │                        #   （Feature_Engineering.py / Prediction.py 已按 owner 决策剥离）
│   ├── batchProcessEBSD.m   #   MATLAB/MTEX 脚本（.ang → .h5）
│   ├── analysis/  gui/      #   原项目的分析子包与 GUI（一并迁移，未接入工具层）
├── configs/
│   ├── config.json          #   主配置：active_sample=UFH1、各样品对齐参数、spd_zaf 标定、流水线超参
│   └── elements.json        #   元素物性、混合焓、原子量
├── rhea_agent/              # ★ 本项目新建的 Agent 层
│   ├── tools/               #   9 个受控工具 + base.py（公共基座）+ qc.py（确定性 QC 规则）
│   │                        #   + adapter.py（LangChain 适配）+ _pipeline.py / _ebsd_common.py
│   ├── runtime/             #   运行时基础设施：result.py（ToolResult 契约）/ audit.py（审计+脱敏）/
│   │                        #   guards.py（白名单+路径守卫）/ runner.py（子进程+超时）/
│   │                        #   runroot.py（影子运行根）
│   ├── llm/client.py        #   LLM 接入工厂 get_chat_model()（DeepSeek，唯一供应商感知点）
│   ├── workflow/            #   LangGraph 显式工作流：state.py / nodes.py / graph.py / run.py
│   ├── sandbox/             #   （包目录预留）
│   └── agent_loop.py        #   阶段 2 最小闭环 CLI 入口
├── tests/                   #   pytest 32 用例（test_tools / test_workflow / test_agent_loop）
├── docs/                    #   本说明书 + test_manual.md（操作手册）+ adaptation_plan.md（适配方案）
├── data/                    #   UFH1 只读资产：NanoInd/ EDS/ EBSD/ database/ufh1.db + 基线 parquet
├── output/                  #   正式输出目录（图、merged parquet 等）
├── tmp/                     #   影子运行根与临时文件（tmp/run_<run_id>/root/）
├── runs/                    #   运行记录：runs/<run_id>/（审计 jsonl、报告、检查点）
├── sandbox/                 #   探索性代码隔离区（预留，未向 LLM 开放）
├── pyproject.toml           #   项目元数据与依赖
├── README.md / AGENTS.md    #   项目自述 / AI 助手指南
├── .env                     #   DeepSeek 密钥（已 gitignore，禁止提交）
└── .env.example             #   密钥模板（不含真实值）
```

---

## 4. Agent 架构

### 4.1 整体分层

```
        用户任务（自然语言 / CLI 命令）
                    │
   ┌────────────────┴────────────────┐
   │  入口层：agent_loop.py           │  阶段 2：LLM 自由选工具（限白名单）
   │         workflow/run.py         │  阶段 3：固定流程图，LLM 不参与质量裁决
   └────────────────┬────────────────┘
                    │
   ┌────────────────┴────────────────┐
   │  工具适配层 tools/adapter.py     │  9 个工具 → LangChain StructuredTool
   │  （参数 Schema 过滤保留字段）     │  入参 = 各工具的 Pydantic 模型
   └────────────────┬────────────────┘
                    │
   ┌────────────────┴────────────────┐
   │  运行时层 runtime/               │  每次调用必经的"安检通道"：
   │  白名单 → 路径守卫 → 超时 → 审计  │  guards.py / runner.py / audit.py
   └────────────────┬────────────────┘
                    │
   ┌────────────────┴────────────────┐
   │  确定性计算 codes_for_rhea/      │  原流水线脚本，算法零改动
   └─────────────────────────────────┘
```

### 4.2 ToolResult 契约

每个工具无论成功与否都返回同一张"标准答卷"（`runtime/result.py`）：

```
ToolResult {
  tool_name, version,          # 工具名与版本标识（可追溯）
  status: Pass/Warning/Fail,   # 三级状态，由确定性 QC 规则判定
  qc_metrics: {...},           # 质量指标（行数、NaN 比例、一致性结论等）
  error: {type, message}|null, # 失败时的结构化错误
  artifacts: [...],            # 产出文件清单
  duration_s                   # 耗时
}
```

**Pass** = 正常；**Warning** = 完成但有告警（如缺索引），流程可继续；
**Fail** = 失败，工作流会重试，超限则安全终止。LLM 无权修改这个判定。

### 4.3 审计与脱敏

每次工具调用都追加一行到 `runs/<run_id>/tool_calls.jsonl`
（时间戳、工具名、参数、状态、耗时、QC 结果、产出）。
脱敏规则：密钥模式（`sk-...`、`api_key` 等）替换为 `***REDACTED***`；
绝对路径转为项目相对路径；项目外路径只记 `<external-path>`。

### 4.4 守卫（guards.py）

- **白名单注册表**：只有注册过的 9 个工具能被调用，每个工具登记了默认超时、
  最大重试次数、声明的写入路径；
- **路径守卫**：工具参数中出现的路径必须落在授权范围——
  可写：`output/ tmp/ runs/ sandbox/ cache/ data/database/`；
  禁写：`data/` 下其余原始数据目录；项目根目录之外一律拒绝。
- **边界说明**：路径守卫管"工具参数里的路径"；子进程脚本内部的写入由
  影子运行根 + shadow/production 模式控制（shadow 全部落在 `tmp/` 副本里）。

### 4.5 adapter 参数过滤

LLM 看到的工具参数比真实参数**少**——以下保留字段被剔除，由控制层注入
（`adapter.py` 的 `_RESERVED`）：

- 执行控制：`run_id`、`mode`、`allow_production`、`timeout_s`
  （LLM 永远无法自己打开 production 写入开关）；
- 核心工艺参数：`contact_depth_min/max`、`load_drop_threshold`、
  `cell_size_multiplier`（按指导文件 §6.4，改这些参数属人工确认事项）；
- QC 阈值：定义在 `qc.py` 模块常量中，本就不在任何入参里。

此外 LLM 参数 Schema 设为 `extra=forbid`——多填一个字段都会被拒收并如实回传纠正。

### 4.6 9 个工具清单

| 工具 | 一句话职责 | 默认超时 | 失败重试 |
|---|---|---|---|
| indent_processing | 压痕原始 txt → NanoMech.csv（9000 点的 H/M/L） | 1800s | 1 |
| nanoind_eds_merge | 压痕+能谱融合（Steps 2–4，含 3GB 谱图解混） | 7200s | 0 |
| data_preprocessing | 成分归一化、H/M 计算 → Features 表 | 1800s | 1 |
| calc_descriptors | 20 个物性描述符 → PhysicalDescriptors 表 | 1800s | 1 |
| ebsd_import | MTEX 的 .h5 → DuckDB 四张 EBSD 表 | 3600s | 0 |
| ebsd_alignment | EBSD 坐标配准 + IPF 校验图 | 3600s | 1 |
| ebsd_features | 逐压痕点取向特征 → EBSDFeatures 表 | 3600s | 1 |
| db_inspect | 只读：表清单、行数、主键 | 300s | 1 |
| schema_check | 只读：跨表 sample_id 一致性体检 | 300s | 1 |

### 4.7 QC 确定性质量门

`tools/qc.py` 的规则全部由程序执行：行数非零、NaN 比例阈值
（>0.1% 告警、>5% 失败）、跨表 sample_id 集合一致性、EBSD 配准距离摘要
（中位 >2µm 告警、>10µm 失败）、影子产出与基线 parquet 的逐列数值对照
（allclose，相对容差 10⁻⁶）。

---

## 5. 当前实现的两个工作入口

### 5.1 agent_loop.py —— 最小 Agent 闭环（阶段 2）

LLM 自由发挥版：给它一个任务，它自己决定调用哪些工具。

```
任务 → LLM 思考 → 选择工具+参数 → Pydantic 校验 ─┐
  ▲                                │（非法参数如实回传纠正）
  │                                ▼
  └── 紧凑结果摘要回传 ←── 本地受控执行（白名单+守卫+审计）
        （只回传 QC 摘要，不回传原始数据）
  LLM 无更多工具调用 → 输出中文结论，结束
```

用法：

```bash
.venv/Scripts/python -m rhea_agent.agent_loop --task "检查 UFH1 数据库有哪些表、各表行数，并检查 schema 一致性，最后用中文简要汇报" --run-id ai01 --max-steps 5
```

参数：`--task` 任务描述；`--run-id` 运行归档名；`--max-steps` 最大思考轮数
（默认 10）；`--total-timeout-s` 总超时（默认 1800 秒）。
运行记录：`runs/<run_id>/llm_messages.jsonl`（LLM 每轮选择了什么）、
`tool_calls.jsonl`（工具执行）、`loop_summary.json`（总结，含非法参数次数）。

### 5.2 workflow/ —— LangGraph 显式工作流（阶段 3）

固定流程版：把建库全流程排成一张图，每步后面跟一道质量关卡。

```
input_check（输入检查）
   │ Fail → terminate（安全终止+简版报告）
   ▼
indent_processing → nanoind_eds_merge → data_preprocessing → calc_descriptors
   （每个节点后：QC Fail → 按注册表重试上限重试 → 仍 Fail → terminate）
   ▼
[ebsd_import → ebsd_alignment → ebsd_features]   （可选支线 --branches ebsd）
   ▼
schema_check（建库验证）→ report（生成 workflow_report.md）
```

大白话解释两个 LangGraph 概念：

- **检查点（checkpoint）**：每完成一个节点就把现场存档到
  `runs/<run_id>/checkpoints.db`（SqliteSaver）。跑到一半中断，
  下次用 `--resume` 从断点继续，不用重头再来。
- **人工中断（interrupt）**：高风险节点（写正式库的 8 个节点）在
  production 模式下会自动暂停，等人批准（`--resume-value true`）才继续。

用法：

```bash
# 影子模式完整跑通（默认，不碰正式数据，约 3–4 分钟）
.venv/Scripts/python -m rhea_agent.workflow.run --sample UFH1 --run-id wf01

# 带 EBSD 支线
.venv/Scripts/python -m rhea_agent.workflow.run --sample UFH1 --run-id wf02 --branches ebsd

# 中断恢复演示：在 calc_descriptors 前暂停，然后恢复
.venv/Scripts/python -m rhea_agent.workflow.run --sample UFH1 --run-id wf03 --pause-before calc_descriptors
.venv/Scripts/python -m rhea_agent.workflow.run --resume wf03 --resume-value true
```

工作流状态里还记录了每步**由谁决定**（规则 rule / 工具 tool / 人工 human / LLM），
全部汇总进 `runs/<run_id>/workflow_report.md`。

---

## 6. 已验证的结果（关键结论）

| 验证项 | 方法 | 结果 |
|---|---|---|
| 数值一致性（核心验收） | 影子副本重跑 merge→preprocessing→descriptors，与基线 parquet 逐列 allclose（容差 10⁻⁶） | **完全一致**：merged_data/Features/PhysicalDescriptors 均 9000 行、0 列偏差；NanoMech.csv 逐字节相等 |
| merge 耗时 | spd+unmix_zaf 全流程（3GB 谱图解混） | 约 **99–126 秒**（不同运行批次的实测区间，远低于预估的 30 分钟上限） |
| 工作流主链 | 影子模式完整跑通 6 节点 + 验证 + 报告 | **约 3 分钟**（实测 183 秒），全部 Pass（schema_check 为已知 Warning） |
| DeepSeek 真实冒烟 | 只读检查任务 + 故意触发守卫拒绝任务 | 多步调用完成；守卫拒绝被**如实**汇报，AI 未虚构成功（全程仅 4 次 API 请求） |
| 失败路由 | 缺失样品 / 注入假 Fail | input_check Fail → 安全终止；重试恰好 max_retries+1 次后终止 |
| 中断恢复 | --pause-before + --resume | 从断点恢复跑完，报告含 human 决策记录，产出与基线一致 |
| 自动化测试 | pytest | **32/32 通过**（约 5 秒，Agent 级全部用假模型，零 API 消耗） |
| 正式数据保护 | 全程检查 | `ufh1.db` 与 `data/` 原始资产零改动 |

---

## 7. 已知限制与注意事项

1. **DeepSeek 密钥配额极少**：`.env` 中的测试密钥 token 有限，agent_loop
   每次消耗 2–5 次请求。日常验证请用测试套件（假模型），真实 LLM 调用要省着用。
2. **schema_check 对正式库恒 Warning**：基线库 `ebsd_pixels`/`ebsd_boundaries`
   缺 6 个查询加速索引（建库时的历史遗留），只影响查询速度、不影响数据正确性。
   关键结论是 `"consistent": true`。如要消除，需对正式库运行 `init_schema.py`
   修复（高影响操作，需人工确认）。
3. **未做全量端到端的部分**：EBSD 支线（import→alignment→features）
   已接入工作流但只做过接口级验证，未全量运行。
4. **密钥管理**：真实密钥只应存在于 `.env`（已在 .gitignore）。
   `.env.example` 只有占位符。审计日志有脱敏，但请勿把 `.env` 发给任何人。
5. **风险提示**：`D:\project\KimiCode\AgentInstruction.md`（项目根部指导文件）
   内含明文 DeepSeek 密钥。该文件是用户提供的原始文件，实现过程中未敢改动；
   若项目目录要共享或提交版本库，**建议先把密钥从该文件中移除并轮换密钥**。
6. **Anaconda base 环境污染**：见 §2.3，zstandard 版本被升级过，未回滚。
7. **Windows 依赖**：影子机制依赖 NTFS 目录联接；终端 GBK 中文乱码仅为显示问题，
   日志文件均为 UTF-8。

---

## 8. 后续路线图

### 8.1 指导文件范围内的延伸（阶段 4 及以后，未排期）

- **完整 EBSD 链路接入工作流主线**：目前 EBSD 支线需手动 `--branches ebsd`，
  且依赖 MATLAB/MTEX 预处理（`batchProcessEBSD.m`）在项目外完成；
- **变更记录**：feature_engineering / prediction 两个工具（含原脚本
  Feature_Engineering.py / Prediction.py、config.json 对应配置组、xgboost 依赖）
  已按 owner 决策整体剥离（两者只读数据库、不写库，剥离不影响既有 db 内容）；
  如需恢复机器学习建模能力，可从只读的 RHEA_Kimi 原项目重新引入；
- **更丰富的 LLM 规划能力**：当前 agent_loop 是单轮 ReAct 式循环，可增强
  任务分解、多步计划、失败诊断建议（LLM 提建议、人来拍板）；
- **Web/GUI 交互界面**：指导文件明确不在初版范围，属于后续可选方向
  （原项目的 `codes_for_rhea/gui/` 已迁移备用）；
- **sandbox/ 探索性代码执行开放**：按 §6.3 设计，允许 LLM 在隔离目录中
  生成并运行探索性代码（目前预留未开放，开放前需补沙箱策略与测试）。

### 8.2 可改进项（工程层面）

- 补充"人工确认后调整核心工艺参数"的控制层通道（当前参数变更需改配置文件）；
- llm_messages.jsonl 增加请求侧摘要（prompt 长度/哈希）增强可追溯性；
- tests 覆盖 EBSD 支线与 production 人工确认门的演练（建议用 test 样品）；
- 基线库 EBSD 索引修复（一次性运维操作，需人工确认窗口）；
- 若更换 LLM 供应商，只需改 `llm/client.py` 一处（架构上已隔离）。

---

## 附：快速验证清单（随时可复核）

```bash
# 1. 环境正常
.venv/Scripts/python -c "import duckdb, langgraph; print('环境 OK')"

# 2. 测试全绿（约 5 秒，不耗 API）
.venv/Scripts/python -m pytest tests/ -q

# 3. 只读检查正式库（完全安全）
.venv/Scripts/python -m rhea_agent.tools.db_inspect

# 4. 工作流影子跑通（约 3-4 分钟，不碰正式数据）
.venv/Scripts/python -m rhea_agent.workflow.run --sample UFH1 --run-id recheck01
```
