# RHEA_Agent

LLM-Agent 驱动的难熔高熵合金（RHEA, Hf-Nb-Ta-Ti-Zr 体系）多模态数据处理项目。
在 `RHEA_Kimi` 确定性流水线（NanoInd / EDS / EBSD → DuckDB → 描述符）的基础上，
引入基于 LangGraph / LangChain 的 Agent 层，将原有脚本封装为可调用的确定性工具（`rhea_agent/tools/`），
由 LLM 工作流编排执行。

## 目录结构

```
RHEA_Agent/
├── codes_for_rhea/      # 从 RHEA_Kimi 原样迁移的确定性流水线脚本（含 analysis/、gui/ 子包）
├── configs/             # config.json（active_sample、各样品 EDS/NanoInd/EBSD 参数）、elements.json
├── rhea_agent/          # Agent 层
│   ├── tools/           # 确定性工具的受控封装（Pydantic 入参 + ToolResult + CLI：python -m rhea_agent.tools.<name> --help）
│   │                    # 已含 indent_processing / nanoind_eds_merge / data_preprocessing / calc_descriptors /
│   │                    # ebsd_import / ebsd_alignment / ebsd_features /
│   │                    # db_inspect（只读）/ schema_check（只读）/ qc.py（确定性 QC 规则）
│   ├── runtime/         # 运行时基础设施：audit.py（runs/<run_id>/tool_calls.jsonl 审计）、
│   │                    # guards.py（路径作用域+工具白名单+人工确认门）、result.py（ToolResult 模型）、
│   │                    # runner.py（子进程+超时）、runroot.py（tmp/ 影子运行根，junction 挂载只读数据）
│   ├── llm/             # LLM 客户端（client.py：DeepSeek，langchain-openai ChatOpenAI，密钥仅读 .env/环境变量）
│   ├── workflow/        # LangGraph 显式工作流（state/nodes/graph/run.py，已实现）
│   └── sandbox/         # 探索性代码隔离区（预留，阶段1–3未向 LLM 开放）
├── tests/
├── data/                # UFH1 只读数据资产（见下）
├── output/  tmp/  runs/  sandbox/  docs/
├── pyproject.toml
└── .env.example         # DEEPSEEK_API_KEY 模板（.env 不入库）
```

## 环境搭建

需要 Anaconda Python（uv 以模块形式安装在该 Python 中）：

```bash
python -m pip install uv          # 一次性安装 uv
cd RHEA_Agent
python -m uv venv                 # 创建 .venv
python -m uv pip install -e .     # 安装全部依赖（含 duckdb/exspy/langgraph 等）
```

验证：

```bash
.venv/Scripts/python codes_for_rhea/ebsd_orientation_encoding.py   # 自检脚本，无副作用
.venv/Scripts/python -c "import duckdb; print(duckdb.connect('data/database/ufh1.db', read_only=True).execute('show tables').fetchall())"
```

## UFH1 数据现状（只读资产，不得修改）

- `data/NanoInd/UFH1/`（原始 .txt 压痕曲线）、`UFH1_axis/`（AxisX/AxisY）、`UFH1_mech/`（NanoMech.csv 等）
- `data/EDS/UFH1/`（各元素 CSV，非基线回退路径）、`UFH1_raw/`（.spd 原始谱图，生产路径 source="spd" + unmix_zaf）、`UFH1_rel/`
- `data/EBSD/UFH1.ang`（原始）、`UFH1.h5`（MTEX gridify 后产物）
- `data/database/ufh1.db`（DuckDB，含 merged_data / Features / PhysicalDescriptors / ebsd_* / EBSDFeatures 等表）
- 基线 parquet/csv：`UFH1_features.parquet`、`UFH1_descriptors.parquet`、`UFH1_processed.csv`、`ufh1_ebsd_features.parquet`

流水线脚本语义、数据流顺序与工程约束详见原项目 `RHEA_Kimi/AGENTS.md`（迁移的脚本与其完全一致，算法零改动）。

## 与原项目的关系

- `codes_for_rhea/` 与 `configs/` 复制自 `D:/project/KimiCode/RHEA_Kimi/`（只读源，禁止修改原项目）。
- 脚本内部使用 `../data/...` 相对路径，目录结构与原项目一致，因此从 `RHEA_Agent/` 根目录以 `python codes_for_rhea/xxx.py` 方式运行时路径约定不变。
- LLM 配置通过 `.env`（参考 `.env.example`）注入，绝不提交真实密钥。

## 最小 Agent 闭环（阶段 2）

```bash
# LLM 任务 → 白名单工具 → 本地执行 → 结构化结果回传 → 继续/结束
python -m rhea_agent.agent_loop --task "检查 UFH1 数据库有哪些表，schema 是否一致" --max-steps 5
```

- 工具适配：`rhea_agent/tools/adapter.py` 把 9 个受控工具暴露为 LangChain StructuredTool
  （入参 JSON Schema 来自 Pydantic，extra=forbid；run_id/mode/allow_production/timeout_s 为控制层保留字段；
  核心工艺参数（contact_depth_*、load_drop_threshold、cell_size_multiplier）亦不暴露给 LLM）。
- 每次运行记录：`runs/<run_id>/llm_messages.jsonl`（LLM 请求/响应摘要）、
  `tool_calls.jsonl`（工具审计）、`loop_summary.json`（结束原因、非法参数次数、步数、耗时）。

## 显式状态化工作流（阶段 3）

```bash
# 完整建库主链（默认 shadow 影子模式，不写正式数据）
python -m rhea_agent.workflow.run --sample UFH1
# 可选支线：--branches ebsd
# 中断恢复：thread_id = run_id，检查点 runs/<run_id>/checkpoints.db
python -m rhea_agent.workflow.run --resume <run_id> --resume-value true
```

- 图结构：`input_check → indent_processing → nanoind_eds_merge → data_preprocessing →
  calc_descriptors → [ebsd_import → ebsd_alignment → ebsd_features] → schema_check → report`；
  每个工具节点后接确定性 QC 质量门
  （Fail → 按注册表 max_retries 受限重试 → 仍 Fail 则安全终止），LLM 不参与质量裁决。
- production 模式的高风险节点经 LangGraph `interrupt` 人工确认；shadow 为默认。
- 状态（`workflow/state.py`）记录每步 ToolResult、尝试次数与决策溯源
  （decided_by ∈ rule/tool/human/llm）；报告输出 `runs/<run_id>/workflow_report.md`。

## 文档

- [docs/test_manual.md](docs/test_manual.md)：面向用户的测试手册（IDE 配置、三层功能调用与审查、安全边界速查）
- [docs/adaptation_plan.md](docs/adaptation_plan.md)：项目适配方案（§10 六点）
- [AGENTS.md](AGENTS.md)：面向 AI agent 的项目指南

## 测试

```bash
.venv/Scripts/python -m pytest tests/ -q   # 32 个用例：工具级/工作流级/Agent 级（mock LLM，不耗 API 额度）
```

## 三层调用方式速查

```bash
# 1) 工具层（脱离 LLM 独立调用）
python -m rhea_agent.tools.db_inspect                       # 只读检查正式库
python -m rhea_agent.tools.data_preprocessing --run-id t01  # 影子模式重跑 Step 5

# 2) 最小 Agent 闭环（DeepSeek）
python -m rhea_agent.agent_loop --task "检查 UFH1 数据库 schema 一致性" --max-steps 5

# 3) 显式状态化工作流（LangGraph，QC 质量门 + 检查点恢复）
python -m rhea_agent.workflow.run --sample UFH1
python -m rhea_agent.workflow.run --resume <run_id> --resume-value true
```
