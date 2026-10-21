# AGENTS.md — RHEA_Agent

面向后续 AI agent 的项目指南。RHEA_Agent 是难熔高熵合金（RHEA, Hf-Nb-Ta-Ti-Zr）多模态数据库的 LLM-Agent 系统：把经数值验证的确定性流水线（继承自只读原项目 RHEA_Kimi）封装为受控工具，由 LangGraph 工作流 / 最小 Agent 闭环调度。

## 1. 铁律

- **算法零改动**：`codes_for_rhea/` 内的脚本与 RHEA_Kimi 完全一致，禁止修改其数值逻辑；只允许通过封装层调用。
- **RHEA_Kimi 与 `data/` 原始资产只读**（NanoInd/EDS/EBSD 原始目录、`data/database/ufh1.db` 正式库）。
- **默认 shadow 影子模式**：流水线重跑一律先落在 `tmp/run_<run_id>/root/`（junction 挂载只读数据 + 真实可写目录 + 种子 db 副本）。production 写正式目录必须 `--mode production --allow-production`（人工确认门）。
- **密钥禁令**：真实密钥只存在于 `.env`（已 gitignore）；代码、配置样例、日志、审计中禁止出现密钥。
- **LLM 不裁决质量**：Pass/Warning/Fail 只能由 `tools/qc.py` 的确定性规则产生。

## 2. 结构

```
RHEA_Agent/
├── codes_for_rhea/      # 确定性流水线脚本（只读算法资产，子进程/import 调用）
├── configs/             # config.json（active_sample=UFH1）、elements.json
├── rhea_agent/
│   ├── tools/           # 9 个受控工具 + qc.py + adapter.py（LangChain 适配）
│   ├── runtime/         # result.py(ToolResult) / audit.py(JSONL审计) / guards.py(白名单+路径守卫)
│   │                    # runner.py(子进程+超时) / runroot.py(影子运行根)
│   ├── llm/client.py    # get_chat_model()：DeepSeek(ChatOpenAI)，唯一供应商感知点
│   ├── workflow/        # state.py / nodes.py / graph.py / run.py（LangGraph 显式工作流）
│   └── agent_loop.py    # 最小闭环 CLI
├── tests/               # pytest：工具级 / 工作流级 / Agent 级（mock LLM）
├── data/                # UFH1 只读资产 + data/database/ufh1.db 正式库
├── output/ tmp/ runs/ sandbox/ docs/
└── pyproject.toml       # uv 环境：python -m uv venv && python -m uv pip install -e .
```

## 3. 工具清单（rhea_agent.tools，版本 1.0.0）

| 工具 | 作用 | 类型 | 默认超时s | max_retries |
|---|---|---|---|---|
| indent_processing | NanoInd .txt → NanoMech.csv（Step 1，import 复用） | import | 1800 | 1 |
| nanoind_eds_merge | Steps 2–4 融合，写 merged_data/EDS_original | 子进程 | 7200 | 0 |
| data_preprocessing | Step 5 → Features | 子进程 | 1800 | 1 |
| calc_descriptors | Step 6 → PhysicalDescriptors | 子进程 | 1800 | 1 |
| ebsd_import / ebsd_alignment / ebsd_features | EBSD 链（--db-path 直控目标库） | 子进程 | 3600 | 0/1/1 |
| db_inspect / schema_check | 只读检查（read_only 连接，无副作用） | 原生 | 300 | 1 |

- 每个工具：Pydantic Params + `run(params) -> ToolResult` + `python -m rhea_agent.tools.<name> --help`。
- 子进程工具以 `cwd=<runroot>/codes_for_rhea` 运行，原脚本的 `../data` 相对路径零改动重定向。
- 调用链必经：白名单注册表 → 参数 Schema（adapter 层 extra=forbid）→ 路径守卫 → 超时 → 审计（`runs/<run_id>/tool_calls.jsonl`）。
- 实际超时 = 显式传入 timeout_s 优先，否则取注册表 ToolSpec.timeout_s（上表即注册值，二者一致）；重试上限 = max_retries（工作流节点实施）。
- 路径守卫只覆盖工具参数中的路径；子进程内部写入由 runroot/mode 控制（shadow 落 tmp/ 影子根，production 按注册表 writes 声明写正式目录，如 data_preprocessing 写 data/database/ 与 output/figure/）。
- 核心工艺参数（contact_depth_*、load_drop_threshold、cell_size_multiplier）与 QC 阈值不向 LLM 暴露（§6.4 人工确认事项），由控制层注入原脚本默认值。
- `run_id/mode/allow_production/timeout_s` 是控制层保留字段，**不向 LLM 暴露**。

## 4. 工作流（阶段 3）

图：`input_check → indent_processing → nanoind_eds_merge → data_preprocessing → calc_descriptors → [ebsd_import → ebsd_alignment → ebsd_features] → schema_check → report`，每个工具节点后接条件边：Fail → terminate（安全终止并如实记录）。

- 质量门：ToolResult.status 驱动；Fail 时按注册表 max_retries 重试，超限终止。
- 高风险节点（写正式库，见 nodes.HIGH_RISK_NODES）在 production 模式下 `interrupt` 等待人工确认。
- 检查点：SqliteSaver `runs/<run_id>/checkpoints.db`，thread_id=run_id；`--resume <run_id> --resume-value true` 恢复。
- 状态 `WorkflowState` 记录 results/attempts/decisions（decided_by ∈ rule/tool/human/llm）；报告输出 `runs/<run_id>/workflow_report.md`。

## 5. 常用命令（工作目录 = RHEA_Agent/）

```bash
.venv/Scripts/python -m pytest tests/ -q                     # 测试（32 用例）
.venv/Scripts/python -m rhea_agent.tools.db_inspect          # 只读检查正式库
.venv/Scripts/python -m rhea_agent.workflow.run --sample UFH1   # 影子模式建库主链（约 3 分钟）
.venv/Scripts/python -m rhea_agent.agent_loop --task "..." --max-steps 5  # DeepSeek 闭环
```

## 6. 注意事项

- Windows：影子根依赖 `mklink /J` 目录联接（NTFS）；控制台 GBK 中文乱码仅为显示问题（日志均 UTF-8）。
- DuckDB 连接：`db_inspect`/`schema_check`/`qc` 一律 `read_only=True`；流水线子进程可写（目标由 runroot/守卫控制）。
- 基线库既有状态：`ebsd_pixels`/`ebsd_boundaries` 缺 6 个索引，schema_check 恒 Warning（不视为回归）。
- 数值对照基线：`data/database/UFH1_features.parquet`、`UFH1_descriptors.parquet`；用 `tools.qc.compare_parquet` 验证。
- DeepSeek 测试密钥额度极小：Agent 级测试必须用 mock（见 tests/test_agent_loop.py）。
- 修改工具行为时同步更新：注册表（timeout/max_retries）、tests、本文件。
