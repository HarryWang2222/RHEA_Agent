# RHEA_Agent 项目适配方案（依据 AgentInstruction.md §10）

版本：阶段 1–3 完成后的回顾性适配说明。所有论断均可在仓库中找到实际证据。

## 1. 已识别的现有流程与科学边界

原项目 `RHEA_Kimi`（只读）是 Hf-Nb-Ta-Ti-Zr 难熔高熵合金多模态流水线（证据：`RHEA_Kimi/AGENTS.md` §4–§5）：

- **Step 1** `IndentData_processing.py`：NanoInd 原始 `.txt` → `NanoMech.csv`（X/Y/H/M/L）；
- **Steps 2–4** `NanoInd_EDS_merge.py`（模块级脚本，无 `__main__` 隔离）：相对坐标系 + EDS 读取（UFH1 为 `source="spd"` + `spd_extraction_method="unmix_zaf"`，逐像素物理 at.%）+ KNN(k=5) 融合 → DuckDB `merged_data`(9000 行) 与 `EDS_original`(819057 行)；
- **Step 5** `Data_preprocessing.py` → `Features`（at.%/wt.%/H/M）；**Step 6** `calc_db_descriptors.py` → `PhysicalDescriptors`（20 个描述符）；**Step 7** `Feature_Engineering.py` → `selected_features.json`；**Step 8** `Prediction.py`（网格搜索训练）（注：Step 7/8 仅存在于原项目，本项目迁移后已按 owner 决策剥离，未保留）；
- **EBSD 链** `batchProcessEBSD.m`(MATLAB) → `ebsd_importer.py`（ebsd_pixels 844884 行等 4 表）→ `ebsd_alignment.py`（rel_x/rel_y）→ `calc_ebsd_features.py`（`EBSDFeatures`，ori_q0..q3、match_distance_um）。

科学边界：表间 join 仅允许显式 `sample_id`（0 基）；禁用 `conn.register()` 建表（parquet 中转模式）；`spd_zaf` 标定绑定 UFH1 Area 1 @20kV 本仪器，不可跨样品复用；PCA 不标准化。

## 2. 暴露为工具的能力清单及理由

9 个工具（`rhea_agent/tools/`，均为 1.0.0）：主链 4 个（indent_processing、nanoind_eds_merge、data_preprocessing、calc_descriptors）+ EBSD 3 个 + 只读 2 个（db_inspect、schema_check）。理由：覆盖 §1 全部确定性流程节点（Step 7/8 的 feature_engineering、prediction 后经 owner 决策剥离）；只读工具供 LLM/工作流做前置状态检查。模块级脚本以子进程运行（cwd 重定向 `../data`），函数库（`extract_mechanical_properties`、`check_consistency`）直接 import 复用——算法零改动。

## 3. 确定性 / LLM 分工

- 确定性：全部数值计算、QC 判定（`tools/qc.py`：行数、NaN 比例阈值 0.1%/5%、`sample_id` 跨表一致性、match_distance 中位阈值 2/10 µm、parquet 数值对照 rtol=1e-6）、质量门路由（LangGraph 条件边）、审计。
- LLM（DeepSeek，唯一接入点 `llm/client.py`）：任务理解、工具选择、参数生成（受 extra=forbid Schema 约束）、失败诊断与报告草稿；**不接触原始数据**（仅回传 ≤6000 字符 qc_metrics 摘要），**不裁决质量**。

## 4. 状态、质量门与人工审核点

- 状态：`workflow/state.py` WorkflowState（results/attempts/decisions/decided_by∈rule/tool/human/llm），sqlite 检查点 `runs/<run_id>/checkpoints.db`，不依赖对话历史。
- 质量门：每工具节点后确定性路由——Fail → 按注册表 max_retries 重试 → 超限 terminate；Pass/Warning 继续。
- 人工审核点：production 模式写正式库的 8 个节点（`nodes.HIGH_RISK_NODES`）经 `interrupt` 确认；默认 shadow 模式不需要。中断恢复已验证（`--pause-before calc_descriptors` + `--resume`）。

## 5. 最小闭环范围与验证、回退策略

范围：工具层独立 CLI → `agent_loop`（max_steps=10、总超时 1800s、每工具失败上限）→ LangGraph 主链工作流。验证证据：

- 数值对照（runs/wf_main01）：影子重跑 merge(126s)→preprocessing→descriptors，与基线 `UFH1_features.parquet`/`UFH1_descriptors.parquet` 逐列 allclose，9000 行一致；
- 真实 DeepSeek 闭环（runs/smoke_llm01/02）：多步调用完成、守卫拒绝如实回传不虚构（共 4 次 LLM 请求）；
- pytest 29 用例全绿（工具级/工作流级/Agent 级 mock）。
- 回退：shadow 为默认，任何失败不触碰正式资产；`codes_for_rhea/` 与原项目一致，可随时回退到原 CLI 手动流程对照。

## 6. 数据、权限与文件写入边界

- 只读：`RHEA_Kimi/`、`data/NanoInd|EDS|EBSD` 原始目录；正式库 `data/database/ufh1.db` 仅 `read_only` 连接访问。
- 可写（`runtime/guards.py` 强制）：`output/ tmp/ runs/ sandbox/ cache/`、`data/database/`（且经 `_ebsd_common.check_target_db` 要求 tmp 副本或人工确认）。
- 审计：`runs/<run_id>/tool_calls.jsonl`（工具）+ `llm_messages.jsonl`（LLM 摘要）+ `loop_summary.json`/`workflow_report.md`；密钥与项目外路径一律脱敏。
- 探索性代码仅限 `sandbox/`（预留，阶段 1–3 未开放给 LLM）。
