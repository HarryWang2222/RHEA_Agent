# RHEA_Agent 测试手册（面向材料学科研用户）

本手册指导你在 PyCharm / VSCode 中调用和审查 RHEA_Agent 的各项功能。
你不需要懂软件开发：所有命令都可以直接复制到 IDE 的内置终端中运行。

**一句话理解这个系统**：它把原来 RHEA_Kimi 里那套处理 UFH1 样品数据的脚本
（纳米压痕、EDS 能谱、EBSD 晶体取向）包装成了三层可调用的功能——
单个工具、AI 助手闭环、自动化流水线。每一层都会留下可查证的运行记录。

---

## 1. IDE 环境配置（首次使用必做）

### 1.1 用 IDE 打开项目根目录

用 IDE 的 "Open Folder / 打开文件夹" 功能打开：

```
D:\project\KimiCode\RHEA_Agent
```

**为什么必须打开这一级目录**：项目里的脚本使用 `../data/...` 这样的相对路径，
只有以 `RHEA_Agent/` 为工作目录（终端里 `cd` 到这一级）运行，路径才能正确解析。
打开其他目录会导致"找不到文件"类错误。

### 1.2 把解释器指向项目的 .venv

项目已经建好独立的 Python 环境：`RHEA_Agent\.venv\Scripts\python.exe`。

**PyCharm**：
1. `File → Settings → Project: RHEA_Agent → Python Interpreter`
2. 点齿轮图标 → `Add...` → `Add Local Interpreter` → 选 `Existing environment`
3. Interpreter 路径填 `D:\project\KimiCode\RHEA_Agent\.venv\Scripts\python.exe`，确认

**VSCode**：
1. 按 `Ctrl+Shift+P` 打开命令面板
2. 输入并选择 `Python: Select Interpreter`
3. 选 `Enter interpreter path`，填 `D:\project\KimiCode\RHEA_Agent\.venv\Scripts\python.exe`

配置完成后，打开 IDE 内置终端（PyCharm 底部 `Terminal`；VSCode `` Ctrl+` ``），运行：

```bash
.venv/Scripts/python -c "import duckdb, langgraph; print('环境 OK')"
```

看到 `环境 OK` 即配置成功。本手册所有命令都以 `.venv/Scripts/python` 开头，
在 IDE 终端里直接复制即可（命令开头的 `./` 或 `.\` 均可）。

---

## 2. 第一层：工具层（脱离 AI 独立使用）

工具层 = 把每一步数据处理做成一个带"标准答案格式"的小程序。
每个工具运行后都会输出一段 JSON 结构化结果，并写入审计日志。

### 2.1 只读检查工具（可安全地对正式数据库运行）

这两个工具**只读不写**，对正式库 `data/database/ufh1.db` 完全安全，可以放心多跑：

```bash
# 查看数据库有哪些表、各表多少行、有没有主键
.venv/Scripts/python -m rhea_agent.tools.db_inspect

# 检查表之间的 sample_id 是否一致（跨表对账）
.venv/Scripts/python -m rhea_agent.tools.schema_check
```

**预期输出**：终端打印一段 JSON，重点看三个字段：

- `"status"`: `Pass`（通过）/ `Warning`（有告警但可继续）/ `Fail`（失败）
- `"qc_metrics"`: 质量检查细节（表清单、行数、一致性结论）
- `"error"`: 失败原因（成功时为 `null`）

> 注意：`schema_check` 对当前 UFH1 正式库**总是返回 Warning**，原因是库里的
> EBSD 两张表缺少 6 个查询加速索引（历史遗留，不影响数据正确性）。
> 看到 Warning 不用紧张，看 `qc_metrics.messages` 里的说明即可。

### 2.2 处理工具（默认在"影子副本"里运行，不碰正式数据）

以 Step 5（成分归一化）为例：

```bash
.venv/Scripts/python -m rhea_agent.tools.data_preprocessing --run-id demo01
```

- `--run-id demo01` 给这次运行起个名字，所有记录都按这个名字归档。
- 默认的 shadow（影子）模式会把正式库复制到 `tmp\run_demo01\root\` 里，
  所有计算和写入都发生在副本上，**正式数据纹丝不动**。

**预期输出**：JSON 中 `"status": "Pass"`，`qc_metrics` 里能看到
Features 表 9000 行、各元素列 NaN 比例为 0 等。

**去哪里审查结果**：

| 位置 | 内容 |
|---|---|
| `runs\demo01\tool_calls.jsonl` | 审计日志：每行一次工具调用（名称、参数、状态、耗时、QC 结果） |
| `tmp\run_demo01\root\data\database\UFH1.db` | 影子数据库副本（重算后的结果在这里） |
| `tmp\run_demo01\root\data\database\UFH1_features.parquet` | 影子产出的 Features 文件 |
| `tmp\run_demo01\root\output\figure\composition_space.png` | PCA 成分空间图 |

每个工具都有帮助页，例如：

```bash
.venv/Scripts/python -m rhea_agent.tools.data_preprocessing --help
```

工具清单：`indent_processing`（压痕提取）、`nanoind_eds_merge`（压痕+能谱融合）、
`data_preprocessing`（归一化）、`calc_descriptors`（物性描述符）、
`ebsd_import` / `ebsd_alignment` / `ebsd_features`（EBSD 三步）、
`db_inspect` / `schema_check`（只读检查）。

### 2.3 IDE 运行配置（可选，方便反复调试）

**PyCharm**：`Run → Edit Configurations → + → Python`：

- 选 `module name` 而不是 script path，填 `rhea_agent.tools.db_inspect`
- Working directory 填 `D:\project\KimiCode\RHEA_Agent`
- Parameters 留空（或填 `--run-id demo01`）

**VSCode**（`.vscode/launch.json`）：

```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "工具: db_inspect",
      "type": "debugpy",
      "request": "launch",
      "module": "rhea_agent.tools.db_inspect",
      "cwd": "${workspaceFolder}",
      "console": "integratedTerminal"
    }
  ]
}
```

---

## 3. 第二层：Agent 闭环（AI 助手调用工具）

这一层让 DeepSeek 大模型自己决定调用哪个工具。例如让它检查数据库：

```bash
.venv/Scripts/python -m rhea_agent.agent_loop --task "检查 UFH1 数据库有哪些表、各表行数，并检查 schema 一致性，最后用中文简要汇报" --run-id ai01 --max-steps 5
```

参数说明：`--task` 任务描述；`--run-id` 运行归档名；
`--max-steps 5` 最多让 AI 思考 5 轮（防止失控）；还可用 `--total-timeout-s 900` 限制总时长。

**预期输出**：末尾打印运行统计（步数、工具调用次数）和 AI 的中文汇报，
汇报中的数字全部来自工具真实返回，AI 被禁止编造数值。

**去哪里审查**：

| 文件（`runs\ai01\` 下） | 内容 |
|---|---|
| `llm_messages.jsonl` | AI 每轮的回复摘要、它选择了哪个工具、用了什么参数、消耗了多少 token |
| `tool_calls.jsonl` | 工具实际执行记录（与第一层相同格式） |
| `loop_summary.json` | 本次任务总结：结束原因、步数、非法参数次数 |

> **注意：DeepSeek 密钥额度很少。** 每次运行消耗 2–5 次 API 请求。
> 请只在真正需要时运行这一层，不要反复试。日常审查用第一层和测试套件即可。

---

## 4. 第三层：工作流（自动化流水线）

把建库的完整流程（压痕提取 → 融合 → 归一化 → 描述符 → 特征选择 → 建库验证）
排成一条有"质量关卡"的流水线，任何一关 Fail 都会安全终止并如实记录。

### 4.1 完整跑通（影子模式，约 3–4 分钟）

```bash
.venv/Scripts/python -m rhea_agent.workflow.run --sample UFH1 --run-id wf_demo01
```

**预期输出**：JSON 摘要， `"failed": false`，`steps` 里每个步骤都是
`Pass`（最后的 `schema_check` 为 `Warning`，原因见 2.1 节的说明）。

**审查结果**：

- `runs\wf_demo01\workflow_report.md` —— **运行报告**（重点看这个）：
  步骤表格（状态/尝试次数/耗时）+ 决策溯源（每步由规则/工具/人工中的谁决定）；
- `runs\wf_demo01\checkpoints.db` —— 断点存档（支持中断恢复，见 4.2）；
- `tmp\run_wf_demo01\root\` —— 影子目录，所有产出（含重算的数据库副本）都在这里。

> merge（融合）这一步约 2 分钟属正常，它在解混 3GB 的 EDS 原始谱图，请耐心等待。

### 4.2 中断与恢复演示

```bash
# 在 calc_descriptors 步骤前故意暂停
.venv/Scripts/python -m rhea_agent.workflow.run --sample UFH1 --run-id wf_demo02 --pause-before calc_descriptors

# 终端会提示恢复命令。确认想继续后执行：
.venv/Scripts/python -m rhea_agent.workflow.run --resume wf_demo02 --resume-value true
```

恢复后流水线从暂停点继续跑完，`workflow_report.md` 的决策溯源里会出现一条
`[human] calc_descriptors: 断点恢复` 记录——这就是"人工确认"留下的痕迹。

### 4.3 人工确认门（production 模式）

默认的 shadow 模式不碰任何正式数据。如果未来要把验证过的结果写回正式库，
需要 `--mode production --allow-production`，此时每个写正式库的步骤都会
**暂停并等待人工批准**（interrupt），不批准就终止。本阶段建议不要主动使用。

---

## 5. 运行测试套件（32 个自动检查）

项目自带 32 个自动化测试，覆盖三层功能。命令行运行：

```bash
.venv/Scripts/python -m pytest tests/ -q
```

**预期输出**：`32 passed in X.XXs`（约 5 秒，全部用假模型，不消耗 API 额度）。

三组测试的含义：

| 分组（文件） | 检查什么 |
|---|---|
| 工具级（`tests\test_tools.py`，14 个） | 工具正常/缺失输入的识别、非法参数被拒绝、安全边界（不许写原始数据）、重复运行结果一致 |
| 工作流级（`tests\test_workflow.py`，5 个） | 缺样品时安全终止、失败重试不超上限、中断能恢复、非法参数被拦 |
| Agent 级（`tests\test_agent_loop.py`，6 个） | AI 闭环的工具选择、非法参数计数、失败如实回传、步数上限（全部用假模型） |

**IDE 中配置 pytest**：

- **PyCharm**：`Settings → Tools → Python Integrated Tools → Testing` 选 `pytest`；
  然后打开 `tests` 文件夹，右键任意测试文件 → `Run pytest`。
- **VSCode**：左侧边栏烧杯图标（Testing）→ `Configure Tests` → 选 `pytest` →
  选 `tests` 目录；之后可点击单个测试旁边的绿色三角运行。

---

## 6. 数值对照审查（验证"重算结果和原来一样"）

如果想亲自确认影子副本里的重算结果与基线数据一致，在终端运行：

```bash
.venv/Scripts/python -c "from rhea_agent.tools import qc; rep = qc.compare_parquet('data/database/UFH1_features.parquet', 'tmp/run_wf_demo01/root/data/database/UFH1_features.parquet'); print(rep['status'], '| 行数:', rep['rows_baseline'], 'vs', rep['rows_candidate'])"
```

输出 `Pass | 行数: 9000 vs 9000` 表示逐列数值全部一致（相对误差容差 10⁻⁶）。
把 `UFH1_features` 换成 `UFH1_descriptors` 可对照物性描述符。
（前提是先跑过 4.1 的工作流，影子目录里才有产出。）

也可以用只读工具直接查看影子库：

```bash
.venv/Scripts/python -m rhea_agent.tools.db_inspect --db-path tmp/run_wf_demo01/root/data/database/UFH1.db
```

---

## 7. 安全边界速查表

| 操作 | 安全级别 | 说明 |
|---|---|---|
| `db_inspect` / `schema_check`（任意数据库） | ✅ 完全安全 | 只读连接，不可能写入 |
| 任何工具/工作流的默认（shadow 影子）模式 | ✅ 完全安全 | 所有写入都在 `tmp\run_<名字>\root\` 副本里 |
| `pytest tests/ -q` | ✅ 完全安全 | 不碰正式数据，不耗 API 额度 |
| `agent_loop`（AI 闭环） | ⚠️ 谨慎 | 每次消耗少量 DeepSeek 额度（密钥很有限） |
| `--mode production --allow-production` | ⛔ 需人工确认 | 会写正式库/正式输出，且逐步暂停等待批准 |

**正式数据为什么不会被静默改动**（三层保险）：
1. 路径守卫：程序层面禁止写 `data\` 下的原始数据目录（NanoInd/EDS/EBSD）；
2. 影子机制：所有处理流程默认先复制再计算，写入只发生在 `tmp\` 里的副本；
3. 人工确认门：写正式库必须显式加 `--allow-production` 并在运行中逐步批准。

---

## 8. 常见问题

**Q1：终端里中文变成乱码？**
Windows 老终端的编码问题，不影响结果文件（日志都是 UTF-8）。
解决方法：用 IDE 内置终端（PyCharm/VSCode 默认 UTF-8），或先执行
`set PYTHONIOENCODING=utf-8` 再运行命令。

**Q2：`nanoind_eds_merge`（融合）跑了 2 分多钟是不是卡死了？**
不是。它在读取并解混 3GB 的 EDS 原始谱图（.spd 文件），正常耗时约 2 分钟。
工作流全链（4.1 节）总共约 3–4 分钟。

**Q3：`schema_check` 为什么总是 Warning？**
正式库里的 EBSD 两张表（ebsd_pixels、ebsd_boundaries）缺少 6 个查询加速索引，
这是建库时的历史遗留，只影响查询速度、不影响数据正确性。报告里
`"consistent": true` 才是关键结论（数据本身是一致的）。

**Q4：运行报错 "找不到 NanoMech.csv / 找不到数据库"？**
多半是工作目录不对。确认终端里 `cd` 到了 `D:\project\KimiCode\RHEA_Agent`
再运行（IDE 打开项目根目录后，内置终端默认就在这里）。

**Q5：`runs\` 和 `tmp\` 里的东西越来越多，能删吗？**
可以。这两个目录全是运行记录和影子副本，删除不影响正式数据。
建议保留你想留档的那次运行的 `runs\<名字>\` 文件夹即可。
