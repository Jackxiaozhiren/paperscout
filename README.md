# PaperScout

[![CI](https://github.com/Jackxiaozhiren/paperscout/actions/workflows/ci.yml/badge.svg)](https://github.com/Jackxiaozhiren/paperscout/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://github.com/Jackxiaozhiren/paperscout)
[![Version](https://img.shields.io/badge/version-0.1.0-informational)](https://github.com/Jackxiaozhiren/paperscout/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**反阿谀奉承的顶刊/预印本自动巡检、撞车证伪与科研路径规划系统。**

PaperScout 面向研究生与科研工程师：在你投入三个月之前，先用一周时间证明这个想法可能已经死了。
它检索真实文献、按「问题 × 方法 × 数据/场景」三轴判定撞车等级、从顶会审稿弱点中挖掘未解缺陷，
最后给出 2–3 条带**必打基线、公开数据集、一周证伪实验与止损标准**的可执行路径。

> 设计立场：工具的第一职责是**否决**，不是鼓励。没有直接撞车时它会明确说"新颖性在本次检索覆盖范围内成立"，
> 并同时声明"没有证据不等于证据不存在"。

- 仓库：<https://github.com/Jackxiaozhiren/paperscout>
- 版本：`0.1.0`
- 许可：MIT（见 [`LICENSE`](LICENSE)）

---

## 1. 它做什么

| 能力 | 入口 | 产出 |
|---|---|---|
| 主题巡检 | `paperscout scout` | PRISMA 流程、年份趋势、Method × Flaw 红海/空白矩阵、路径卡、BibTeX/RIS |
| 撞车证伪 | `paperscout falsify` | Exclusion Ledger：`saturated / contested / adjacent` + 直接撞车数 + 必读对照论文 |
| 只看空白矩阵 | `paperscout gaps` | Method × Flaw 矩阵与候选空白 |
| 离线演示 | `paperscout demo` | 零 CDN 单页 HTML 简报 + `references.bib` / `.ris` |
| 编辑器集成 | `paperscout mcp` | 零依赖 stdio MCP Server（4 个确定性工具） |

**35 类缺陷分类法随包分发**：`src/paperscout/data/taxonomy_snapshot.json`，通过
`importlib.resources` 读取，不依赖任何外部文件、检出布局或兄弟项目。词表快照自带
`taxonomy_sha256`（对 `classes` 做规范化 JSON 哈希），测试会重新计算并比对，因此快照被篡改或被
误改都能被发现。需要试跑一份候选词表时，可显式传入 `vocabulary_path`，此时按路径只读加载，
不污染 `sys.path`，也不回写任何文件。

---

## 2. 安装

要求 Python ≥ 3.10（CI 覆盖 3.11 / 3.12）。运行时依赖仅三个：`pydantic`、`httpx`、`duckdb`。

```bash
git clone https://github.com/Jackxiaozhiren/paperscout.git
cd paperscout
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"
```

或用 pip 直接从 GitHub 安装：

```bash
python -m pip install "git+https://github.com/Jackxiaozhiren/paperscout.git"
```

不安装也可以运行：

```bash
PYTHONPATH=src python -m paperscout demo --offline --out /tmp/paperscout-demo
```

### 环境变量（全部可选）

| 变量 | 作用 |
|---|---|
| `OPENALEX_EMAIL` / `OPENALEX_API_KEY` | OpenAlex polite pool / 独立配额；缺失时共用免费池 |
| `S2_API_KEY` | 启用 Semantic Scholar 源（`--sources` 显式加入时） |
| `PAPERSCOUT_CACHE_DIR` | 库与缓存目录，默认 `~/.cache/paperscout` |
| `PAPERSCOUT_OFFLINE=1` | 全局禁网（也可用 `--offline`） |
| `PAPERSCOUT_LLM_BASE_URL` / `_API_KEY` / `_MODEL` | 可选 LLM 综述模式（OpenAI 兼容接口） |
| `PAPERSCOUT_LOCAL_DATA_DIR` | 可选的本地 OpenReview 语料目录，见下 |

### 可选：本地审稿语料

默认不读取任何本地语料。把 `PAPERSCOUT_LOCAL_DATA_DIR` 指向一个目录，并在其中放置：

- `ICLR_2026.jsonl`：论文元数据（标题、摘要、作者、decision 等）；
- `review_weaknesses_classified.jsonl`：已标注的审稿弱点句（`paper_key` / `class_id` / `text`）。

两个文件都可缺省：缺失时该源标记为 `skipped` 并在报告的 warnings 中说明，其余流程照常完成。
语料属于用户数据，`.gitignore` 已排除 `/data/`，不要提交进仓库。

---

## 3. 五分钟上手

### 3.1 零外网 demo（内置真实元数据快照）

```bash
paperscout demo --offline --out /tmp/paperscout-demo
open /tmp/paperscout-demo/brief.html
```

快照中的 27 条记录逐字来自 OpenAlex / arXiv 真实响应（含 DOI / arXiv ID、摘要、年份、引用数），
来源与查询写在 `brief.json → manifest.snapshot_provenance`；`tools/paperscout_harvest_demo.py`
可完整复现该快照。HTML 不引用任何 CDN，图形为内联 SVG，可离线归档或直接邮件发送。

### 3.2 主题巡检

```bash
paperscout scout "retrieval-augmented generation faithfulness" --since 2023 --out ./dossier
```

### 3.3 撞车证伪（Kill-First Novelty Audit）

```bash
paperscout falsify "self-reflective RAG that critiques its own generations with reflection tokens" --out ./audit
```

### 3.4 只看空白矩阵

```bash
paperscout gaps "llm hallucination detection" --since 2022 --out ./gaps
```

### 3.5 导出与缓存

```bash
paperscout export --out ./bib --format both --db ~/.cache/paperscout/library.duckdb
paperscout cache info --db ~/.cache/paperscout/library.duckdb
paperscout cache clear --db ~/.cache/paperscout/library.duckdb
```

---

## 4. MCP 配置（Claude Code / Cursor / WorkBuddy）

PaperScout 自带一个**零依赖**的 stdio MCP Server（JSON-RPC 2.0，协议版本 `2024-11-05`），
暴露四个确定性工具：

| 工具 | 作用 |
|---|---|
| `scout_papers` | 主题检索 → 去重 → 缺陷挖掘 → 空白矩阵 → 路径 |
| `falsify_research_idea` | 撞车证伪 → 排除台账（含真实 DOI/arXiv 证据） |
| `mine_research_gaps` | 仅返回 Method × Flaw 矩阵与候选空白 |
| `export_bibtex` | 从本地库导出 BibTeX / RIS（无标识符记录自动剔除并计数） |

### Claude Code

```bash
claude mcp add paperscout -- paperscout mcp --out ~/paperscout-mcp
```

或写入 `.mcp.json`：

```json
{
  "mcpServers": {
    "paperscout": {
      "command": "paperscout",
      "args": ["mcp", "--out", "/Users/you/paperscout-mcp"],
      "env": { "OPENALEX_EMAIL": "you@university.edu" }
    }
  }
}
```

### Cursor

`~/.cursor/mcp.json`（或项目内 `.cursor/mcp.json`）使用同样的 `mcpServers` 片段即可。

### WorkBuddy

把上面的 `command` / `args` 填入自定义连接器（MCP）配置，保存后在连接器管理页点击 **Trust** 启用。
未安装 CLI 时可用：

```json
{
  "command": "uv",
  "args": ["run", "--directory", "/absolute/path/to/repo", "paperscout", "mcp"]
}
```

工具返回值是 JSON 文本（`content[0].text`），并附 `report` 路径；错误以 `isError` 与稳定错误码返回，
不会让服务进程崩溃。日志只写 stderr——stdout 是传输通道。

---

## 5. 架构

```
src/paperscout/
  models.py ids.py enums.py venues.py config.py errors.py ratelimit.py
  lexicon.py                 # 方法族 / 评测场景 / 公开数据集的固定词表（可审计）
  sources/                   # openalex, arxiv, semanticscholar, local_openreview, http
  storage/                   # library(duckdb|sqlite), dedupe, textindex(BM25/TF-IDF)
  ingest/pipeline.py         # 多源抓取、PRISMA、query hash 缓存
  novelty/                   # query_expansion, overlap, ledger, llm(可选，带引文闸门)
  gaps/                      # taxonomy(随包快照), flaw_signals, flawminer, matrix, paths
  export/                    # bibtex / ris
  report/                    # 零 CDN 单页 HTML + 内联 SVG
  service/api.py             # scout / falsify / mine_gaps / demo
  cli.py mcp_server.py demo.py
  data/                      # 真实元数据快照 + 35 类词表快照
```

数据流：

```
QueryPlan ──► Source.fetch ──► PaperRecord ──► dedupe(union-find) ──► Library(upsert+cache)
                                                                          │
                     ┌────────────────────────────────────────────────────┘
                     ▼
              FlawMiner(摘要/审稿) ──► GapMatrix ──► PathPlanner ──► Report/BibTeX/RIS
                     │
                     └──► OverlapScorer ──► ExclusionLedger（falsify 模式）
```

---

## 6. 零幻觉契约（可被测试验证）

1. **每条记录必须有确定性标识符**：`doi` / `arxiv_id` / `openalex_id` / `openreview_forum` 之一。
   仅有标题的记录可以入库用于去重，但**永不进入报告、台账、矩阵与 BibTeX**，并在 PRISMA 中计入
   `excluded_no_identifier`。
2. **canonical_id 由标识符强制推导**，优先级 DOI > arXiv > OpenAlex > OpenReview > 标题指纹；
   合并时若出现更强标识符，主键升级并重指别名表。
3. **LLM 只能改写措辞，不能引入论文**：提示词只含闭集候选，返回的每个 `evidence_ids` 都要与候选集合求交，
   无效 id 被丢弃并记录在 `rejected_claims`；无有效证据的子方向整条删除。
4. **HTML 中的每条文献链接**都能在本次记录集合中找到（测试 `test_report_links_only_point_at_known_papers`）。
5. **快照与词表可复核**：`taxonomy_sha256` 由测试从 `classes` 重新计算；`source_sha256` 与
   `manifest.snapshot_provenance` 记录数据来源；`tools/paperscout_harvest_demo.py` 可复现 demo 快照。

---

## 7. API 礼貌与缓存

- **arXiv**：令牌桶强制单连接 **≥ 3.0 秒/次**，重试同样受此约束；环境变量无法把间隔调到 3 秒以下。
  500/502/503/504 指数退避，429 读取 `Retry-After`。
- **OpenAlex**：支持 `OPENALEX_EMAIL` / `OPENALEX_API_KEY` polite pool；自动解析 429 `Retry-After`；
  无 key 时使用 page 分页（免费池不允许 cursor 深翻，401 会给出明确提示而不是静默空结果）。
- **缓存**：`query_hash` = 查询语义（文本归一化、年份窗、来源、limit 等）+ 结果 canonical ids；
  默认 TTL 7 天，命中时零网络、毫秒级返回。重复运行同一查询是幂等的（upsert + 别名表）。
- **本地库**：默认 DuckDB，`--db` 可指定路径；若环境无 DuckDB 自动回退 SQLite（同一 schema）。

---

## 8. 判定口径（可复算）

撞车分级的两个入口（`novelty/overlap.py`）：

- 问题相似度 ≥ 0.58 且方法轴 ≥ 0.5（用户指定场景时还要求场景轴 ≥ 0.3）；
- 方法族完全一致（≥ 0.8）且术语覆盖 ≥ 55% 且问题相似度 ≥ 0.35。

`total` 仅用于排序。问题相似度 = 0.55 × TF-IDF 余弦（标题优先）+ 0.45 × 术语覆盖率。
台账判定：同一子方向 ≥2 条直接撞车，或 ≥1 条且近两年爆发（surging）→ `saturated`；
≥1 条直接撞车或 ≥2 条部分重叠 → `contested`；其余 `adjacent`。综述类论文不计入台账
（它们不是竞争者），只在警告中计数。
空白矩阵阈值（`gaps/matrix.py`）：红海需 ≥3 篇且占该族 ≥25%；候选空白需 `gap_score ≥ 0.30`
且该族缺陷流行度 ≤15%。所有阈值都是命名常量，报告脚注会打印当前值。

---

## 9. 质量门禁与 CI

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev]"

.venv/bin/ruff check src tests              # 0 issue
.venv/bin/mypy --strict src/paperscout      # 0 error
.venv/bin/pytest -q                         # 252 passed，零外网、零跳过
.venv/bin/paperscout demo --offline --out /tmp/paperscout-demo
uv build                                    # sdist + wheel
```

离线保证：`tests/paperscout/conftest.py` 使用 autouse fixture 把 `socket.socket` /
`socket.create_connection` 替换为断言，任何真实网络调用都会让测试失败。

CI（[`.github/workflows/ci.yml`](.github/workflows/ci.yml)）在每次 `push` 与 `pull_request` 上，
对 Python 3.11 与 3.12 分别执行同一套门禁：`ruff check src tests`、
`mypy --strict src/paperscout`、`pytest -q`、`paperscout demo --offline --out /tmp/paperscout-ci-smoke`
（并断言 HTML 无 CDN 引用、`.bib`/`.ris` 非空），最后 `python -m build` 校验打包。

---

## 10. 已知限制（请按此判断可信度）

- **摘要信号是启发式**：`abstract_cue_*` / `field_gap_cue` 命中会附原始句，但仍可能有假阳性；
  矩阵与路径在落地前应阅读证据句。审稿弱点信号精确度更高，但只覆盖本地语料中已标注的论文。
- **方法族与场景是固定词表**：跨领域新词需要改 `lexicon.py`（这是有意的：保证两次运行可比）。
- **相似度是词法的**：不下载嵌入模型，跨术语改写（"grounding" vs "faithfulness"）依赖同义词表。
- **小语料阈值**：几十篇论文时红海/空白判定依赖比例阈值，报告中会给出样本数，勿过度解读。
- **仅英文语料**；非英文文献覆盖不足。
- **快照有时效**：`demo_snapshot.json` 的抓取日期写在文件内，引用前请重跑 harvester 或改用在线模式。

---

## 11. 许可

PaperScout 以 [MIT 许可](LICENSE)发布，Copyright (c) 2026 PaperScout contributors。
