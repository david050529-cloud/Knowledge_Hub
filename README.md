# Knowledge Hub

**本地优先、LLM 辅助的科研知识仓库**：把 PDF 论文变成可检索、可分析、可回溯的本地知识库。

它把“读过的论文”沉淀为四类资产：

1. 本地保存的 PDF 原文与可读的 Markdown 概要；
2. SQLite 中的文献元数据、结构化抽取与 FTS5 全文索引；
3. 可选 FAISS 向量索引，用于语义检索 / RAG；
4. 引用关系网络（NetworkX + PyVis，生成可离线打开的交互式 HTML）。

默认只连接本机模型服务，**未经显式允许，不会把文献内容发送到非本机地址**。所有原始 PDF、摘要文件、数据库和向量索引都保存在本地 `data/` 目录。

> 这是一个单用户、单机优先的研究原型，不是多租户系统或 Zotero 的替代品。请阅读最后的“限制”部分。

---

## 功能

| 需求 | 实现 |
| --- | --- |
| 文献解析与 Markdown 概要 | PyMuPDF 提取文本；章节识别；按章节分块；调用 OpenAI 兼容接口生成 Markdown 概要 |
| 方法、实验、创新点、不足 | 同一次结构化分析中返回 JSON 字段：`methods`、`experiments`、`novelty`、`research_gap`、`limitations` 等；落盘到 `extraction_json` |
| 研究领域分类 | 读取 `taxonomy.toml` 中的标签，做零样本分类；标签可自行修改 |
| 引用关系图 | 解析 References；按 DOI 和规范化标题匹配库内文献；NetworkX 构建有向图；PyVis 生成离线 HTML |
| 快速检索 | SQLite FTS5（trigram）+ 向量检索（FAISS，未安装时用 NumPy 精确计算）+ RRF 混合排序 |
| 模型后端可切换 | 统一的 OpenAI 兼容 `LLMClient` / `EmbeddingClient`；本地 Ollama、vLLM、LM Studio 或云端 API 只改配置 |
| 本地优先 | 隐私门禁、默认拒绝远端模型、摘要与数据本地存储、图谱 HTML 不依赖外部 CDN |
| 零模型演示 | `provider = "mock"` + `provider = "hashing"` 可完全离线跑通流程 |

---

## 快速开始

### 1. 环境

- Python 3.11 及以上
- 建议使用虚拟环境
- 本地模型可选：[Ollama](https://ollama.com/)；不安装时也能用离线演示模式

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
python -m pip install -e ".[ui,faiss,dev]"
```

也可以使用 `uv`：

```powershell
uv venv
uv pip install -e ".[ui,faiss,dev]"
```

> `faiss-cpu` 是可选依赖；安装失败时系统自动回退到 NumPy，语义检索仍然可以工作，只是计算方式是精确扫描。

### 2. 初始化配置

```powershell
kh init
kh doctor
```

`kh init` 会生成：

- `config.toml`：运行配置
- `taxonomy.toml`：研究领域标签体系
- `data/` 目录（数据库、PDF、摘要、导出文件）

`config.toml` 不保存 API key，只保存“从哪个环境变量读取 key”。

### 3. 本机模型（推荐）

```powershell
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text
```

默认 `config.toml` 已指向：

```toml
[llm]
provider = "ollama"
base_url = "http://localhost:11434/v1"
model = "qwen2.5:7b-instruct"

[embedding]
provider = "ollama"
base_url = "http://localhost:11434/v1"
model = "nomic-embed-text"
```

如果你的机器已安装其他模型，把 `model` / `embedding.model` 改成实际拉取的模型名即可。

### 4. 导入与检索

```powershell
kh add .\papers --recursive
kh list
kh search "Transformer 时序预测"
kh search "哪些工作处理了长程依赖" --mode hybrid
kh graph
kh web
```

- `kh add` 默认同时调用 LLM 分析和 embedding。不想联网或没启动模型时可以加 `--no-llm` / `--no-embed`；LLM 调用失败时会按配置降级为本地规则摘要。
- `kh graph` 默认生成 `data/exports/citation_graph.html`，可离线打开。
- `kh web` 启动本地 Streamlit 界面，默认只监听 `127.0.0.1`。
- 重复导入按 PDF 的 SHA-256 去重。

### 5. 没有 Ollama？先跑离线演示

仓库提供 `config.demo.toml`，使用“本地规则摘要 + 哈希向量”，不调用任何模型服务：

```powershell
python scripts/create_demo.py
$env:KH_CONFIG = "config.demo.toml"
kh web
```

`create_demo.py` 会生成 3 篇**明确标注为 SYNTHETIC DEMO 的虚构论文**，用来说明流程和引用图。它们不是真实论文，也不会写入正式 `data/`。

演示模式只适合验证安装与交互；摘要是规则抽取，向量的语义能力也很弱。正式使用请切换到 Ollama 或自建模型。

---

## 使用界面

```powershell
kh web
# 只启动服务，不自动打开浏览器
kh web --no-browser
```

界面有四个页面：

- **入库**：上传 PDF；勾选是否使用大模型和是否生成向量；显示处理结果；
- **文献库**：按领域筛选、按标题查找、查看 Markdown 摘要和结构化字段、下载 Markdown；
- **检索**：混合 / FTS5 / 语义三种模式，按领域和年份过滤；
- **引用图谱**：生成可拖拽缩放的引用网络，支持下载独立 HTML。

### 界面预览

以下截图来自 `config.demo.toml` 的**合成演示数据**，不是真实论文：

![文献库](docs/ui-library.png)

![检索](docs/ui-search.png)

![引用图谱](docs/ui-graph.png)

默认绑定 `127.0.0.1`。不要把 `--host 0.0.0.0` 暴露到不可信网络；当前版本没有登录鉴权。

Streamlit 的用量统计在配置和启动命令中均已关闭。

---

## 配置

完整注释模板见 [`config.example.toml`](config.example.toml) 和 [`kh/templates/config.toml`](kh/templates/config.toml)。

### 切换到云端 OpenAI 兼容 API

```toml
[llm]
provider = "openai"
base_url = "https://api.deepseek.com/v1"   # 也可换成 OpenAI、智谱、通义等兼容地址
model = "deepseek-chat"
api_key_env = "DEEPSEEK_API_KEY"

[embedding]
provider = "openai"
base_url = "https://api.deepseek.com/v1"
model = "your-embedding-model"
api_key_env = "DEEPSEEK_API_KEY"

[privacy]
allow_remote_llm = true
allow_remote_embedding = true
```

PowerShell：

```powershell
$env:DEEPSEEK_API_KEY = "sk-..."
```

**云端模式会把提取出的论文文本发送给对应服务。** 如果处理未发表草稿、审稿材料或敏感实验数据，请使用本机模型，或至少确保 `allow_remote_*` 只在明确授权时开启。

### 在局域网自建服务

如果 Ollama / vLLM / LM Studio 跑在另一台机器上，可以显式信任其主机：

```toml
[privacy]
trusted_hosts = ["192.168.1.20"]
```

`trusted_hosts` 只接受配置中的主机名或 `host:port`，不会自动信任任意 DNS 解析结果。

### 其他模型服务

- **Ollama**：`provider = "ollama"`，OpenAI 兼容地址通常是 `http://localhost:11434/v1`。
- **vLLM / LM Studio**：`provider = "openai"`，`base_url` 改为本机服务地址，例如 `http://localhost:1234/v1`；本地通常不需要 key，`api_key_env` 留空即可。
- **mock**：`provider = "mock"`，不调用模型，使用本地规则摘要；`embedding.provider = "hashing"` 为离线哈希向量。
- **OpenAI 兼容网关**：把 `provider` 设为 `"openai"`（`"openai_compatible"` 也是别名），并设置 `base_url`、`model`、`api_key_env`。

### 研究领域标签

编辑 `taxonomy.toml`：

```toml
labels = [
  "计算机视觉",
  "自然语言处理",
  "机器学习",
  "强化学习",
  "数据挖掘与知识发现",
  "系统、网络与分布式计算",
  "软件工程",
  "人机交互",
  "安全与隐私",
  "其他",
]
```

系统始终会补一个“其他”作为兜底。分类是零样本的：修改标签不需要重新训练模型；改完后可以用 `kh reanalyze --all` 让已有文献重新分类。

### 分块与上下文预算

```toml
[chunking]
target_chars = 1400
overlap_chars = 180
min_chars = 80
index_full_text = true

[llm]
max_input_chars = 30000
```

- `max_input_chars` 是发给模型的正文字符预算。系统优先保留方法、实验、结论、局限等章节，而不是简单截断正文前 3 万字。
- 单次论文分析的输入仍受所选模型上下文窗口限制；上下文较小的模型请调低该值。
- `min_chars` 用于丢弃同一章节末尾过短的尾块；每个新章节的第一块始终保留（很短的“Limitations”章节也不会被整体跳过）。
- `index_full_text = true` 时，FTS5 索引分块后的正文（参考文献不进入关键词索引）。

---

## 架构与数据流

```text
PDF
 │  PyMuPDF 提取
 ▼
页面文本 → 章节识别 → 参考文献切分
 │                │
 │                └── references 表 → 标题/DOI 匹配 → 引用图
 ▼
章节分块（排除 References / 致谢）
 │
 ├── 关键词索引：SQLite FTS5 trigram
 │
 ├── 语义索引：embedding → SQLite BLOB → FAISS / NumPy
 │
 └── LLM 分析（Markdown 概要 + JSON 结构化字段）
          │
          ▼
   SQLite documents / chunks / embeddings
   data/summaries/<sha256>.md
```

核心模块：

| 文件 | 职责 |
| --- | --- |
| [`kh/pdf_parser.py`](kh/pdf_parser.py) | PyMuPDF 提取、章节识别、摘要与 DOI 提取、References 切分 |
| [`kh/chunking.py`](kh/chunking.py) | 按章节和字符预算分块，排除参考文献与致谢，记录页码 |
| [`kh/llm.py`](kh/llm.py) | OpenAI 兼容 Chat 客户端、JSON 解析与重试、隐私门禁 |
| [`kh/embeddings.py`](kh/embeddings.py) | OpenAI 兼容 embedding 客户端、离线哈希向量 |
| [`kh/analysis.py`](kh/analysis.py) | 将论文交给模型、校验输出、降级策略、离线规则摘要 |
| [`kh/prompts.py`](kh/prompts.py) | 研究分析 Prompt、上下文预算和章节优先级 |
| [`kh/db.py`](kh/db.py) | SQLite schema、FTS5、chunks、embeddings、references |
| [`kh/references.py`](kh/references.py) | 引用条目匹配与解析 |
| [`kh/vector_store.py`](kh/vector_store.py) | FAISS 索引缓存与 NumPy 回退 |
| [`kh/retrieval.py`](kh/retrieval.py) | FTS5 查询、语义检索、RRF 混合检索 |
| [`kh/graph.py`](kh/graph.py) | NetworkX 引用图与自包含 PyVis HTML |
| [`kh/library.py`](kh/library.py) | 入库、重新分析、重建索引、检索编排 |
| [`kh/cli.py`](kh/cli.py) | 命令行 |
| [`kh/ui.py`](kh/ui.py) | Streamlit 界面 |

### 数据库

- `documents`：元数据、摘要、结构化提取、全文、状态
- `chunks`：分块文本、章节、页码
- `embeddings`：`chunk_id`、模型名、维度、向量（float32）
- `references_table`：原始参考文献条目、DOI、解析到的库内文献
- `documents_fts`：FTS5 虚拟表（trigram）
- `schema_meta`：schema 版本

### 文件

```text
data/
├── library.sqlite3
├── pdfs/<sha256>.pdf
├── summaries/<sha256>.md
├── index/                  # FAISS 缓存（可选）
├── inbox/                  # 上传暂存
└── exports/citation_graph.html
```

---

## 检索说明

### 关键词检索

- SQLite FTS5 + `trigram` 分词，适合英文词和中文字符串；
- 检索词按空格/标点切分，默认要求全部命中，无结果时再尝试 OR；
- 3 个字符以上的词走 FTS5；1–2 个字符的词（如 `AI`、中文双字词）走 SQL 扫描补偿；
- 标题、作者、摘要、Markdown 概要和分块正文都会进入索引；
- 参考文献不会进入关键词索引，避免“论文引用了某个标题就命中该词”的噪声。

`kh search ... --mode keyword` 只做关键词检索；`kh search "问题" --mode semantic` 只做向量检索；默认是混合检索。

### 语义检索

- 分块正文与标题、章节名一起编码；
- 默认使用查询向量与 chunk 向量的余弦相似度；
- 装了 `faiss-cpu` 时使用 FAISS `IndexFlatIP`，否则用 NumPy 精确计算；
- 过滤（领域、年份）时直接在 SQLite 取对应向量，不做近似索引裁剪；
- 不包含参考文献分块。

### 混合检索

关键词结果与语义结果按 reciprocal rank fusion（RRF）合并：

```text
score(d) = Σ w_source / (k + rank_source(d))
```

`k`、权重和返回条数可在 `[retrieval]` 中调整。

---

## 隐私与安全模型

**默认配置不会把文本发到非本机地址。**

- `privacy.allow_remote_llm = false`：任何非 loopback 的 LLM 地址都会被拒绝；
- `privacy.allow_remote_embedding = false`：同上，针对 embedding；
- `privacy.trusted_hosts` 可显式信任自建局域网服务；
- API key 只通过环境变量读取；
- 图谱 HTML 的 JS/CSS 全部内联，无 CDN 请求；
- Streamlit 不启用 usage stats；
- 模型调用被隐私策略拒绝时，入库任务可以降级为本地摘要（取决于 `llm.on_error`），而不是偷偷发送。

> 重要：使用 `provider = "openai"` 并设置 `allow_remote_* = true` 后，论文文本会离开本机。系统的“本地优先”是默认策略和显式闸门，不代表云端模式也保密。未发表数据请优先使用本机模型。

另外：

- `data/` 是知识仓库的全部状态，注意备份；
- 摘要和结构化字段是模型生成内容，必须人工复核；系统会保存 `analysis_status` 和错误信息；
- 当前没有用户认证，`kh web` 默认只绑定 `127.0.0.1`。暴露到局域网前请自行加反向代理和鉴权；
- 建议不要在公开仓库提交 `config.toml`、`data/` 或 `.env`。仓库的 `.gitignore` 已忽略它们。

---

## 命令参考

```text
kh init [DIR]                 # 生成 config.toml、taxonomy.toml 与数据目录
kh doctor                     # 检查配置、依赖、隐私策略与库状态
kh add PATH... [--recursive]  # 导入 PDF；--no-llm / --no-embed
kh list [--domain D]          # 列出文献
kh show DOC_ID [--json]       # 查看摘要；--full 在 JSON 中包含全文
kh search QUERY               # --mode hybrid|keyword|semantic --domain --year-from --year-to
kh graph                      # 默认输出 data/exports/citation_graph.html
kh reindex                    # 重建 FTS 与当前 embedding 向量
kh reanalyze DOC_ID...        # 重新分析；--all、--embed、--no-llm
kh resolve                    # 重新匹配尚未解析的参考文献
kh stats                      # 统计
kh web                        # 启动 Streamlit 界面
```

全局选项：

```text
kh --config path/to/config.toml COMMAND ...
kh --debug COMMAND ...
```

也支持环境变量 `KH_CONFIG`。

常用组合：

```powershell
# 只做解析、摘要、分块和 FTS，不调用模型
kh add .\papers --no-llm --no-embed

# 用当前 embedding 模型重建所有向量（例如切换模型或维度后）
kh reindex --embeddings-only

# 修改 taxonomy.toml 后重新分类全部文献
kh reanalyze --all

# 只看库内引用关系；把未收录的参考文献也显示出来
kh graph
kh graph --include-external
```

---

## 测试与开发

```powershell
python -m pytest -q
ruff check kh tests app.py
```

测试覆盖：

- 配置加载、路径解析、隐私门禁；
- PDF 章节/摘要/DOI/参考文献提取；
- 提示词预算；
- LLM JSON 校验、失败降级；
- mock LLM JSON 服务器的真实 OpenAI SDK 往返；
- FTS5、中文短词检索、语义与混合检索；
- 入库、去重、引用解析、图谱、重新分析与重建索引；
- 自包含 HTML 断言。

项目依赖声明在 [`pyproject.toml`](pyproject.toml)。

---

## 设计取舍与已知限制

- **扫描版 PDF 不做 OCR**。没有可提取文本时会给出明确错误；需要 OCR 的论文请先处理。
- **章节识别是文本启发式**，不依赖版面字体/坐标。极少数排版会造成章节错位，从而影响摘要上下文和分块。
- **参考文献解析是启发式**。编号、空行、行长规则覆盖常见样式，但复杂双栏/无编号引用可能被切分不完美；库内匹配只使用 DOI 和完整标题，宁可漏掉也不乱连边。
- **LLM 输出需要复核**。结构化字段是“论文声称”的内容，不保证实验数字、结论或局限性都被完整捕捉。
- **分类是零样本**，不是训练过的领域分类器；标签体系越贴近你的研究，效果越好。
- **批量导入是串行的**。数千篇时建议在 CLI/上层加任务队列（如 Celery/RQ）和速率限制。
- **无多用户权限模型**。适合个人研究机器。
- **图像、表格和公式**不会完整重建，文本抽取可能丢失版面信息。
- **没有 Zotero / DOI 元数据自动补全**。目前以 PDF 内文本和 PDF 元数据为准。
- **语义检索能力取决于 embedding 模型**；离线 `hashing` 只是可运行的弱基线。
- **数据库迁移**当前是 schema v1，尚未提供升级迁移器。

---

## 后续可扩展点

1. OCR / GROBID 作为解析插件，替换或补强 `pdf_parser`；
2. 引用解析使用 GROBID 或 LLM 抽取，提高非编号参考文献的召回；
3. 增量批量任务队列与失败重试；
4. Zotero / BibTeX / DOI 元数据同步；
5. 查询重写、重排与更细粒度的检索评测；
6. 本地 embedding 模型（如 sentence-transformers）后端；
7. 向量库插件（Chroma、Milvus、pgvector）；
8. 摘要草稿与实验记录的安全上传/加密存储。

---

## License

MIT
