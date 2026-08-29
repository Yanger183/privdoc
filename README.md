<div align="center">

# 🔒 PrivDoc

**本地优先、隐私保护的文档问答工具 / Local-first, privacy-preserving Q&A over your documents.**

用自然语言提问，得到**基于你的文件、带出处引用**的答案 —— 全程离线。

*Ask in plain language; get answers **grounded in your files** — with citations, fully offline.*

**不上传文档 · 不上传问题 · 不上云 · 一切都在你本机运行**
*No documents. No queries. No cloud. Everything runs on your machine.*

</div>

---

## 🌟 Why PrivDoc / 为什么做 PrivDoc

当 PDF、笔记、报告越攒越多，想在一个文件里快速找到某条事实会非常痛苦——而把内容丢给云端 AI，就意味着把**你的私有数据发到别处**。

*Once you accumulate PDFs, notes, and reports, finding a specific fact in them is painful — and pasting them into a cloud AI means sending your private data elsewhere.*

**PrivDoc** 是一个小巧、可定制、本地优先的 RAG（检索增强生成 / Retrieval-Augmented-Generation）工具，它：

- 🔍 用**语义理解**搜索你的文档，而不是简单关键词匹配。
- 🧾 回答**严格基于文档**，并给出**来源引用**。
- 🛡️ 默认**不把任何文件或问题发往公网**——它只与本机 Ollama 服务通信。
- ⚙️ 可自由换成其他 embedding 模型、大语言模型，以及调节检索条数。
- 🧱 采用清晰、可测试、可独立替换的模块结构——非常适合学习和扩展 RAG。

## 🧠 How it works / 工作原理

```
                         ┌──────────────────────────────────────────────────┐
  your documents         │              PrivDoc（全部本地 / all local）       │
  (PDF / DOCX / MD)      │                                                  │
  ──────────────────▶    │  ﹝ingest / 摄取﹞  Load → Chunk → Embed          │
                         │                         │                        │
                         │                         ▼                        │
                         │  ﹝store / 存储﹞    向量索引 (ChromaDB)           │
                         │                            │                      │
  your question ──────▶  │  ﹝retrieve / 检索﹞  Top-k 相关分块               │
  (你的问题)              │                            │                      │
                         │                            ▼                      │
                         │  ﹝generate / 生成﹞   LLM 带出处生成回答           │
                         └──────────────────────────────────────────────────┘
                                        │
                                        ▼
                         带引用、有据可依的回答 / cited & grounded answer
```

1. **摄取 / Ingest** – 递归发现你的文件、抽取文本、并按段落感知切成**相互重叠的分块**。
2. **存储 / Store** – 为每个分块生成向量，持久化到本地向量数据库。
3. **提问 / Ask** – 为问题生成向量，检索最相关的分块，并让本地大模型**仅依据这些分块**回答，处处标注事实来源。

## 🚀 Quick start / 快速开始

需要 **Python 3.10+**，以及一个运行中的 [Ollama](https://ollama.com) 服务。

*Requires Python 3.10+ and a running Ollama instance.*

```bash
# 1. 安装 PrivDoc（含 UI 与存储扩展）/ install with UI & storage extras
pip install -e "privdoc[store,ui]"

# 2. 拉取一次小 embedding 模型（此后可完全离线）
#    pull a small embedding model once (fully offline afterwards)
ollama pull nomic-embed-text
ollama pull qwen2.5:7b        # 或任意你喜欢的对话模型 / any chat model

# 3. 索引一个文档目录（PDF/DOCX/TXT/MD）/ index a folder of documents
privdoc index --doc-dir ./my-docs

# 4. 提问——完全本地 / ask, fully local
privdoc ask "去年安全审查的关键结论是什么？"

# 5. 或启动漂亮的可视化界面（默认仅本机可访问）/ or launch the web UI (localhost only)
privdoc serve
```

### CLI 命令参考 / CLI reference

| 命令 / Command | 作用 / What it does |
| --- | --- |
| `privdoc index  [-d <docs>] [--force]` | 加载、分块、向量化并持久化文档 / Load, chunk, embed & persist |
| `privdoc ask "<问题>" [--top-k N] [--show-evidence]` | 有据可依的问答，带引用 / Grounded Q&A with citations |
| `privdoc serve [--host 127.0.0.1] [--port 7860]` | 启动本地 Web 界面 / Start the local web UI |
| `privdoc status` | 查看索引大小与 Ollama 连接状态 / Index size + Ollama connectivity |

### Python API 用法 / Python API

```python
from privdoc.config import Config
from privdoc.engine import build_engine

cfg = Config.from_cli(doc_dir="./my-docs", index_dir="./.privdoc/index")
engine = build_engine(cfg)

engine.index()                        # 构建/刷新索引 build & refresh the index
result = engine.ask("总结一下 Q3 营收增长的驱动因素。")

print(result.answer)                  # 基于文档的回答 / grounded answer
print(result.sources)                 # e.g. ['reports/q3.md']
```

## ⚙️ Configuration / 配置

PrivDoc 使用合理默认值，所有旋钮都可调——详见 [`src/privdoc/config.py`](src/privdoc/config.py)。主要选项：

| 配置项 / Setting | 默认值 / Default | 含义 / Meaning |
| --- | --- | --- |
| `ollama.base_url` | `http://localhost:11434` | 本地模型服务地址 |
| `ollama.embed_model` | `nomic-embed-text` | 向量模型 |
| `ollama.llm_model` | `qwen2.5:7b` | 对话模型 |
| `chunk_size` / `chunk_overlap` | `800` / `120` | 分块窗口 |
| `top_k` | `5` | 每次提问检索的分块数 |
| `remote_llm_base_url` / `.api_key` | *(留空 = 本地)* | **可选（opt-in）** 远程大模型 |

> 🔎 **隐私提示 / Privacy note**：只要 `remote_llm_base_url` 留空，**任何数据都不会离开你的机器**——调用更强大的云端模型是需要你**显式选择**的可选项，而非默认行为。

## 🧱 Architecture / 架构

PrivDoc 刻意采用模块化设计，每个部分都能独立学习、测试或替换：

| 模块 / Module | 职责 / Responsibility |
| --- | --- |
| `privdoc/ingest/` | 文件发现、加载器（PDF/DOCX/文本）与段落感知分块 |
| `privdoc/embeddings/` | `EmbeddingProvider` 协议 + Ollama 实现 |
| `privdoc/store/` | 持久化向量存储（Chroma）与变更跟踪 |
| `privdoc/llm/` | `LLMClient` 协议 + 本地与远程实现 |
| `privdoc/rag/` | `RagEngine`：编排、提示词、出处引用 |
| `privdoc/server/` | 可选 Gradio Web 界面 |
| `privdoc/cli.py` | 基于 Typer 的命令行接口 |

## 🛠 Development / 本地开发

```bash
pip install -e "privdoc[dev]"
pytest                 # 运行测试 / run the test suite
ruff check .           # 代码检查 / lint
```

参与贡献请见 [`CONTRIBUTING.md`](CONTRIBUTING.md)。
*See CONTRIBUTING.md for guidelines.*

## 🙌 Contributors / 协作者

- **PrivDoc Contributors** — the community & maintainers
- **TraeCode** — co-author & development partner

## 🗺 Roadmap / 路线图

- [ ] 通过可配置提示词支持中英双语提问 / bilingual queries via configurable prompts
- [ ] 回答中引用段落的高亮定位 / inline highlighting of cited spans
- [ ] 支持更多文档格式（`.pptx`、`.epub`…）
- [ ] 文件变化时自动更新索引（watch 模式）
- [ ] 在 `EmbeddingProvider` 协议之上支持更多云端 Provider 插件

## 📄 License / 开源协议

[MIT](LICENSE)

---

*PrivDoc 是一个安全、友好的 RAG 探索伙伴——保持开源，让每个人都能学习并贡献。*
*Built to be a safe, friendly companion for exploring RAG, in the open, for everyone to learn from and contribute to.*