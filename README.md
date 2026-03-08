# RAG复习项目第一版

这是一个基于 LangChain 1.x 的完整 RAG（检索增强生成）示例项目，演示了从文档加载到问答生成的完整流程。

> **版本**: v1.0.0 - 初始版本，完整 RAG 功能

## ✨ 功能特性

- **完整的 RAG 流程**：从文档加载、向量化到问答检索的完整工作流
- **多种文档格式支持**：TXT、PDF、Markdown、Word（.docx）、HTML、JSON、CSV（共 8 种格式）
- **本地 Ollama 模型支持**：无需 API 密钥，使用 Ollama 本地运行嵌入模型和 LLM
- **增量更新和哈希去重**：智能检测重复文档，只处理新增内容
- **三级缓存优化**：内存缓存 + 文件缓存 + 数据库缓存，提升重复查询性能

## 📁 项目结构

```
source/
├── document_loader.py    # 文档加载（8种格式）
├── vector_store.py       # 向量存储（增量更新）
├── rag_chain.py          # RAG 问答链
├── main.py               # 主程序入口
├── requirements.txt      # 依赖
└── README.md            # 项目文档
```

## 🚀 快速开始

### 环境要求

- **Python**: 3.10 或更高版本
- **Ollama**: 已安装并运行在本地

### 安装依赖

```bash
pip install -r requirements.txt
```

### 启动 Ollama 并下载模型

1. 启动 Ollama 服务：

```bash
ollama serve
```

2. 下载所需的模型：

```bash
# 下载嵌入模型
ollama pull qwen3-embedding:4b

# 下载 LLM 模型
ollama pull qwen2.5:7b
```

### 运行程序

```bash
python main.py
```

程序将自动执行以下步骤：
1. 加载 `data/` 目录下的所有文档
2. 创建或更新向量存储（自动去重）
3. 启动交互式问答模式

## 💡 使用示例

### 处理文档

将文档放入 `source/data/` 目录，支持以下格式：

- `.txt` - 纯文本文件
- `.pdf` - PDF 文档
- `.md` - Markdown 文件
- `.docx` - Word 文档
- `.html`, `.htm` - HTML 文件
- `.json` - JSON 文件
- `.csv` - CSV 文件

运行程序时会自动检测新增或修改的文档，并只处理变化的部分。

### 问答检索

程序启动后会进入交互式问答模式：

```
==================================================
🤖 RAG 问答系统已启动
==================================================
命令:
  - 输入问题获取回答
  - 输入 'history' 查看对话历史
  - 输入 'clear' 清除对话历史
  - 输入 'quit' 或 'exit' 退出
==================================================

👤 你: 什么是机器学习？

🤖 AI: 根据文档内容，机器学习是...

👤 你: quit
👋 再见！
```

## 🛠️ 技术栈

- **LangChain 1.x**: 核心框架（langchain-core 1.2.16）
- **Ollama**: 本地大模型运行环境
  - 嵌入模型: `qwen3-embedding:4b`
  - LLM 模型: `qwen2.5:7b`
- **ChromaDB**: 向量数据库存储
- **其他依赖**:
  - langchain-chroma: ChromaDB 集成
  - langchain-ollama: Ollama 集成
  - pypdf: PDF 文档处理
  - python-docx: Word 文档处理
  - beautifulsoup4: HTML 解析
  - markdown: Markdown 处理

## 📝 版本历史

### v1.0.0 (2026-03-08)

- 初始版本发布
- 完整的 RAG 流程实现
- 支持 8 种文档格式
- Ollama 本地模型集成
- 增量更新和哈希去重
- 三级缓存优化

---

## 📚 模块详细说明

### document_loader.py - 文档加载器

负责加载和分割各种格式的文档：

- **支持格式**: TXT, PDF, Markdown, Word, HTML, JSON, CSV, 文本字符串
- **文本分割**: 使用 `RecursiveCharacterTextSplitter`
- **可配置参数**:
  - `chunk_size`: 每个文本块的大小（默认 500 字符）
  - `chunk_overlap`: 块之间的重叠（默认 50 字符）

```python
from document_loader import DocumentProcessor

processor = DocumentProcessor(chunk_size=500, chunk_overlap=50)
documents = processor.process("data", is_directory=True)
```

### vector_store.py - 向量存储管理器

管理文档的向量化和存储，支持增量更新：

- **嵌入模型**: Ollama `qwen3-embedding:4b`
- **向量数据库**: ChromaDB
- **去重机制**: MD5 哈希去重
- **缓存策略**: 内存 + 文件 + 数据库三级缓存

```python
from vector_store import VectorStoreManager

manager = VectorStoreManager(
    embedding_model="qwen3-embedding:4b",
    base_url="http://localhost:11434"
)
manager.create_or_update_vector_store(documents)
```

### rag_chain.py - RAG 问答链

实现检索增强生成问答功能：

- **LLM 模型**: Ollama `qwen2.5:7b`
- **检索器**: 基于向量相似度搜索
- **对话支持**: 支持多轮对话，保留上下文

```python
from rag_chain import RAGChain

rag = RAGChain(
    vector_store=vector_store,
    model_name="qwen2.5:7b"
)
answer = rag.query("什么是深度学习？")
```

### main.py - 主程序入口

整合所有模块，提供完整的 RAG 工作流：

```bash
# 基本运行
python main.py

# 强制重建向量存储
python main.py --rebuild

# 指定数据目录
python main.py --data /path/to/documents
```

## ⚙️ 环境变量配置

创建 `.env` 文件来自定义配置：

```env
# Ollama 配置
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBEDDING_MODEL=qwen3-embedding:4b
OLLAMA_LLM_MODEL=qwen2.5:7b

# 向量存储配置
VECTOR_STORE_PATH=chroma_db
CACHE_FILE=.hash_cache.json
```

## 🤝 贡献指南

欢迎提交 Issue 和 Pull Request 来改进项目！

## 📄 许可证

MIT License
