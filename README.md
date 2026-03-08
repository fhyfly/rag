# RAG复习项目 v2.0（模块化版本）

基于 LangChain 的本地 RAG（检索增强生成）系统，支持多种文档格式，采用模块化架构设计。

## ✨ 新特性

- **模块化架构**：代码按功能划分为独立模块，易于维护和扩展
- **多格式支持**：PDF、DOCX、Markdown、TXT、CSV、JSON、HTML
- **智能缓存**：基于文件哈希的增量更新机制
- **对话模式**：支持多轮对话，保持上下文记忆
- **统一配置**：集中式配置管理，支持环境变量覆盖

## 🏗️ 架构设计

```
rag复习/
├── core/                    # 核心模块
│   ├── config.py           # 全局配置管理
│   └── utils.py            # 通用工具函数
│
├── document_loader/         # 文档加载模块
│   ├── base.py             # 文档加载器基类
│   ├── processor.py        # 文档处理器
│   ├── text_utils.py       # 文本处理工具
│   └── loaders/            # 各种格式加载器
│       ├── pdf_loader.py
│       ├── docx_loader.py
│       ├── markdown_loader.py
│       ├── text_loader.py
│       ├── csv_loader.py
│       ├── json_loader.py
│       └── html_loader.py
│
├── vector_store/            # 向量存储模块
│   ├── base.py             # 向量存储基类
│   ├── chroma_store.py     # ChromaDB 实现
│   ├── embeddings.py       # 嵌入模型管理
│   └── cache_manager.py    # 缓存管理
│
├── rag/                     # RAG 链模块
│   ├── base.py             # RAG 链基类
│   ├── chain.py            # 基础 RAG 链
│   ├── conversational.py   # 对话式 RAG
│   └── prompts.py          # 提示词模板
│
├── legacy/                  # 旧版代码（兼容）
├── data/                    # 示例文档
├── main.py                  # 主程序入口
├── requirements.txt         # 依赖列表
└── .env.example            # 环境变量示例
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 文件，根据需要修改配置
```

### 3. 启动 Ollama（本地模型）

```bash
# 拉取嵌入模型
ollama pull qwen3-embedding:4b

# 拉取 LLM 模型
ollama pull qwen2.5:3b
```

### 4. 运行程序

```bash
# 基础 RAG 问答
python main.py

# 对话模式（支持上下文）
python main.py --mode conversational
```

## 📁 添加文档

将文档放入项目任意位置，程序会自动识别支持的格式：

```bash
# 支持的格式
.pdf, .docx, .md, .txt, .csv, .json, .html
```

## ⚙️ 配置说明

通过环境变量或修改 `core/config.py` 进行配置：

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `OLLAMA_EMBEDDING_MODEL` | 嵌入模型 | qwen3-embedding:4b |
| `OLLAMA_LLM_MODEL` | LLM 模型 | qwen2.5:3b |
| `CHROMA_PERSIST_DIR` | 向量数据库目录 | chroma_db |
| `DOCUMENT_CHUNK_SIZE` | 文本分块大小 | 500 |
| `DOCUMENT_CHUNK_OVERLAP` | 分块重叠大小 | 50 |

## 📝 使用示例

### 基础问答

```python
from core.config import Config
from document_loader.processor import DocumentProcessor
from vector_store.chroma_store import ChromaStore
from rag.chain import RAGChain

# 加载配置
Config.load_from_env()

# 处理文档
processor = DocumentProcessor()
docs = processor.load_from_directory("./data")

# 创建向量存储
store = ChromaStore()
store.add_documents(docs)

# 执行 RAG
rag = RAGChain(store)
response = rag.run("什么是深度学习？")
print(response)
```

### 对话模式

```python
from rag.conversational import ConversationalRAG

conv_rag = ConversationalRAG(store)

# 第一轮
response1 = conv_rag.chat("什么是机器学习？")

# 第二轮（保持上下文）
response2 = conv_rag.chat("它和深度学习有什么关系？")
```

## 📚 模块说明

### core
- **config.py**: 集中管理所有配置，使用 dataclass 定义，支持环境变量覆盖
- **utils.py**: 日志、哈希计算等通用工具

### document_loader
- **base.py**: 定义文档加载器抽象接口
- **processor.py**: 统一文档处理入口，自动识别文件类型
- **loaders/**: 各类文档的具体加载实现

### vector_store
- **base.py**: 向量存储抽象接口
- **chroma_store.py**: 基于 ChromaDB 的实现
- **cache_manager.py**: 基于文件哈希的增量更新
- **embeddings.py**: 嵌入模型统一管理

### rag
- **base.py**: RAG 链抽象基类
- **chain.py**: 标准 RAG 实现
- **conversational.py**: 支持对话历史的 RAG
- **prompts.py**: 中文优化提示词模板

## 🔧 开发计划

- [x] 模块化重构
- [x] 多格式文档支持
- [x] 对话模式
- [ ] Web 界面
- [ ] API 服务
- [ ] 多向量数据库支持

## 📄 许可证

MIT License