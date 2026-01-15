# LlamaIndex RAG 本地项目

使用 LlamaIndex + Ollama 构建的本地 RAG（检索增强生成）系统，完全免费，无需 API。

## 功能特点

- ✅ **完全本地**：使用 Ollama (qwen2.5:7b) + 本地 Embedding
- ✅ **索引持久化**：自动保存向量索引，启动快 7.7 倍
- ✅ **向量检索与问答**
- ✅ **来源追溯**
- ✅ **交互式查询**
- ✅ **中文优化**
- ✅ **零成本**：完全免费，无需任何 API

## 项目结构

```
Lrag/
├── local_rag.py          # 主程序
├── README.md             # 使用文档
├── requirements.txt      # Python 依赖
└── data/
    └── sample_docs/      # 示例文档（16 部金庸小说）
```

## 快速开始

### 1. 安装 Ollama 和模型

```bash
# 下载并安装 Ollama
# macOS/Linux: https://ollama.com/download
# Windows: https://ollama.com/download/windows

# 安装 qwen2.5:7b 模型
ollama pull qwen2.5:7b
```

### 2. 安装 Python 依赖

```bash
# 创建虚拟环境（推荐）
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 3. 运行程序

```bash
python local_rag.py
```

### 运行说明

**首次运行**（约 4-5 分钟）：
- 下载 embedding 模型（约 100MB，仅一次）
- 创建向量索引（处理 16 个文档）
- 自动保存索引到 `./storage` 目录

**后续运行**（约 30 秒）：
- 自动加载已保存的索引
- 无需重新计算，启动快 **7.7 倍**

## 配置说明

当前配置（适合 16G 内存的 Mac）：
- **LLM**: qwen2.5:7b（本地 Ollama）
- **Embedding**: bge-small-zh-v1.5（512维）
- **索引大小**: 约 260 MB
- **检索数量**: Top-3 相关文档

## 使用示例

### 基本问答

程序启动后会自动运行示例查询：

```
问题 1: 郭靖的师父是谁？
----------------------------------------------------------------------
回答:
郭靖的师父是江南七怪，后来又拜洪七公为师学习降龙十八掌...

来源文档:
  1. 射雕英雄传.txt (相似度: 0.6846)
  2. 射雕英雄传.txt (相似度: 0.6025)
```

### 交互式查询

```
您的问题: 张无忌练成了哪些武功？

思考中...

回答:
张无忌练成了九阳神功、乾坤大挪移、太极拳等武功...
```

### 特殊命令

在交互模式中输入：

- `rebuild` - 重新构建索引（文档更新后使用）
- `stats` - 查看索引统计信息（大小、文件数量）
- `quit` / `exit` - 退出程序

## 性能数据

| 操作 | 不保存索引 | 持久化索引 | 提升 |
|------|----------|----------|------|
| 启动时间 | ~263 秒 | ~34 秒 | **7.7x** |
| 查询响应 | ~24 秒 | ~12 秒 | 2x |
| 磁盘占用 | 0 MB | 260 MB | 可接受 |

## 示例文档

项目使用 16 部金庸武侠小说作为示例：

- 书剑恩仇录、飞狐外传、雪山飞狐
- 射雕英雄传、神雕侠侣、倚天屠龙记
- 天龙八部、笑傲江湖、鹿鼎记
- 侠客行、连城诀、白马啸西风
- 碧血剑、鸳鸯刀、越女剑、三十三剑客图

**添加自己的文档**：
- 将文本文件放入 `data/sample_docs/` 目录
- 在交互模式输入 `rebuild` 重建索引

## 配置调优

### 修改检索参数

编辑 `local_rag.py` 第 109-112 行：

```python
query_engine = index.as_query_engine(
    similarity_top_k=3,      # 检索的相关文档数量（1-10）
    response_mode="compact"  # 响应模式
)
```

### 更换 LLM 模型

根据您的内存选择：

```python
# 轻量版（8G 内存）
Settings.llm = Ollama(model="qwen2.5:1.5b")
# 安装: ollama pull qwen2.5:1.5b

# 标准版（16G 内存）- 当前配置
Settings.llm = Ollama(model="qwen2.5:7b")

# 高性能版（32G+ 内存）
Settings.llm = Ollama(model="qwen2.5:14b")
# 安装: ollama pull qwen2.5:14b
```

### 更换 Embedding 模型

```python
# 小型（推荐）- 当前配置
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-zh-v1.5"  # 512维
)

# 大型（更准确但更慢）
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-large-zh-v1.5"  # 1024维
)
```

**注意**：更换 Embedding 模型后需要运行 `rebuild` 重建索引。

## 常见问题

### Q: 何时需要重建索引？

A: 只在以下情况需要：
- ✓ 添加/删除/修改了文档
- ✓ 更换了 embedding 模型
- ✓ 调整了分块参数

日常使用无需重建，程序会自动加载已保存的索引。

### Q: 支持哪些文档格式？

A: 默认支持 `.txt` 和 `.md` 文件。

如需支持 PDF、Word 等格式：
```bash
pip install llama-index-readers-file[pdf,docx]
```

### Q: 如何提高检索准确性？

A: 优化优先级（由高到低）：

1. **文档分块策略** - 影响最大
   - 调整 chunk_size（默认 1024）
   - 调整 chunk_overlap（默认 20）

2. **检索参数** - 影响较大
   - 增加 `similarity_top_k`（检索更多文档）

3. **LLM 模型** - 影响较大
   - 升级到更大的模型（7b → 14b）

4. **Embedding 模型** - 影响中等
   - 升级到 large 版本（small → large）

### Q: 内存不足怎么办？

A: 使用更小的模型：

```bash
# 安装 1.5B 版本（仅需 ~1GB 内存）
ollama pull qwen2.5:1.5b
```

然后修改代码第 30 行：
```python
Settings.llm = Ollama(model="qwen2.5:1.5b")
```

### Q: 如何查看索引信息？

A: 在交互模式输入 `stats`：

```
索引统计信息:
  索引目录: ./storage
  索引大小: 260.47 MB
  文件数量: 5
```

## 技术架构

```
用户问题
    ↓
[Embedding] → 向量化查询
    ↓
[检索] → 从持久化索引中搜索
    ↓
[Top-K] → 返回最相关的 3 个文档片段
    ↓
[组合] → 构建提示词（问题 + 上下文）
    ↓
[LLM] → 本地 qwen2.5:7b 生成回答
    ↓
答案 + 来源追溯
```

## 依赖说明

主要依赖：
- `llama-index` - RAG 框架
- `llama-index-llms-ollama` - Ollama 集成
- `llama-index-embeddings-huggingface` - HuggingFace Embedding
- `sentence-transformers` - Transformer 模型
- `torch` - PyTorch（Embedding 依赖）

完整依赖见 `requirements.txt`。

## 许可证

MIT License

## 参考资料

- [LlamaIndex 文档](https://docs.llamaindex.ai/)
- [Ollama 官网](https://ollama.com/)
- [Qwen 模型介绍](https://github.com/QwenLM/Qwen)
