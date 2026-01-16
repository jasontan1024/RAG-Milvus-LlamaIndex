# RAG 问答系统

基于 LlamaIndex + Milvus 的检索增强生成（RAG）问答系统，支持多种 LLM 提供商。

## 项目结构

```
Lrag/
├── data/
│   └── sample_docs/          # 文档目录（放入你的文档文件）
├── models/                   # Embedding 模型缓存（自动下载）
├── docker-compose.yml        # Milvus 数据库配置
├── insert.py                 # 数据插入脚本（步骤2）
├── main.py                   # 查询脚本（步骤3）
├── requirements.txt          # Python 依赖
└── README.md
```

## 快速开始

### 步骤 1: 安装数据库

使用 Docker Compose 启动 Milvus 向量数据库：

```bash
docker-compose up -d
```

等待所有服务启动完成（约 30 秒），验证服务状态：

```bash
docker ps
```

应该看到 4 个容器运行：
- `milvus-etcd`
- `milvus-minio`
- `milvus-standalone`
- `milvus-attu`（可选，Web 管理界面：http://localhost:8000）

### 步骤 2: 安装 Python 依赖

```bash
# 创建虚拟环境（如果还没有）
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 步骤 3: 配置环境变量

复制配置模板并编辑：

```bash
cp .env.example .env
```

编辑 `.env` 文件，配置以下参数。根据你选择的 LLM 提供商，配置会有所不同：

**基础配置：**
```bash
# Milvus 数据库配置
MILVUS_URI=http://127.0.0.1:19530
COLLECTION_NAME=enterprise_knowledge

# Embedding 模型配置
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
EMBEDDING_DIM=512

# LLM 提供商（openai, qwen, ollama）
LLM_PROVIDER=openai
```

**根据 LLM_PROVIDER 选择配置：**

1. **OpenAI（默认）**
```bash
LLM_PROVIDER=openai
LLM_MODEL=gpt-3.5-turbo
LLM_API_KEY=sk-your-openai-key
LLM_API_BASE=  # 留空使用官方 API
```

2. **通义千问（Qwen）**
```bash
LLM_PROVIDER=qwen
LLM_MODEL=qwen-plus
LLM_API_KEY=your-qwen-api-key
LLM_API_BASE=https://dashscope.aliyuncs.com/compatible-mode/v1
```

3. **Ollama（本地模型）**
```bash
LLM_PROVIDER=ollama
LLM_MODEL=llama2  # 或其他本地模型
LLM_API_BASE=http://localhost:11434  # Ollama 服务地址
# LLM_API_KEY 不需要
```

### 步骤 4: 插入数据

将文档放入 `data/sample_docs/` 目录，然后运行：

```bash
python insert.py
```

**功能说明：**
- 自动加载 `data/sample_docs/` 目录下的所有文档
- 使用 `BAAI/bge-small-zh-v1.5` 模型进行向量化
- 将向量数据存储到 Milvus 数据库

**输出示例：**
```
正在加载 Embedding 模型...
模型加载完成，向量维度: 512
✓ 集合已存在: enterprise_knowledge

正在读取文件夹: /path/to/data/sample_docs
✓ 成功加载 16 个文档
✓ 切片完成，共生成 1234 个片段
进度: 100/1234
进度: 200/1234
...
✓ 所有文档已成功存入 Milvus！
  集合名称: enterprise_knowledge
  文档数量: 1234 个片段
```

### 步骤 5: 查询数据

运行查询脚本：

```bash
python main.py
```

**功能说明：**
- 从 Milvus 加载已存储的向量索引
- 使用通义千问 LLM 生成回答
- 显示回答和来源文档

**输出示例：**
```
======================================================================
RAG 问答系统 - LlamaIndex + Milvus + LLM
======================================================================

[1/2] 配置模型...
  ✓ Embedding: BAAI/bge-small-zh-v1.5
  ✓ LLM: qwen-plus

[2/2] 加载向量索引...
  ✓ Milvus URI: http://127.0.0.1:19530
  ✓ Collection: enterprise_knowledge
  ✓ 索引加载完成

查询引擎已就绪

======================================================================
开始查询示例
======================================================================

问题 1: 郭靖的师傅是谁？
----------------------------------------------------------------------
回答:
郭靖的师傅是江南七怪。

来源文档:
  1. 射雕英雄传.txt (相似度: 0.6393)
  2. 射雕英雄传.txt (相似度: 0.6379)
  3. 射雕英雄传.txt (相似度: 0.6205)
```

## 工作流程

```
1. 安装数据库 (docker-compose up -d)
   ↓
2. 插入数据 (python insert.py)
   ↓
3. 查询数据 (python main.py)
```

## 配置说明

所有配置都在 `.env` 文件中，主要配置项：

| 配置项 | 说明 | 默认值 |
|--------|------|--------|
| `MILVUS_URI` | Milvus 服务地址 | `http://127.0.0.1:19530` |
| `COLLECTION_NAME` | Milvus 集合名称 | `enterprise_knowledge` |
| `EMBEDDING_MODEL` | Embedding 模型 | `BAAI/bge-small-zh-v1.5` |
| `EMBEDDING_DIM` | 向量维度 | `512` |
| `LLM_PROVIDER` | LLM 提供商 | `openai` |
| `LLM_MODEL` | LLM 模型名称 | `gpt-3.5-turbo` |
| `LLM_API_KEY` | API 密钥 | 必填（Ollama 除外） |
| `LLM_API_BASE` | API 地址 | 留空使用默认 |
| `LLM_TEMPERATURE` | 温度参数 | `0.1` |
| `DOC_PATH` | 文档目录（仅 insert.py） | `data/sample_docs` |

### LLM 提供商说明

#### 1. OpenAI
- **LLM_PROVIDER**: `openai`
- **LLM_MODEL**: `gpt-3.5-turbo`, `gpt-4`, `gpt-4-turbo` 等
- **LLM_API_KEY**: 从 [OpenAI Platform](https://platform.openai.com/api-keys) 获取
- **LLM_API_BASE**: 留空使用官方 API

#### 2. 通义千问（Qwen）
- **LLM_PROVIDER**: `qwen`
- **LLM_MODEL**: `qwen-plus`, `qwen-turbo`, `qwen-max` 等
- **LLM_API_KEY**: 从 [阿里云 DashScope](https://dashscope.console.aliyun.com/) 获取
- **LLM_API_BASE**: `https://dashscope.aliyuncs.com/compatible-mode/v1`

#### 3. Ollama（本地模型）
- **LLM_PROVIDER**: `ollama`
- **LLM_MODEL**: `llama2`, `mistral`, `qwen2.5` 等（需要先通过 Ollama 下载）
- **LLM_API_BASE**: `http://localhost:11434`（Ollama 默认地址）
- **安装**: `pip install llama-index-llms-ollama`
- **使用前**: 确保 Ollama 服务已启动，并下载了对应模型

#### 4. 其他 OpenAI 兼容 API
- **LLM_PROVIDER**: 任意值（如 `custom`）
- **LLM_MODEL**: 模型名称
- **LLM_API_KEY**: API 密钥
- **LLM_API_BASE**: API 地址

修改配置后，重新运行脚本即可生效。

## 常见问题

### Q1: 如何重新插入数据？

直接运行 `python insert.py`，脚本会自动处理已存在的集合。

### Q2: 如何清空数据库？

```bash
# 停止并删除容器
docker-compose down -v

# 重新启动
docker-compose up -d
```

### Q3: 如何添加新文档？

1. 将新文档放入 `data/sample_docs/` 目录
2. 运行 `python insert.py` 重新插入所有文档

### Q4: API 调用失败？

检查：
1. `.env` 文件中的 API Key 是否正确
2. `LLM_PROVIDER` 配置是否正确
3. 网络连接是否正常
4. 对于 Ollama，确保服务已启动：`ollama serve`

### Q6: 如何使用 Ollama 本地模型？

1. 安装 Ollama：访问 [ollama.ai](https://ollama.ai) 下载
2. 启动 Ollama 服务：`ollama serve`
3. 下载模型：`ollama pull llama2`（或其他模型）
4. 安装依赖：`pip install llama-index-llms-ollama`
5. 配置 `.env`：
   ```bash
   LLM_PROVIDER=ollama
   LLM_MODEL=llama2
   LLM_API_BASE=http://localhost:11434
   ```

### Q5: 如何修改查询问题？

编辑 `main.py` 中的 `queries` 列表：

```python
queries = [
    "你的问题1",
    "你的问题2"
]
```

## 技术栈

| 组件 | 技术 | 说明 |
|------|------|------|
| 向量数据库 | Milvus | 高性能向量存储和检索 |
| RAG 框架 | LlamaIndex | 简化 RAG 开发 |
| Embedding | bge-small-zh-v1.5 | 512维中文语义模型 |
| LLM | 通义千问 qwen-plus | 高质量中文生成 |
| 文档处理 | LangChain | 文档加载和切片 |

## 停止服务

```bash
docker-compose down
```

## 许可证

MIT License
