"""
文档向量化并插入 Milvus
将文档目录中的文件向量化后存储到 Milvus 向量数据库
"""
import os
from dotenv import load_dotenv
from pymilvus import MilvusClient
from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

# 抑制 gRPC 警告信息
os.environ['GRPC_VERBOSITY'] = 'ERROR'
os.environ['GLOG_minloglevel'] = '2'

# 加载环境变量
load_dotenv(override=True)

# --- 配置区（从环境变量读取） ---
DOC_PATH = os.getenv("DOC_PATH", "data/sample_docs")  # 文档目录（相对路径）
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "enterprise_knowledge")
MILVUS_URI = os.getenv("MILVUS_URI", "http://127.0.0.1:19530")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")

# 1. 初始化本地 Embedding 模型
print("正在加载 Embedding 模型...")
model = SentenceTransformer(EMBEDDING_MODEL)
DIMENSION = model.get_sentence_embedding_dimension()
print(f"模型加载完成，向量维度: {DIMENSION}")

# 2. 连接 Milvus
client = MilvusClient(MILVUS_URI)

# 3. 如果集合不存在则创建
if not client.has_collection(COLLECTION_NAME):
    client.create_collection(
        collection_name=COLLECTION_NAME,
        dimension=DIMENSION,
        auto_id=True
    )
    print(f"✓ 创建集合: {COLLECTION_NAME}")
else:
    print(f"✓ 集合已存在: {COLLECTION_NAME}")

# --- 核心处理逻辑 ---
def ingest_docs():
    """文档插入主流程"""
    # 获取绝对路径
    abs_doc_path = os.path.abspath(DOC_PATH)
    if not os.path.exists(abs_doc_path):
        print(f"✗ 错误: 文档目录不存在: {abs_doc_path}")
        return
    
    # A. 加载文件夹中所有文档
    print(f"\n正在读取文件夹: {abs_doc_path}")
    loader = DirectoryLoader(abs_doc_path, glob="**/*.*", loader_cls=UnstructuredFileLoader)
    docs = loader.load()
    print(f"✓ 成功加载 {len(docs)} 个文档")

    # B. 文档切片
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(docs)
    print(f"✓ 切片完成，共生成 {len(chunks)} 个片段")

    # C. 向量化并批量上传
    batch_data = []
    total = len(chunks)

    for i, chunk in enumerate(chunks):
        # 将文本转化为向量
        vector = model.encode(chunk.page_content).tolist()

        # 构建存储条目
        batch_data.append({
            "vector": vector,
            "text": chunk.page_content,
            "source": chunk.metadata.get("source", "unknown")
        })

        # 每 100 条批量写入
        if len(batch_data) >= 100:
            client.insert(collection_name=COLLECTION_NAME, data=batch_data)
            batch_data = []
            print(f"进度: {i+1}/{total}")

    # 插入剩余数据
    if batch_data:
        client.insert(collection_name=COLLECTION_NAME, data=batch_data)

    print(f"\n✓ 所有文档已成功存入 Milvus！")
    print(f"  集合名称: {COLLECTION_NAME}")
    print(f"  文档数量: {len(chunks)} 个片段")

if __name__ == "__main__":
    ingest_docs()
