"""
LlamaIndex RAG 示例 - 本地版本（支持索引持久化）
使用 Ollama (本地 Qwen) + HuggingFace Embedding
完全免费，无需 API
"""
from dotenv import load_dotenv
import os
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings,
    StorageContext,
    load_index_from_storage,
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding


def setup_models():
    """配置本地模型"""
    print("\n[1/5] 配置本地模型...")

    # 本地 Embedding 模型
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-small-zh-v1.5",
        cache_folder="./models"
    )

    # 本地 LLM

    # Settings.llm = Ollama(
    #     model="qwen2.5:7b",
    #     base_url="http://localhost:11434",
    #     temperature=0.1,
    #     request_timeout=120.0,
    # )
    # 远程API示例（注释掉即可）
    from qwen import QwenLLM
    load_dotenv(override=True)
    api_key = os.getenv("OPENAI_API_KEY")
    api_base = os.getenv("OPENAI_API_BASE", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    Settings.llm = QwenLLM(
        model="qwen-plus",
        temperature=0.1,
        api_key=api_key,
        api_base=api_base,
    )

    print("✓ 模型配置完成")
    print("  - LLM: qwen2.5:7b (本地)")
    print("  - Embedding: bge-small-zh-v1.5 (本地)")


def load_or_create_index(data_dir="data/sample_docs", persist_dir="./storage"):
    """加载或创建向量索引（带持久化）"""

    # 检查是否存在已保存的索引
    if os.path.exists(persist_dir):
        print(f"\n[2/5] 发现已保存的索引，正在加载...")
        print(f"  索引目录: {persist_dir}")

        try:
            storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
            index = load_index_from_storage(storage_context)
            print("✓ 索引加载成功（秒级完成，无需重新计算）")
            return index

        except Exception as e:
            print(f"✗ 索引加载失败: {e}")
            print("  将重新创建索引...")

    # 不存在索引，需要创建
    print("\n[2/5] 未发现索引，开始创建...")

    # 加载文档
    print("\n[3/5] 加载文档...")
    if not os.path.exists(data_dir):
        print(f"错误: 数据目录 '{data_dir}' 不存在")
        return None

    documents = SimpleDirectoryReader(data_dir).load_data()
    print(f"✓ 成功加载 {len(documents)} 个文档")

    total_chars = sum(len(doc.text) for doc in documents)
    print(f"  总字符数: {total_chars:,}")
    print(f"  预计索引时间: {total_chars // 10000} - {total_chars // 5000} 秒")

    # 创建索引
    print("\n[4/5] 创建向量索引...")
    print("  (首次运行会下载 embedding 模型，约 100MB)")
    print("  (这个过程可能需要几分钟，请耐心等待...)")

    index = VectorStoreIndex.from_documents(documents, show_progress=True)

    # 保存索引到磁盘
    print(f"\n保存索引到: {persist_dir}")
    index.storage_context.persist(persist_dir=persist_dir)
    print("✓ 索引已保存（下次启动将秒级加载）")

    return index


def main():
    print("=" * 70)
    print("LlamaIndex RAG 示例 - 本地模型（支持索引持久化）")
    print("=" * 70)

    # 1. 配置模型
    setup_models()

    # 2. 加载或创建索引
    persist_dir = "./storage"
    index = load_or_create_index(persist_dir=persist_dir)

    if index is None:
        print("\n错误: 无法创建索引")
        return

    # 3. 创建查询引擎
    print("\n[5/5] 创建查询引擎...")
    query_engine = index.as_query_engine(
        similarity_top_k=3,
        response_mode="compact"
    )
    print("✓ 查询引擎就绪")

    # 4. 示例查询
    print("\n" + "=" * 70)
    print("开始查询示例")
    print("=" * 70)

    queries = ["郭靖的师父是谁？", "张无忌练成了哪些武功？"]
    for i, query in enumerate(queries, 1):
        print(f"\n问题 {i}: {query}")
        print("-" * 70)
        response = query_engine.query(query)
        print(f"回答:\n{response}\n")

        if hasattr(response, 'source_nodes') and response.source_nodes:
            print("来源文档:")
            for j, node in enumerate(response.source_nodes, 1):
                filename = node.metadata.get('file_name', 'unknown')
                score = node.score if hasattr(node, 'score') else 'N/A'
                print(f"  {j}. {filename} (相似度: {score:.4f})")


if __name__ == "__main__":
    main()
