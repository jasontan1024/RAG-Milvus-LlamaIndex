"""
RAG 问答系统 - 查询模块
从 Milvus 向量数据库检索并生成回答
支持多种 LLM 提供商：OpenAI、通义千问、Ollama 等
"""
import os
import asyncio
# 抑制 gRPC 警告信息
os.environ['GRPC_VERBOSITY'] = 'ERROR'
os.environ['GLOG_minloglevel'] = '2'

from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex, Settings, StorageContext
from llama_index.vector_stores.milvus import MilvusVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# 加载环境变量
load_dotenv(override=True)

# --- 配置区（从环境变量读取） ---
MILVUS_URI = os.getenv("MILVUS_URI", "http://127.0.0.1:19530")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "enterprise_knowledge")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "512"))

# LLM 配置
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()  # openai, qwen, ollama
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-3.5-turbo")
LLM_API_KEY = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
LLM_API_BASE = os.getenv("LLM_API_BASE")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))


def setup_llm():
    """根据配置设置 LLM"""
    llm = None
    
    if LLM_PROVIDER == "openai":
        # OpenAI 官方 API
        from llama_index.llms.openai import OpenAI
        llm = OpenAI(
            model=LLM_MODEL,
            api_key=LLM_API_KEY,
            api_base=LLM_API_BASE,  # None 则使用默认 OpenAI API
            temperature=LLM_TEMPERATURE,
        )
        print(f"  ✓ LLM Provider: OpenAI")
        print(f"  ✓ Model: {LLM_MODEL}")
        
    elif LLM_PROVIDER == "qwen":
        # 通义千问（OpenAI 兼容 API）
        from llama_index.llms.openai import OpenAI
        
        class CustomOpenAI(OpenAI):
            @property
            def metadata(self):
                from dataclasses import dataclass
                
                @dataclass
                class LLMMetadata:
                    context_window: int = 8192
                    tokenizer: str = 'cl100k_base'
                    model: str = LLM_MODEL
                    num_output: int = -1
                    is_chat_model: bool = True
                    is_function_calling_model: bool = False
                
                return LLMMetadata()
        
        llm = CustomOpenAI(
            model=LLM_MODEL,
            api_key=LLM_API_KEY,
            api_base=LLM_API_BASE or "https://dashscope.aliyuncs.com/compatible-mode/v1",
            temperature=LLM_TEMPERATURE,
        )
        print(f"  ✓ LLM Provider: 通义千问 (Qwen)")
        print(f"  ✓ Model: {LLM_MODEL}")
        
    elif LLM_PROVIDER == "ollama":
        # Ollama 本地模型
        try:
            from llama_index.llms.ollama import Ollama
            llm = Ollama(
                model=LLM_MODEL,
                base_url=LLM_API_BASE or "http://localhost:11434",
                temperature=LLM_TEMPERATURE,
            )
            print(f"  ✓ LLM Provider: Ollama")
            print(f"  ✓ Model: {LLM_MODEL}")
        except ImportError:
            print("  ✗ 错误: 未安装 llama-index-llms-ollama")
            print("  请运行: pip install llama-index-llms-ollama")
            raise
            
    else:
        # 其他 OpenAI 兼容 API
        from llama_index.llms.openai import OpenAI
        llm = OpenAI(
            model=LLM_MODEL,
            api_key=LLM_API_KEY,
            api_base=LLM_API_BASE,
            temperature=LLM_TEMPERATURE,
        )
        print(f"  ✓ LLM Provider: {LLM_PROVIDER} (OpenAI Compatible)")
        print(f"  ✓ Model: {LLM_MODEL}")
    
    return llm


def setup_models():
    """配置 LLM 和 Embedding 模型"""
    print("\n[1/2] 配置模型...")
    
    # 配置 Embedding 模型（本地）
    Settings.embed_model = HuggingFaceEmbedding(
        model_name=EMBEDDING_MODEL,
        cache_folder="./models"
    )
    print(f"  ✓ Embedding: {EMBEDDING_MODEL}")
    
    # 配置 LLM
    llm = setup_llm()
    Settings.llm = llm


def load_index():
    """从 Milvus 加载向量索引"""
    print("\n[2/2] 加载向量索引...")
    
    vector_store = MilvusVectorStore(
        uri=MILVUS_URI,
        collection_name=COLLECTION_NAME,
        dim=EMBEDDING_DIM,
        overwrite=False,
        embedding_field="vector",
        text_key="text",
        scalar_field_names=["source"],
        output_fields=["source"]
    )
    
    print(f"  ✓ Milvus URI: {MILVUS_URI}")
    print(f"  ✓ Collection: {COLLECTION_NAME}")
    
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    index = VectorStoreIndex.from_vector_store(
        vector_store=vector_store,
        storage_context=storage_context
    )
    
    print("  ✓ 索引加载完成")
    return index


async def main():
    """主函数"""
    print("=" * 70)
    print("RAG 问答系统 - LlamaIndex + Milvus + LLM")
    print("=" * 70)
    
    # 1. 配置模型
    setup_models()
    
    # 2. 加载索引
    index = load_index()
    
    # 3. 创建查询引擎
    query_engine = index.as_query_engine(
        similarity_top_k=3,
        response_mode="compact"
    )
    print("\n查询引擎已就绪")
    
    # 4. 示例查询
    print("\n" + "=" * 70)
    print("开始查询示例")
    print("=" * 70)
    
    queries = [
        "郭靖的师傅是谁？",
        "张无忌练成了哪些武功？"
    ]
    
    for i, query in enumerate(queries, 1):
        print(f"\n问题 {i}: {query}")
        print("-" * 70)
        
        response = query_engine.query(query)
        print(f"回答:\n{response}\n")
        
        # 显示来源文档
        if hasattr(response, 'source_nodes') and response.source_nodes:
            print("来源文档:")
            for j, node in enumerate(response.source_nodes, 1):
                filename = (
                    node.metadata.get('file_name') or
                    node.metadata.get('source') or
                    node.metadata.get('file_path') or
                    'unknown'
                )
                if filename and filename != 'unknown' and '/' in filename:
                    filename = filename.split('/')[-1]
                score = node.score if hasattr(node, 'score') else 'N/A'
                print(f"  {j}. {filename} (相似度: {score:.4f})")
    
    print("\n" + "=" * 70)
    print("提示: 使用 python main.py 进行查询")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
