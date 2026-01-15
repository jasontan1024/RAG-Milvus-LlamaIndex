from llama_index.core.base.llms.types import LLMMetadata
from llama_index.llms.openai import OpenAI

class QwenLLM(OpenAI):
    """通义千问 LLM 适配器 - 绕过模型名称验证"""
    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=128000,
            num_output=4000,
            is_chat_model=True,
            model_name=self.model,
        )