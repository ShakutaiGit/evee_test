"""
few shot question answering with context
"""

from pathlib import Path
from typing import Any, Dict
import os

import mlflow

from llama_index.llms.azure_openai import AzureOpenAI
from prompt_template.prompt_loader import load_chat_prompt

from model_evaluation_framework.base_model import model
from openai import RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    wait_exponential,
)

@model()
class FewShotQuestionWithContextAnswerGenerator:
    """Class to generate answer for evaluation using few shots."""
    
    def __init__(self, connections_registry: Dict[str, Any], chat_connection: str, prompt: str, temperature: float = 1, max_tokens: int = 4000):
        if os.getenv("TRACING_ENABLED", "false").lower() == "true":
            mlflow.llama_index.autolog()
        self.connections_registry = connections_registry
        chat_connection_obj = connections_registry[chat_connection]
        
        self.llm = AzureOpenAI(
            model=chat_connection_obj.deployment,
            deployment_name=chat_connection_obj.name,
            api_key=chat_connection_obj.api_key,
            azure_endpoint=chat_connection_obj.endpoint,
            api_version=chat_connection_obj.api_version,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        
        self.template_path = (Path(__file__).parent / (prompt + ".j2")).resolve()
    
    @retry(
        retry=retry_if_exception_type(RateLimitError),
        wait=wait_exponential(multiplier=1, max=300),
        reraise=True,
    )
    def infer(self, input: Dict[str, Any]) -> Dict[str, Any]:
        inputs = {
            "context": input.get("context"),
            "question": input.get("question")
        }

        prompt = load_chat_prompt(self.template_path, inputs)
        response = self.llm.chat(prompt)
        return {
            "answer": response.message.content,
            "token_usage": {
                "prompt_tokens": response.raw.usage.prompt_tokens,
                "completion_tokens": response.raw.usage.completion_tokens,
                "total_tokens": response.raw.usage.total_tokens,
            }
        }
