"""
Baseline question answering with context
"""

import os
from pathlib import Path
from typing import Any, Dict

import mlflow

from llama_index.llms.azure_openai import AzureOpenAI
from model_evaluation_framework.base_model import model
from prompt_template.prompt_loader import load_chat_prompt

from openai import RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    wait_exponential,
)


@model()
class BaseLineQuestionWithContextAnswerGenerator:
    """Class to generate baseline answer for evaluation."""

    def __init__(self, connections_registry: Dict[str, Any], prompt, chat_connection, temperature, max_tokens):
        if os.getenv("TRACING_ENABLED", "false").lower() == "true":
            mlflow.llama_index.autolog()
        
        self.prompt = prompt
        chat_connection = connections_registry[chat_connection]

        self.llm = AzureOpenAI(
            model=chat_connection.deployment,
            deployment_name=chat_connection.name,
            api_key=chat_connection.api_key,
            azure_endpoint=chat_connection.endpoint,
            api_version=chat_connection.api_version,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    @retry(
        retry=retry_if_exception_type(RateLimitError),
        wait=wait_exponential(multiplier=1, max=300),
        reraise=True,
    )
    def infer(self, input: Dict[str, Any]) -> Dict[str, Any]:
        template_path = (Path(__file__).parent /(self.prompt + ".j2")).resolve()
        inputs = {
            "context": input.get("context"),
            "question": input.get("question")
        }

        prompt = load_chat_prompt(template_path, inputs)
        response = self.llm.chat(prompt)

        return {
            "answer": response.message.content,
            "token_usage": {
                "prompt_tokens": response.raw.usage.prompt_tokens,
                "completion_tokens": response.raw.usage.completion_tokens,
                "total_tokens": response.raw.usage.total_tokens,
            }
        }
