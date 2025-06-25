"""
few shot question answering with context
"""

from pathlib import Path
from typing import Any, Dict

from llama_index.llms.azure_openai import AzureOpenAI
from prompt_template.prompt_loader import load_chat_prompt

from model_evaluation_framework import BaseModel
from openai import RateLimitError
from tenacity import (
    retry,
    retry_if_exception_type,
    wait_exponential,
)

class FewShotQuestionWithContextAnswerGenerator(BaseModel):
    """Class to generate answer for evaluation using few shots."""
    @retry(
        retry=retry_if_exception_type(RateLimitError),
        wait=wait_exponential(multiplier=1, max=300),
        reraise=True,
    )
    def infer(
        self, input: Dict[str, Any], connections_registry: Dict[str, Any], **kwargs
    ) -> Dict[str, Any]:
        self.logger.debug("Generating answer for question with context")
        chat_connection = connections_registry[kwargs.get("chat_connection")]

        llm = AzureOpenAI(
            model=chat_connection.deployment,
            deployment_name=chat_connection.name,
            api_key=chat_connection.api_key,
            endpoint=chat_connection.endpoint,
            api_version=chat_connection.api_version,
            temperature=kwargs.get("temperature", 1),
            max_tokens=kwargs.get("max_tokens", 4000),
        )

        template_path = (Path(__file__).parent /(kwargs.get("prompt") + ".j2")).resolve()
        inputs = {
            "context": input.get("context"),
            "question": input.get("question")
        }

        prompt = load_chat_prompt(template_path, inputs)
        response = llm.chat(prompt)

        self.logger.debug("Answer generation completed successfully")
        return {
            "answer": response.message.content,
            "token_usage": {
                "prompt_tokens": response.raw.usage.prompt_tokens,
                "completion_tokens": response.raw.usage.completion_tokens,
                "total_tokens": response.raw.usage.total_tokens,
            }
        }
