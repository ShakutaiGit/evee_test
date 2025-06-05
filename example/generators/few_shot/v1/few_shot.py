"""
few shot question answering with context generator
"""

from pathlib import Path
from typing import Any, Dict
from llama_index.llms.azure_openai import AzureOpenAI
from model_evaluation_framework import BaseGenerator
from prompt_template.prompt_loader import load_chat_prompt

class FewShotQuestionWithContextAnswerGenerator(BaseGenerator):
    """Class to generate answer for evaluation using few shots."""

    def generate(
        self, input: Dict[str, Any], connections_registry: Dict[str, Any], **kwargs
    ) -> Dict[str, Any]:
        try:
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

            template_path = (Path(__file__).parent /(kwargs.get("prompt") + ".prompty")).resolve()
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
        except Exception as e:
            error_msg = "Failed to generate answer"
            self.logger.exception(error_msg)
            raise ValueError(error_msg)
