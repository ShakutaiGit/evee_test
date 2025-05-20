"""
few shot question answering with context generator
"""

from typing import Any, Dict
import prompty
import prompty.azure

from model_evaluation_framework import BaseGenerator


class FewShotQuestionWithContextAnswerGenerator(BaseGenerator):
    """Class to generate answer for evaluation using few shots."""

    def generate(
        self, input: Dict[str, Any], connections_registry: Dict[str, Any], **kwargs
    ) -> Dict[str, Any]:
        try:
            self.logger.debug("Generating answer for question with context")
            chat_connection = connections_registry[kwargs.get("chat_connection")]
            response = prompty.execute(
                kwargs.get("prompt_templates", "few_shot") + ".prompty",
                configuration={
                    "type": chat_connection.connection_type,
                    "api_version": chat_connection.api_version,
                    "azure_endpoint": chat_connection.endpoint,
                    "azure_deployment": chat_connection.deployment,
                    "api_key": chat_connection.api_key,
                },
                parameters={
                    "temperature": kwargs.get("temperature", 1),
                    "max_tokens": kwargs.get("max_tokens", 4000),
                },
                inputs=input,
            )
            self.logger.debug("Answer generation completed successfully")
            return {
                "answer": response,
            }
        except Exception as e:
            error_msg = f"Failed to generate answer: {str(e)}"
            self.logger.error(error_msg)
            raise ValueError(error_msg)
