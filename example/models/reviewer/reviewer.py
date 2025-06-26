import json
from pathlib import Path
from typing import Any, Dict, MutableMapping

from llama_index.llms.azure_openai import AzureOpenAI
from openai import RateLimitError
from prompt_template.prompt_loader import load_chat_prompt
from tenacity import (
    retry,
    retry_if_exception_type,
    wait_exponential,
)

from model_evaluation_framework.base_model import model
from model_evaluation_framework.logger import setup_logger


@model()
class QuestionWithContextAnswerUsingReviewer:
    """
    This model uses a reviewer to evaluate the generated answer based on giver context, provide feedback and improve until answered correctly.
    """

    def __init__(self, connections_registry: Dict[str, Any],
                 chat_connection: str,
                 prompt_answerer: str,
                 prompt_reviewer: str,
                 temperature: float = 1,
                 max_tokens: int = 4000,
                 max_attempts: int = 3):
        self.connections_registry = connections_registry
        self.logger = setup_logger(self.__class__.__module__)
        chat_connection_obj = connections_registry[chat_connection]
        
        self.llm = AzureOpenAI(
            model=chat_connection_obj.deployment,
            deployment_name=chat_connection_obj.name,
            api_key=chat_connection_obj.api_key,
            endpoint=chat_connection_obj.endpoint,
            api_version=chat_connection_obj.api_version,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        
        self.answerer_prompt_path = (Path(__file__).parent / (prompt_answerer + ".j2")).resolve()
        self.reviewer_prompt_path = (Path(__file__).parent / (prompt_reviewer + ".j2")).resolve()
        self.max_attempts = max_attempts

    def _update_token_usage(self, total_tokens: MutableMapping[str, int], response_tokens: Dict[str, int]) -> None:
        """Update total token usage from response."""
        for k, v in total_tokens.items():
            total_tokens[k] = response_tokens.to_dict().get(k, 0) + v
            
    @retry(
        retry=retry_if_exception_type(RateLimitError),
        wait=wait_exponential(multiplier=1, max=300),
        reraise=True,
    )
    def infer(self, input: Dict[str, Any]) -> Dict[str, Any]:
        # copy input dict to avoid modifying the original input
        model_input = input.copy()
        model_input["previous_answer"] = ""

        total_tokens = {
            "completion_tokens": 0,
            "prompt_tokens": 0,
            "total_tokens": 0
        }

        # Initial answer generation
        prompt = load_chat_prompt(self.answerer_prompt_path, model_input)
        response = self.llm.chat(prompt)
        generated_answer = response.message.content
        self._update_token_usage(total_tokens, response.raw.usage)

        # Review in a loop
        for attempt in range(1, self.max_attempts + 1):
            model_input["previous_answer"] = generated_answer

            prompt = load_chat_prompt(self.reviewer_prompt_path, model_input)
            review_response = self.llm.chat(prompt, response_format={"type": "json_object"})
            self._update_token_usage(total_tokens, review_response.raw.usage)

            # parse JSON
            try:
                review_data = json.loads(review_response.message.content)
                approved = bool(review_data.get("approved", False))
                reasoning = review_data.get("reasoning", "")
            except Exception:
                self.logger.exception("Failed to parse review json")
                approved = False
                reasoning = "Invalid JSON from reviewer."

            self.logger.debug(f"Review verdict: approved={approved}, reasoning={reasoning}")

            if approved:
                self.logger.debug("--- Review approved ---")
                return {
                    "answer": generated_answer,
                    "reviewer_attempts": attempt,
                    "reviewer_reasoning": reasoning,
                    "token_usage": total_tokens,
                }

            # retry with feedback
            self.logger.debug("--- Review not approved, retrying with feedback ---")

            model_input["reviewer_feedback"] = reasoning

            prompt = load_chat_prompt(self.answerer_prompt_path, model_input)
            response = self.llm.chat(prompt)
            generated_answer = response.message.content
            self._update_token_usage(total_tokens, response.raw.usage)

        # max attempts reached
        self.logger.debug("Max review attempts reached; returning last draft with note.")
        return {
            "answer": generated_answer,
            "reviewer_attempts": attempt,
            "reviewer_reasoning": reasoning,
            "token_usage": total_tokens,
        }
