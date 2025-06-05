import json
from pathlib import Path
from typing import Any, Dict, MutableMapping
from llama_index.llms.azure_openai import AzureOpenAI
from model_evaluation_framework import BaseGenerator
from prompt_template.prompt_loader import load_chat_prompt

class QuestionWithContextAnswerUsingReviewer(BaseGenerator):
    """
    This generator uses a reviewer to evaluate the generated answer based on giver context, provide feedback and improve until answered correctly.
    """

    def _update_token_usage(self, total_tokens: MutableMapping[str, int], response_tokens: Dict[str, int]) -> None:
        """Update total token usage from response."""
        for k, v in total_tokens.items():
            total_tokens[k] = response_tokens.to_dict().get(k, 0) + v

    def generate(
        self, input: Dict[str, Any], connections_registry: Dict[str, Any], **kwargs
    ) -> Dict[str, Any]:
        chat_connection = connections_registry[kwargs.get("chat_connection")]

        try:
            # copy input dict to avoid modifying the original input
            model_input = input.copy()
            model_input["previous_answer"] = ""

            total_tokens = {
                "completion_tokens": 0,
                "prompt_tokens": 0,
                "total_tokens": 0
            }

            llm = AzureOpenAI(
                model=chat_connection.deployment,
                deployment_name=chat_connection.name,
                api_key=chat_connection.api_key,
                endpoint=chat_connection.endpoint,
                api_version=chat_connection.api_version,
                temperature=kwargs.get("temperature", 1),
                max_tokens=kwargs.get("max_tokens", 4000),
            )

            answerer_prompty_path = (Path(__file__).parent / (kwargs.get("prompt_answerer") + ".prompty")).resolve()
            reviewer_prompty_path = (Path(__file__).parent / (kwargs.get("prompt_reviewer") + ".prompty")).resolve()

            max_attempts = kwargs.get("max_attempts", 3)

            # Initial answer generation
            self.logger.debug("--- Initial answer generation ---")
            prompt = load_chat_prompt(answerer_prompty_path, model_input)
            response = llm.chat(prompt)
            generated_answer = response.message.content
            self._update_token_usage(total_tokens, response.raw.usage)

            # Review in a loop
            for attempt in range(1, max_attempts + 1):
                self.logger.debug(f"--- Review attempt #{attempt} ---")
                model_input["previous_answer"] = generated_answer

                prompt = load_chat_prompt(reviewer_prompty_path, model_input)
                review_response = llm.chat(prompt, response_format={"type": "json_object"})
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

                prompt = load_chat_prompt(answerer_prompty_path, model_input)
                response = llm.chat(prompt)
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

        except Exception:
            self.logger.exception("Failed to generate an answer")
            raise
