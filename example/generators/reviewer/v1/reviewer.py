import json
from typing import Any, Dict
import prompty
import prompty.azure
from model_evaluation_framework import BaseGenerator


class QuestionWithContextAnswerUsingReviewer(BaseGenerator):
    """
    This generator uses a reviewer to evaluate the generated answer based on giver context, provide feedback and improve until answered correctly.
    """

    def generate(
        self, input: Dict[str, Any], connections_registry: Dict[str, Any], **kwargs
    ) -> Dict[str, Any]:
        chat_connection = connections_registry[kwargs.get("chat_connection")]

        try:
            # copy input dict to avoid modifying the original input
            model_input = input.copy()
            model_input["previous_answer"] = ""

            connection_config = {
                "type": chat_connection.connection_type,
                "api_version": chat_connection.api_version,
                "azure_endpoint": chat_connection.endpoint,
                "azure_deployment": chat_connection.deployment,
                "api_key": chat_connection.api_key,
            }

            max_attempts = kwargs.get("max_attempts", 3)
            temperature = kwargs.get("temperature", 1)
            max_tokens = kwargs.get("max_tokens", 4000)

            # Initial answer generation
            self.logger.debug(f"--- Initial answer generation ---")
            generated_answer = prompty.execute("answerer.prompty", configuration=connection_config, parameters={"temperature": temperature,"max_tokens": max_tokens}, inputs=model_input).strip()
            
            # Review in a loop
            for attempt in range(1, max_attempts + 1):
                self.logger.debug(f"--- Review attempt #{attempt} ---")
                model_input["previous_answer"] = generated_answer
                review_response = prompty.execute("reviewer.prompty", configuration=connection_config, parameters={"temperature": temperature, "max_tokens": max_tokens}, inputs=model_input).strip()

                # parse JSON
                try:
                    review_response_json = json.loads(review_response)
                    approved = bool(review_response_json.get("approved", False))
                    reasoning = review_response_json.get("reasoning", "").strip()
                except Exception as e:
                    self.logger.exception("Failed to parse review json")
                    approved = False
                    reasoning = "Invalid JSON from reviewer."

                self.logger.debug(f"Review verdict: approved={approved}, reasoning={reasoning}")

                if approved:
                    self.logger.debug(f"--- Review approved ---")
                    return {
                        "answer": generated_answer,
                        "reviewer_attempts": attempt,
                        "reviewer_reasoning": reasoning,
                    }

                # retry with feedback
                self.logger.debug(f"--- Review not approved, retrying with feedback ---")

                model_input["previous_answer"] = generated_answer
                model_input["answer"] = ""
                model_input["reviewer_feedback"] = reasoning

                generated_answer = prompty.execute("answerer.prompty", configuration=connection_config, parameters={"temperature": temperature, "max_tokens": max_tokens}, inputs=model_input).strip()

            # max attempts reached
            self.logger.debug("Max review attempts reached; returning last draft with note.")
            return {
                "answer": generated_answer,
                "reviewer_attempts": attempt,
                "reviewer_reasoning": reasoning,
            }
            
        except Exception as e:
            error_msg = f"Failed to generate an answer: {str(e)}"
            self.logger.exception(error_msg)
            raise ValueError(error_msg)
