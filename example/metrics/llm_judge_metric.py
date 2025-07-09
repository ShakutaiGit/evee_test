from typing import Any, Dict, List
from pathlib import Path
from prompt_template.prompt_loader import load_prompt
import numpy as np
from pydantic import BaseModel, Field
from llama_index.llms.azure_openai import AzureOpenAI
from llama_index.core.prompts import PromptTemplate

from model_evaluation_framework.base_metric import metric
from model_evaluation_framework.logger import setup_logger
import mlflow
import os


class ScoreOutput(BaseModel):
    score: float = Field(..., ge=0.0, le=1.0, description="A score between 0.0 and 1.0")
    explanation: str = Field(..., description="Explanation of the score given by the LLM judge")

@metric()
class LLMJudgeMetric:

    def __init__(self, connections_registry: Dict[str, Any], chat_connection: str, temperature: float):
        if os.getenv("TRACING_ENABLED", "false").lower() == "true":
            mlflow.llama_index.autolog()
        self.logger = setup_logger(self.__class__.__module__)
        chat_connection_obj = connections_registry[chat_connection]
        self.prompt_template_path = "llm_judge_prompt.j2"
        self.temperature = temperature
        self.llm = AzureOpenAI(
            model=chat_connection_obj.deployment,
            deployment_name=chat_connection_obj.name,
            api_key=chat_connection_obj.api_key,
            endpoint=chat_connection_obj.endpoint,
            api_version=chat_connection_obj.api_version,
            temperature=self.temperature,
        )

    def compute(self, ground_truth: str, response: str) -> Dict[str, Any]:
        try:
            input = {
                "ground_truth": ground_truth,
                "response": response,
            }
            prompt_path = Path(__file__).parent / self.prompt_template_path
            prompt = PromptTemplate(load_prompt(prompt_path, input))
            response_obj = self.llm.structured_predict(ScoreOutput, prompt)
            
            return {"score": response_obj.score, "explanation": response_obj.explanation}

        except Exception as e:
            self.logger.exception("Failed to compute llm judge score")
            raise

    def aggregate(self, scores: List[Dict[str, Any]]) -> Dict[str, float]:
        scores_array = np.fromiter((score["score"] for score in scores), dtype=float)
        
        return {
            "mean": float(np.mean(scores_array)),
        }
