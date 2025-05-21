from typing import Any, Dict, List
import numpy as np
from azure.ai.evaluation import F1ScoreEvaluator
from model_evaluation_framework.base_metric import metric
from model_evaluation_framework.logger import setup_logger


@metric()
class F1ScoreMetric:
    """F1 Score metric implementation using Azure AI evaluation."""

    def __init__(self, threshold: float):
        """Initialize F1 score metric.

        Args:
            rouge_type: The type of F1 Score to compute
        """
        self.logger = setup_logger(self.__class__.__module__)

        self.evaluator = F1ScoreEvaluator(threshold=threshold)

    def compute(self, response: str, ground_truth: str) -> Dict[str, Any]:
        """Compute F1 score for the given texts.

        Args:
            response: The generated text to evaluate
            ground_truth: The reference text to compare against

        Returns:
            Dictionary containing F1 scores
        """
        response = self.evaluator(response=response, ground_truth=ground_truth)
        return {
            "f1_score": response["f1_score"],
        }
        
    def aggregate(self, scores: List[Dict[str, Any]]) -> Dict[str, float]:
        scores_array = np.fromiter((score["f1_score"] for score in scores), dtype=float)
        
        return {
            "mean": float(np.mean(scores_array)),
        }
