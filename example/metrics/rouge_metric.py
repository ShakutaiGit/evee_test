from typing import Any, Dict, List
import numpy as np
from azure.ai.evaluation import RougeScoreEvaluator, RougeType
from model_evaluation_framework.base_metric import metric
from model_evaluation_framework.logger import setup_logger


@metric()
class RougeMetric:
    """ROUGE metric implementation using Azure AI evaluation."""

    def __init__(self, rouge_type):
        """Initialize ROUGE metric.

        Args:
            rouge_type: The type of ROUGE score to compute
        """
        self.logger = setup_logger(self.__class__.__module__)

        try:
            rouge_type_enum = RougeType[rouge_type.upper()]
        except KeyError:
            raise ValueError(
                f"Invalid rouge_type '{rouge_type}'. Must be one of: {', '.join(RougeType.__members__.keys())}"
            )

        self.evaluator = RougeScoreEvaluator(rouge_type_enum)

    def compute(self, response: str, ground_truth: str) -> Dict[str, Any]:
        """Compute ROUGE score for the given texts.

        Args:
            response: The generated text to evaluate
            ground_truth: The reference text to compare against

        Returns:
            Dictionary containing ROUGE scores
        """
        result = self.evaluator(response=response, ground_truth=ground_truth)
        return {
            "f1_score": result["rouge_f1_score"],
            "precision": result["rouge_precision"],
            "recall": result["rouge_recall"],
        }

    def aggregate(self, scores: List[Dict[str, Any]]) -> Dict[str, float]:
        metrics = {}
        for key in ["f1_score", "precision", "recall"]:
            values = np.fromiter((score[key] for score in scores), dtype=float)
            metrics.update(
                {
                    f"{key}_median": float(np.median(values)),
                }
            )

        return metrics
