from typing import Any, Dict
from azure.ai.evaluation import RougeScoreEvaluator, RougeType
from model_evaluation_framework.base_metric import metric
from model_evaluation_framework.logger import setup_logger

_CONFIG_KEY_ROUGE_TYPE = "rouge_type"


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
        return self.evaluator(response=response, ground_truth=ground_truth)
