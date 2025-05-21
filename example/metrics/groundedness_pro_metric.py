from typing import Any, Dict, List
import numpy as np
from azure.ai.evaluation import GroundednessProEvaluator
from model_evaluation_framework.base_metric import metric
from model_evaluation_framework.logger import setup_logger
from azure.identity import DefaultAzureCredential
from azure.ai.evaluation import AzureAIProject

@metric()
class GroundednessProMetric:
    """Groundedness Pro metric implementation using Azure AI evaluation."""

    def __init__(self, azure_ai_project):
        """Initialize Groundedness Pro metric."""
        self.logger = setup_logger(self.__class__.__module__)

        subscription_id = azure_ai_project.subscription_id
        resource_group_name = azure_ai_project.resource_group_name
        project_name = azure_ai_project.project_name

        self.evaluator = GroundednessProEvaluator(
            DefaultAzureCredential(), 
            AzureAIProject(subscription_id=subscription_id,
                resource_group_name=resource_group_name,
                project_name=project_name))
        
        self.logger.info("Groundedness Pro metric initialized.")

    def compute(self, query: str, response: str, context: str) -> Dict[str, Any]:
        """Compute Groundedness Pro score for the given texts.

        Args:
            query: The query text
            response: The generated text to evaluate
            context: The context text to compare against

        Returns:
            Dictionary containing Groundedness Pro scores
        """
        score = self.evaluator(query=query, response=response, context=context)
        return score

    def aggregate(self, scores: List[Dict[str, Any]]) -> Dict[str, float]:
        ratios = [
            score['groundedness_pro_score'] / score['groundedness_pro_threshold']
            for score in scores
            if score['groundedness_pro_threshold'] > 0
        ]

        if len(ratios) == 0:
            avg_ratio = 0.0
        else:
            ratios = np.clip(ratios, 0.0, 1.0)
            avg_ratio = float(np.mean(ratios))

        return {
            "normalized_score_ratio": avg_ratio
        }
