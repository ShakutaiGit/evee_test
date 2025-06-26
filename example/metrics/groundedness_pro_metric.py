from typing import Any, Dict, List
import numpy as np
from azure.ai.evaluation import GroundednessProEvaluator
from model_evaluation_framework.base_metric import metric
from model_evaluation_framework.logger import setup_logger
from azure.identity import AzureCliCredential, InteractiveBrowserCredential, ManagedIdentityCredential, ChainedTokenCredential
from azure.ai.evaluation import AzureAIProject

@metric()
class GroundednessProMetric:
    """Groundedness Pro metric implementation using Azure AI evaluation."""

    def authenticate(self, azure_tenant_id) -> Any:
        """Authenticate using Azure CLI or Interactive Browser Credential.
        
        Args:
            azure_tenant_id: The Azure tenant ID for authentication.
        
        Returns:
            An authenticated credential object.
        """
        try:
            self.logger.info("Attempting to authenticate using CLI Credential, Managed Identity, or Interactive Browser Credential")
            credential = ChainedTokenCredential(
                AzureCliCredential(tenant_id=azure_tenant_id),
                ManagedIdentityCredential(tenant_id=azure_tenant_id),
                InteractiveBrowserCredential(tenant_id=azure_tenant_id)
            )
            credential.get_token("https://management.azure.com/.default")
        except Exception as e:
            self.logger.exception("Failed to authenticate using Azure credentials")
            raise e
        return credential

    def __init__(self, connections_registry, azure_ai_project, azure_tenant_id):
        """Initialize Groundedness Pro metric."""
        self.logger = setup_logger(self.__class__.__module__)

        try:
            connection = connections_registry[azure_ai_project]
            subscription_id = connection.subscription_id
            resource_group_name = connection.resource_group_name
            project_name = connection.project_name

            credentials = self.authenticate(azure_tenant_id)

            self.evaluator = GroundednessProEvaluator(
                credentials, 
                AzureAIProject(subscription_id=subscription_id,
                    resource_group_name=resource_group_name,
                    project_name=project_name))
            
            self.logger.info("Groundedness Pro metric initialized.")
        except Exception as e:
            self.logger.exception("Failed to initialize Groundedness Pro metric")
            raise e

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
