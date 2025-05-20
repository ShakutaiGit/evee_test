from typing import Any, Dict
from model_evaluation_framework.model_evaluator import ModelEvaluator


class AzureMLModelEvaluator(ModelEvaluator):
    """Model evaluator for Azure ML-based evaluation."""

    def _load_dataset(self, dataset_key: str) -> Any:
        """Load dataset by key from the configuration.

        Args:
            dataset_key: Key to access the dataset in the configuration

        Returns:
            Loaded dataset
        """
        raise NotImplementedError("Azure ML dataset loading is not implemented yet.")

    def evaluate(self, **kwargs: Any) -> Dict[str, Any]:
        """Evaluate the model output using Azure ML.

        Args:
            model_output: The output from the model to evaluate
            **kwargs: Additional evaluation parameters

        Returns:
            Dictionary containing evaluation results
        """
        raise NotImplementedError("Azure ML evaluation is not implemented yet.")