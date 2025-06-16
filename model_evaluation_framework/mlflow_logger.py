"""MLflow logging functionality for the model evaluation framework with Azure ML backend."""

import os
import uuid
from typing import Dict

from azure.ai.ml import MLClient
import mlflow
from azure.identity import InteractiveBrowserCredential, AzureCliCredential
from model_evaluation_framework.base_metric import BaseMetric
from model_evaluation_framework.logger import setup_logger
from model_evaluation_framework.results_analyzer import AnalyzedResults, ResultsAnalyzer


class MLflowLogger:
    """Handles all MLflow communication for metrics logging."""

    # TODO: this method is temporarily here, it will be removed when the changes from features/run_on_aml are merged.
    # instead of using calling it in the init, it will be sent as a parameter to the constructor.
    def init_ml_client(self) -> MLClient:
        """Initialize the Azure ML client."""
        try:
            scope = "https://management.azure.com/.default"
            try:
                credential = AzureCliCredential(tenant_id=os.environ.get("AZURE_TENANT_ID"))
                credential.get_token(scope)
                self.logger.debug("Successfully authenticated using Azure CLI credential")
            except Exception as e:
                self.logger.warning("Azure CLI credential failed, falling back to InteractiveBrowserCredential")
                credential = InteractiveBrowserCredential(tenant_id=os.environ.get("AZURE_TENANT_ID"))
                credential.get_token(scope)
    
            ml_client = MLClient(
                credential=credential,
                subscription_id=os.environ.get("AZURE_SUBSCRIPTION_ID"),
                resource_group_name=os.environ.get("AZURE_RESOURCE_GROUP_NAME"),
                workspace_name=os.environ.get("AZURE_ML_WORKSPACE_NAME")
            )
        
            self.logger.debug("Azure ML Client initialized successfully")
            return ml_client
    
        except Exception as e:
            self.logger.exception("Failed to initialize Azure ML Client")
            raise e

    def __init__(self, experiment_name: str, metrics_registry: Dict[str, BaseMetric], ml_client : MLClient = None):
        """Initialize MLflow logger with Azure ML backend.

        Args:
            experiment_name: Name of the experiment to create
            metrics_registry: Registry mapping metric names to metric instances
        """
        self.logger = setup_logger(self.__class__.__module__)
        self.ml_client = self.init_ml_client()
        self.metrics_registry = metrics_registry
        self.results_analyzer = ResultsAnalyzer(metrics_registry)
        self._setup_tracking()
        self._setup_experiment(experiment_name)

        # Shared ID to link all evaluations in this run
        self.run_id = uuid.uuid4().hex[:8]

    def _setup_tracking(self) -> None:
        """Configure MLflow to use Azure ML tracking."""
        env_vars = {
            "AZURE_SUBSCRIPTION_ID": os.environ.get("AZURE_SUBSCRIPTION_ID"),
            "AZURE_RESOURCE_GROUP_NAME": os.environ.get("AZURE_RESOURCE_GROUP_NAME"),
            "AZURE_ML_WORKSPACE_NAME": os.environ.get("AZURE_ML_WORKSPACE_NAME"),
        }

        missing_vars = [key for key, value in env_vars.items() if not value]
        if missing_vars:
            raise RuntimeError(f"Missing required environment variables: {', '.join(missing_vars)}")

        try:
            workspace = self.ml_client.workspaces.get(os.environ.get("AZURE_ML_WORKSPACE_NAME"))
            # Configure MLflow to use Azure ML tracking
            mlflow.set_tracking_uri(workspace.mlflow_tracking_uri)
            self.logger.info("Successfully configured MLflow tracking with Azure ML")
        except Exception:
            self.logger.exception("Failed to setup MLflow tracking")
            raise

    def _setup_experiment(self, experiment_name: str) -> None:
        """Create or get an experiment.

        Args:
            experiment_name: Name of the experiment to create
        """
        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if experiment is None:
                self.experiment_id = mlflow.create_experiment(experiment_name)
            else:
                self.experiment_id = experiment.experiment_id
            mlflow.set_experiment(experiment_name)
            self.logger.info(f"Using AML experiment: {experiment_name}")
        except Exception:
            self.logger.exception("Failed to create/get experiment in AML")
            raise

    def log_results(self, results: AnalyzedResults, results_path) -> None:
        """Log results to MLflow.

        Args:
            results_path: Path to the results file to log

        Raises:
            Exception: If there's an error logging the results
        """
        try:
            with mlflow.start_run(run_name=f"{self.run_id}_{results_path.stem}"):
                mlflow.log_artifact(results_path)
                mlflow.set_tags(results.tags)
                mlflow.log_metrics(results.aggregated_metrics)
                self.logger.info(f"Successfully logged results to AML: {results_path}")
        except Exception:
            self.logger.exception(f"Failed to log results path '{results_path}' to AML")
            raise
