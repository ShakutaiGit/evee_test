"""MLflow logging functionality for the model evaluation framework with Azure ML backend."""

import os
import uuid
from typing import Dict

from azure.ai.ml import MLClient
import mlflow
from azure.identity import InteractiveBrowserCredential, AzureCliCredential, ManagedIdentityCredential, ChainedTokenCredential
from model_evaluation_framework.base_metric import BaseMetric
from model_evaluation_framework.config import Config
from model_evaluation_framework.logger import setup_logger
from model_evaluation_framework.results_analyzer import AnalyzedResults, ResultsAnalyzer


class MLflowLogger:
    """Handles all MLflow communication for metrics logging."""     

    def __init__(self, experiment_name: str, metrics_registry: Dict[str, BaseMetric], azure_ml_config: Dict[str, str]):
        """Initialize MLflow logger with Azure ML backend.

        Args:
            experiment_name: Name of the experiment to create
            metrics_registry: Registry mapping metric names to metric instances
        """
        os.environ["MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT"] = "1"
        self.logger = setup_logger(self.__class__.__module__)
        self.azure_ml_config = azure_ml_config
        credential = self.authenticate()
        self.ml_client = self.init_ml_client(credential)
        self.metrics_registry = metrics_registry
        self.results_analyzer = ResultsAnalyzer(metrics_registry)
        self._setup_tracking()
        self._setup_experiment(experiment_name)
        
        # Shared id to link all evaluations in this execution
        self.execution_id = uuid.uuid4().hex[:8] 


    def authenticate(self) -> None:
        """Authenticate using Azure CLI or Interactive Browser Credential.

        Returns:
            ChainedTokenCredential: Authenticated Azure credential object

        Raises:
            Exception: If authentication fails.
        """
        try:
            self.logger.info("Attempting to authenticate using CLI Credential, Managed Identity, or Interactive Browser Credential")
            credential = ChainedTokenCredential(
                AzureCliCredential(tenant_id=self.azure_ml_config.workspace.tenant_id),
                ManagedIdentityCredential(tenant_id=self.azure_ml_config.workspace.tenant_id),
                InteractiveBrowserCredential(tenant_id=self.azure_ml_config.workspace.tenant_id)
            )
            credential.get_token("https://management.azure.com/.default")
            
            self.logger.info("Authentication successful")
            return credential
        except Exception as e:
            self.logger.exception("Failed to authenticate using Azure credentials")
            raise e

    def init_ml_client(self, credential: ChainedTokenCredential) -> MLClient:
        """Initialize the Azure ML client.
        
        Args:
            credential: Authenticated Azure credential object
            
        Returns:
            MLClient: Initialized Azure ML client
            
        Raises:
            Exception: If client initialization fails
        """
        try:
            ml_client = MLClient(
                credential=credential,
                subscription_id=self.azure_ml_config.workspace.subscription_id,
                resource_group_name=self.azure_ml_config.workspace.resource_group,
                workspace_name=self.azure_ml_config.workspace.name
            )
        
            self.logger.debug("Azure ML Client initialized successfully")
            return ml_client
    
        except Exception as e:
            self.logger.exception("Failed to initialize Azure ML Client")
            raise e

    def _setup_tracking(self) -> None:
        """Configure MLflow to use Azure ML tracking.
        
        Raises:
            Exception: If MLflow tracking setup fails
        """
        try:
            if self.azure_ml_config.mlflow_tracking_uri:
                self.tracker_server_type = "custom"
                mlflow.set_tracking_uri(self.azure_ml_config.mlflow_tracking_uri)
                self.logger.info(f"Successfully configured MLflow tracking URI: {self.azure_ml_config.mlflow_tracking_uri}")
            else:
                self.tracker_server_type = "azure_ml"
                workspace = self.ml_client.workspaces.get(self.azure_ml_config.workspace.name)
                mlflow.set_tracking_uri(workspace.mlflow_tracking_uri)
                self.logger.info("Successfully configured MLflow tracking with Azure ML")
        except Exception:
            self.logger.exception("Failed to setup MLflow tracking")
            raise

    def _setup_experiment(self, experiment_name: str) -> None:
        """Create or get an experiment.

        Args:
            experiment_name: Name of the experiment to create
            
        Raises:
            Exception: If there's an error creating or getting the experiment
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
            with mlflow.start_run(run_id=results.run_id) as run:
                mlflow.log_artifact(results_path)
                if self.tracker_server_type == "azure_ml":
                    mlflow.set_tags(results.tags)
                else: # custom MLflow server
                    mlflow.log_params(results.tags)
                mlflow.log_metrics(results.aggregated_metrics)
            self.logger.info(f"Successfully logged results to AML for run id {results.run_id}")
        except Exception:
            self.logger.exception(f"Failed to log results path '{results_path}' to AML")
            raise
