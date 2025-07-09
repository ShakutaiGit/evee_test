"""Unified logging functionality for model evaluation metrics."""

import json
import os
from pathlib import PosixPath
from typing import Any, Dict

from model_evaluation_framework.base_metric import BaseMetric
from model_evaluation_framework.logger import setup_logger
from model_evaluation_framework.mlflow_logger import MLflowLogger
from model_evaluation_framework.results_analyzer import AnalyzedResults


class MetricsLogger:
    """Handles logging metrics to local files and optionally to Azure ML."""

    def __init__(self, metrics_registry: Dict[str, BaseMetric], output_dir: str, experiment_name: str, azure_ml_config: Dict[str, Any] = None):
        """Initialize metrics logger.

        Args:
            metrics_registry: Registry mapping metric names to metric instances
            output_dir: Directory where metric files will be saved
            experiment_name: Name of the experiment (required if use_aml is True)
            azure_ml_config: Configuration for Azure ML logging, if enabled
        """
        self.metrics_registry = metrics_registry
        self.output_dir = output_dir
        self.azure_ml_config = azure_ml_config
        self.logger = setup_logger(self.__class__.__module__)

        os.makedirs(output_dir, exist_ok=True)

        if azure_ml_config.log_enabled:
            self.mlflow_logger = MLflowLogger(
                experiment_name=experiment_name,
                metrics_registry=metrics_registry,
                azure_ml_config=azure_ml_config
            )

    def log_results(self, results: AnalyzedResults, results_path) -> None:
        """Analyze results and log them locally and optionally to Azure ML.

        Args:
            results_path: Path to the results file to analyze and log

        Raises:
            Exception: If there's an error during analysis or logging
        """
        try:
            # Log locally
            output_file = f"{results_path.stem}_results.json"
            output_path = os.path.join(self.output_dir, output_file)

            with open(output_path, "w") as f:
                json.dump(results.to_dict(), f, indent=2)

            self.logger.info(f"Analyzed Results Summary for run if {results.run_id}\n"
                             f"Tags: {results.tags} \n"
                             f"Aggregated Metrics: {results.aggregated_metrics} \n"
                             f"Saved to: {output_path}")

            # Log to Azure ML if enabled
            if self.azure_ml_config.log_enabled:
                try:
                    self.mlflow_logger.log_results(results, results_path)
                    self.logger.debug("Results logged to Azure ML")
                except Exception:
                    self.logger.exception(f"Failed to log results file '{results_path}' to Azure ML")
                    raise

        except Exception:
            self.logger.exception(f"Failed to analyze and log results for '{results_path}'")
            raise
