"""Unified logging functionality for model evaluation metrics."""

import json
import os
from pathlib import PosixPath
from typing import Dict

from model_evaluation_framework.base_metric import BaseMetric
from model_evaluation_framework.logger import setup_logger
from model_evaluation_framework.mlflow_logger import MLflowLogger
from model_evaluation_framework.results_analyzer import AnalyzedResults


class MetricsLogger:
    """Handles logging metrics to local files and optionally to Azure ML."""

    def __init__(self, metrics_registry: Dict[str, BaseMetric], output_dir: str, experiment_name: str, log_to_aml: bool):
        """Initialize metrics logger.

        Args:
            metrics_registry: Registry mapping metric names to metric instances
            output_dir: Directory where metric files will be saved
            experiment_name: Name of the experiment (required if use_aml is True)
            use_aml: Whether to also log metrics to Azure ML
        """
        self.metrics_registry = metrics_registry
        self.output_dir = output_dir
        self.log_to_aml = log_to_aml
        self.logger = setup_logger(self.__class__.__module__)

        os.makedirs(output_dir, exist_ok=True)

        if log_to_aml:
            self.mlflow_logger = MLflowLogger(
                experiment_name=experiment_name,
                metrics_registry=metrics_registry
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

            self.logger.info(f"Analyzed Results Summary\n"
                             f"Tags: {results.tags} \n"
                             f"Aggregated Metrics: {results.aggregated_metrics} \n"
                             f"Saved to: {output_path}")

            # Log to Azure ML if enabled
            if self.log_to_aml:
                try:
                    self.mlflow_logger.log_results(results, results_path)
                    self.logger.debug("Results logged to Azure ML")
                except Exception as e:
                    self.logger.error(f"Failed to log results file '{results_path}' to Azure ML : {e}")
                    raise

        except Exception as e:
            self.logger.error(f"Failed to analyze and log results for '{results_path}': {e}")
            raise
