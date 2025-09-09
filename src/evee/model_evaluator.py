"""
Core evaluator class for model evaluation.
"""

import hashlib
import importlib
import json
import os
import re
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from tqdm import TqdmExperimentalWarning

from .base_metric import BaseMetric
from .base_model import BaseModel
from .config import Config
from .evaluation_output import EvaluationOutput
from .inference_output import InferenceOutput
from .logger import setup_logger
from .metrics_logger import MetricsLogger
from .results_analyzer import ResultsAnalyzer


class ModelEvaluator:
    """Main evaluator class for assessing AI models."""

    _FILE_NAME_LENGTH_LIMIT = 240

    def __init__(self, config_path: str = "config.yaml", env_path: str = ".env", load_config_only: bool = False) -> None:
        """Initialize the evaluator with optional config path.

        Args:
            config_path: Path to configuration YAML file
        """
        warnings.filterwarnings("ignore", category=TqdmExperimentalWarning)
        load_dotenv(dotenv_path=env_path, verbose=True)

        self.logger = setup_logger(self.__class__.__module__)
        self.console = Console(force_terminal=True)

        self.config = self._load_config(config_path)

        if load_config_only:
            return

        # register connections
        self.connections_registry = {}
        self.logger.debug("Initializing model evaluator with connections")
        if not self.config.experiment.connections:
            self.logger.warning("No connections found in configuration. Proceeding without connections.")
        else:
            for connection in self.config.experiment.connections:
                self.connections_registry[connection.name] = connection

        # register models
        self.models_registry = {}
        self.logger.debug("Initializing model evaluator with configuration")
        if not self.config.experiment.models:
            self.logger.warning("No models found in configuration. Proceeding without models.")
        else:
            for model in self.config.experiment.models:
                self._register_model(model)

        # register metrics
        self.metrics_registry = {}
        self.logger.debug("Registering metrics")
        if not self.config.experiment.metrics:
            self.logger.warning("No metrics found in configuration. Proceeding without metrics.")
        else:
            for metric in self.config.experiment.metrics:
                self._register_metric(metric)

        self._current_dir = Path(os.getcwd())
        self._current_experiment_dir = self._create_experiment_dir()
        self.metrics_logger = MetricsLogger(metrics_registry=self.metrics_registry, output_dir=self._current_experiment_dir, experiment_name=self.config.experiment.name, azure_ml_config=self.config.experiment.azure_ml)
        self.results_analyzer = ResultsAnalyzer(self.metrics_registry)

        # Initialize a lock map for thread safety when saving results
        self.lock_map = {}
        self.lock_map_guard = threading.Lock()

        self.is_azure_ml = os.getenv("IS_AZURE_ML", "False").lower() == "true"

    def _register_metric(self, metric: dict) -> None:
        """Register a metric from configuration.

        Args:
            metric: Metric configuration dictionary
        """
        try:
            metric_dict = metric.to_dict()
            metric_name = metric_dict["name"]
            self.logger.debug(f"Registering metric: {metric_name}")

            if self.metrics_registry.get(metric_name):
                raise ValueError(f"Metric {metric_name} is already registered. Each metric must have a unique name.")

            # Add metric to registry
            metric_instance = self._load_class(metric_dict["entry_point"], metric_dict, BaseMetric)
            self.metrics_registry[metric_name] = metric_instance
            self.logger.debug(f"Metric {metric_name} registered successfully")
        except Exception:
            self.logger.exception(f"Failed to register metric {metric_dict.get('name', 'unknown')}")
            raise

    def _load_config(self, config_path: str) -> Config:
        """Load configuration from YAML file.

        Args:
            config_path: Path to configuration file

        Returns:
            Config object containing configuration
        """
        self.logger.info(f"Loading configuration from {config_path}")

        if not Path(config_path).exists():
            err_msg = f"Configuration file {config_path} does not exist"
            self.logger.error(err_msg)
            raise FileNotFoundError(err_msg)

        with open(config_path) as f:
            config_dict = yaml.safe_load(f)
            self.logger.debug("Configuration loaded successfully")
            return Config(config_dict)

    def _register_model(self, model: dict) -> BaseModel:
        """Register a model function by key.


        Args:
            model: model configuration dictionary

        Returns:
            Loaded model function
        """
        self.logger.debug(f"Registering model: {model.entry_point}")

        # Generate all combinations of arguments for the model
        arg_combinations = self.generate_args_combinations(model)

        # Add model combinations to self.models_registry
        combination_by_name = self._simplify_combination_names(model["name"], arg_combinations)
        for simplified_name, args in combination_by_name.items():
            loaded_model = self._load_class(model.entry_point, args, BaseModel)
            self.models_registry[simplified_name] = {"model": loaded_model, "config": model, "args": args}
            self.logger.debug(f"Model {simplified_name} registered successfully")

    def _load_class(self, entry_point: str, init_args: dict, base_class: type):
        """Dynamically load and instantiate a class from entry point.

        Args:
            entry_point: Full module path to class
            init_args: Arguments to pass to the class constructor
            base_class: Expected superclass to validate against

        Returns:
            Instantiated class
        """
        try:
            module_parts = entry_point.split(".")
            class_name = module_parts[-1]
            module_path = ".".join(module_parts[:-1])

            module = importlib.import_module(module_path)
            cls = getattr(module, class_name)

            if not issubclass(cls, base_class):
                raise ValueError(f"Class {class_name} must inherit from {base_class.__name__}")

            return cls(init_args, self.connections_registry)

        except (ImportError, AttributeError) as e:
            raise ImportError(f"Failed to load class from {entry_point}: {str(e)}") from e

    def generate_args_combinations(self, model_config: dict[str, Any]) -> list[dict[str, Any]]:
        """Generate all combinations of arguments for the model.

        Args:
            model_config: Configuration dictionary for the model

        Returns:
            List of dictionaries containing all combinations of arguments (Cartesian product)
        """
        # Convert args to list of dictionaries
        arg_dicts = []
        for arg in model_config.args:
            args_as_dict = arg.to_dict()
            key = list(args_as_dict)[0]
            values = args_as_dict[key]
            arg_dicts.append({key: values})

        # Get all keys and corresponding value lists
        keys = [list(d.keys())[0] for d in arg_dicts]
        value_lists = [list(d.values())[0] for d in arg_dicts]

        # Generate Cartesian product of all values
        combinations = []
        for values in product(*value_lists):
            combination = dict(zip(keys, values, strict=False))
            combinations.append(combination)

        return combinations

    def _flatten_dict_values(self, d):
        """
        Recursively flattens a dict's values and joins them with underscores.

        Example:
        {"a": {"x": "foo", "y": "bar"}, "b": "baz"} -> "foo_bar_baz"
        """

        def extract_values(obj):
            if not isinstance(obj, dict):
                return [str(obj)]
            values = []
            for key in sorted(obj.keys()):
                values.extend(extract_values(obj[key]))
            return values

        return "_".join(extract_values(d))

    def _simplify_combination_names(self, model_name, args_combinations):
        """
        Generates a unique, simplified name for each config combination based on the values that differ between them.

        Example:
        Given the following args_combinations:
            {"prompt": "prompt1", "temp": 1, "limit": 100}
            {"prompt": "prompt2", "temp": 1, "limit": 100}

        And model_name = "baseline",
        The method will return a dictionary with simplified names as keys and the args_combinations as values:
            {
                "baseline_prompt1": {"prompt": "prompt1", "temp": 1, "limit": 100},
                "baseline_prompt2": {"prompt": "prompt2", "temp": 1, "limit": 100}
            }

        In this case, the only field that differs between the combinations is "prompt," so the simplified names are based on that field.

        Returns:
            Dict[str, Dict]: Dictionary where keys are simplified names and values are the corresponding args combinations.
        """
        if not args_combinations:
            return {}

        # Identify keys that vary across configs
        varying_keys = set()
        for key in args_combinations[0]:
            values = set()
            for args in args_combinations:
                value = args.get(key)
                value = value if not isinstance(value, dict) else self._flatten_dict_values(value)
                values.add(value)
            if len(values) > 1:
                varying_keys.add(key)

        # Generate identifiers and create result dictionary
        result = {}
        for args in args_combinations:
            values = []
            for key in sorted(varying_keys):
                value = args.get(key)
                value = str(value) if not isinstance(value, dict) else self._flatten_dict_values(value)
                values.append(value)
            suffix = "_".join(values)

            simplified_name = f"{model_name}_{suffix}" if suffix else model_name
            result[simplified_name] = args

        return result

    def _create_experiment_dir(self) -> Path:
        """Create and return the experiment directory name with version and timestamp.

        Returns:
            Directory name for this experiment run
        """
        encoded_experiment_name = self._encode_experiment_name(self.config.experiment.name)
        version = self.config.experiment.version
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        experiment_dir = f"{encoded_experiment_name}_v{version}__{timestamp}"

        # Create the experiment directory
        output_path = self._current_dir / self.config.experiment.output_path / experiment_dir
        output_path.mkdir(parents=True, exist_ok=True)

        return output_path

    def _evaluate_record(self, record: dict[str, Any], run_id: str, model_name: str, model_display_name: str, model: Any, **kwargs) -> EvaluationOutput:
        """Infer output for a record and compute its metrics.

        Args:
            record: Record to evaluate
            run_id: MLflow run ID for tracking
            model_name: Name of the model to use
            model: Model to use for evaluation (object)
            kwargs: Additional arguments for the model

        Returns:
            EvaluationOutput containing model inference output and computed metrics
        """
        if self.config.experiment.azure_ml.log_enabled and self.config.experiment.azure_ml.tracing_enabled:
            mlflow.start_run(run_id=run_id)

        start_time = time.perf_counter()
        model_output = self._infer_record(record, model_name, model, **kwargs)
        response_time_ms = (time.perf_counter() - start_time) * 1000

        model_config = self.models_registry[model_display_name]["config"]
        metrics = self._compute_metrics(model_output, model_config)
        system_metrics = {"response_time": {"response_time_ms": response_time_ms}}

        return EvaluationOutput(run_id=run_id, inference_output=model_output, metrics=metrics, system_metrics=system_metrics, model_display_name=model_display_name, metadata={"experiment_version": self.config.experiment.version})

    def _generate_unique_run_id(self, model_name: str, args: dict[str, Any]) -> str:
        """Generate a unique run ID for the evaluation.

        Returns:
            Unique run ID
        """
        name_too_long = len(model_name) > self._FILE_NAME_LENGTH_LIMIT
        if name_too_long:
            trimmed_name = model_name.split("_")[0] if "_" in model_name else model_name[: self._FILE_NAME_LENGTH_LIMIT]
            json_str = json.dumps(args, sort_keys=True, separators=(",", ":"))
            hashed_suffix = hashlib.blake2b(json_str.encode(), digest_size=4).hexdigest()
            model_name = f"{trimmed_name}_{hashed_suffix}"

        # clean to ensure valid file name
        return re.sub(r'[/:*?"<>|]', "_", model_name)

    def _encode_experiment_name(self, experiment_name: str) -> str:
        """Encode the experiment name to be used in the file name.

        Args:
            experiment_name: Name of the experiment
        Returns:
            Encoded experiment name
        """
        # Replace spaces with underscores and remove special characters
        return re.sub(r'[/\\:*?"<>|\s]', "_", experiment_name.lower())

    def _get_lock(self, key) -> threading.Lock:
        with self.lock_map_guard:
            if key not in self.lock_map:
                self.lock_map[key] = threading.Lock()
            return self.lock_map[key]

    def _create_output_path(self, model_name: str, args: dict[str, Any]) -> Path:
        unique_run_id = self._generate_unique_run_id(model_name=model_name, args=args)
        output_path = self._current_experiment_dir / f"{unique_run_id}.jsonl"

        # ensure the output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)
        return output_path

    def _save_evaluation_result(self, evaluation_output: EvaluationOutput, output_path: Path) -> None:
        """Save the evaluation results to a file.

        Args:
            evaluation_output: Evaluation output object containing the model inference result and metrics
        """
        # Save the result to a file
        try:
            with self._get_lock(str(output_path)), open(output_path, "a") as f:
                output_dict = evaluation_output.to_dict()
                f.write(json.dumps(output_dict) + "\n")
            self.logger.debug(f"Successfully saved evaluation result to {output_path}")
        except Exception:
            self.logger.exception("Failed to save model inference result")
            raise

    def _compute_metrics(self, inference_output: InferenceOutput, model_config: dict) -> dict[str, dict[str, Any]]:
        """Compute metrics for a model inference output.

        Args:
            inference_output: The inference output to compute metrics for
            model_config: The model configuration containing optional metrics specification

        Returns:
            Dictionary of metric results {'metric_name': {'score': value, ...}}
        """
        self.logger.debug(f"Computing metrics for model inference output: {inference_output.to_dict()}")

        # Determine which metrics to compute
        metrics_to_compute = self._get_metrics_for_model(model_config)
        self.logger.debug(f"Computing metrics: {list(metrics_to_compute.keys())}")

        metric_results = {}

        for metric_name, metric in metrics_to_compute.items():
            try:
                self.logger.debug(f"Computing metric: {metric_name}")
                result = metric.compute(inference_output)
                metric_results[metric_name] = result
            except Exception:
                metric_results[metric_name] = None
                self.logger.exception(f"Failed to compute metric {metric_name} for model inference output: {inference_output.to_dict()}")

        return metric_results

    def _get_metrics_for_model(self, model_config: Config) -> dict[str, Any]:
        """Get the metrics that should be computed for a specific model.

        Args:
            model_config: The model configuration dictionary

        Returns:
            Dictionary of metric name to metric instance for the specified model
        """
        # Check if model has custom metrics specified
        model_config_dict = model_config.to_dict()
        specified_metrics = model_config_dict.get("metrics")

        if specified_metrics is None:
            # If no metrics specified, use all registered metrics
            self.logger.debug("No metrics specified for model, using all registered metrics")
            return self.metrics_registry

        # Validate that specified metrics exist in the registry
        metrics_to_compute = {}
        for metric_name in specified_metrics:
            if metric_name not in self.metrics_registry:
                error = f"Metric '{metric_name}' specified in model config but not found in metrics registry."
                self.logger.error(error)
                raise ValueError(error)
            metrics_to_compute[metric_name] = self.metrics_registry[metric_name]

        if not metrics_to_compute:
            error = f"No valid metrics found for model '{model_config.name}'. Make sure the specified metrics are registered in the config."
            self.logger.error(error)
            raise ValueError(error)

        return metrics_to_compute

    def _infer_record(self, record: dict[str, Any], model_name: str, model: BaseModel, **kwargs) -> dict[str, Any]:
        """Evaluate a single record using the specified model and args combination.

        Args:
            record: Record to evaluate
            model_name: Name of the model to use
            model: Model to use for evaluation (object)
            kwargs: Additional arguments for the model
        Returns:
            Evaluation result for the record
        """
        try:
            output = model.infer(input=record)
            self.logger.debug(f"Model output: {output}")
        except Exception:
            self.logger.exception(f"Inference failed for '{model_name}' with args {kwargs}")
            raise

        return InferenceOutput(output=output, model_name=model_name, record=record, args=kwargs)

    def load_dataset(self, dataset_config: Config = None, dataset_path: str = None) -> pd.DataFrame:
        """Return dataset as a pandas DataFrame.

        Args:
            dataset_config: Dataset configuration object

        Returns:
            pd.DataFrame: Loaded dataset as a pandas DataFrame
        """
        if dataset_path is None:
            dataset_path = self._current_dir / dataset_config.path

        self.logger.info(f"Loading dataset: {dataset_config.name} of type {dataset_config.type} from path: {dataset_path}")

        # load the dataset based on its type
        try:
            if dataset_config.type == "csv":
                dataset = pd.read_csv(dataset_path)

            elif dataset_config.type == "jsonl":
                dataset = pd.read_json(dataset_path, lines=True)

            elif dataset_config.type == "json":
                dataset = pd.read_json(dataset_path, orient="records")

            else:
                error_msg = f"Unsupported dataset type: {dataset_config.type}"
                self.logger.exception(error_msg)
                raise ValueError(error_msg)

            self.logger.info(f"Successfully loaded dataset {dataset_config.name} with {len(dataset)} records")
            return dataset
        except Exception:
            self.logger.exception(f"Failed to load dataset {dataset_config.name}")
            raise

    def evaluate(self, dataset: pd.DataFrame) -> None:
        """Evaluate all records using registered models, connections and metrics.

        Args:
            dataset: DataFrame containing records to evaluate
        """
        if self.config.experiment.azure_ml.log_enabled:
            self.logger.info(f"Starting evaluation execution id {self.metrics_logger.mlflow_logger.execution_id}")

            # If running on Azure ML, start a dummy run as a workaround, otherwise the first run will be logged as the main run (there's not really an active run)
            if self.is_azure_ml:
                with mlflow.start_run(run_name="dummy_run"):
                    # Set the execution ID tag for the main Azure ML run
                    mlflow.set_tag("execution_id", self.metrics_logger.mlflow_logger.execution_id)

        # Create a thread pool for concurrent processing
        max_workers = self.config.experiment.max_workers
        self.logger.debug(f"Creating thread pool for concurrent processing with max workers set to: {max_workers}")

        # Submit a task to the executor for every combination of model and record in the dataset
        total_models = len(self.models_registry)

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("records:"),
            MofNCompleteColumn(),
            TextColumn("elapsed:"),
            TimeElapsedColumn(),
            TextColumn("remaining:"),
            TimeRemainingColumn(),
            console=self.console,
        ) as progress:
            models_task = progress.add_task("🚀 Evaluating models", total=total_models)

            for model in self.models_registry:
                model_name = self.models_registry[model]["config"]["name"]
                model_instance = self.models_registry[model]["model"]
                model_args = self.models_registry[model]["args"]

                run_id = None
                if self.config.experiment.azure_ml.log_enabled:
                    unique_run_id = self._generate_unique_run_id(model_name=model, args=model_args)

                    if self.metrics_logger.mlflow_logger.tracker_server_type == "azure_ml":
                        unique_run_id = f"{self.metrics_logger.mlflow_logger.execution_id}_{unique_run_id}"

                    mlflow_run = mlflow.start_run(run_name=unique_run_id)
                    run_id = mlflow_run.info.run_id
                    mlflow.set_tag("execution_id", self.metrics_logger.mlflow_logger.execution_id)

                # Initialize list to store all futures
                all_futures = []

                # Calculate total number of tasks for each progress bar
                total_tasks = len(dataset)

                # Create output path for the model evaluation results
                output_path = self._create_output_path(model_name=model, args=model_args)
                output_path.parent.mkdir(parents=True, exist_ok=True)

                with ThreadPoolExecutor(max_workers=max_workers) as executor:
                    # Create submission task
                    for row in dataset.itertuples(index=False):
                        self.logger.debug(f"Submitting evaluation task for record with model: {model}, and args: {model_args}")
                        future = executor.submit(self._evaluate_record, run_id=run_id, record=row._asdict(), model_name=model_name, model_display_name=model, model=model_instance, **model_args)
                        all_futures.append(future)

                    # Create completion task
                    completion_task = progress.add_task(f"✨ Evaluating model {model}", total=total_tasks)

                    # Wait for all futures to complete with progress bar
                    for future in as_completed(all_futures):
                        try:
                            evaluation_output = future.result()
                            self.logger.debug(f"Evaluation result: {evaluation_output}")
                            self._save_evaluation_result(evaluation_output, output_path)
                            progress.update(completion_task, advance=1)
                        except Exception:
                            self.logger.exception("Error during evaluation")

                try:
                    self.logger.debug(f"Analyzing and logging results for model: {model} ")
                    analyzed_results = self.results_analyzer.analyze_results(output_path)
                    self.metrics_logger.log_results(analyzed_results, output_path)
                    if self.config.experiment.azure_ml.log_enabled:
                        mlflow.end_run()
                except Exception:
                    self.logger.exception(f"Error analyzing and logging results for model: {model} ")
                    if self.config.experiment.azure_ml.log_enabled:
                        mlflow.end_run(status="FAILED")
                # Update the parent model progress
                progress.update(models_task, advance=1)
        self.logger.info("Evaluation completed successfully")
