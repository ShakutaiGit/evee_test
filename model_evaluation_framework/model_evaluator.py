"""
Core evaluator class for model evaluation.
"""
import hashlib
import importlib
import json
import os
import re
import time
from abc import ABC
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from itertools import product
from pathlib import Path
import threading
from typing import Any, Callable, Dict, List

import pandas as pd
import yaml
import hashlib
import json
import re
import pandas as pd
import os
import time

from dotenv import load_dotenv
from tqdm.rich import tqdm

from model_evaluation_framework.base_generator import BaseGenerator
from model_evaluation_framework.base_metric import BaseMetric
from model_evaluation_framework.results_analyzer import ResultsAnalyzer
from model_evaluation_framework.evaluation_output import EvaluationOutput
from model_evaluation_framework.generation_output import GenerationOutput
from model_evaluation_framework.metrics_logger import MetricsLogger

from model_evaluation_framework.logger import setup_logger
from model_evaluation_framework.metrics_logger import MetricsLogger
from model_evaluation_framework.results_analyzer import ResultsAnalyzer

from .config import Config


class ModelEvaluator(ABC):
    """Main evaluator class for assessing generative models."""
    _FILE_NAME_LENGTH_LIMIT = 240

    def __init__(self, config_path: str = 'config.yaml', env_path: str = '.env'):
        """Initialize the evaluator with optional config path.

        Args:
            config_path: Path to configuration YAML file
        """
        # Load environment variables from .env file
        load_dotenv(dotenv_path=env_path, verbose=True)
                
        # setup logger
        self.logger = setup_logger(self.__class__.__module__)
        
        # Load configuration 
        self.config = self._load_config(config_path)
        
        # register generators
        self.generators_registry = {}
        self.logger.info("Initializing model evaluator with configuration")
        if not self.config.experiment.generators:
            self.logger.warning("No generators found in configuration. Proceeding without generators.")
        else:
            for generator in self.config.experiment.generators:
                self._register_generator(generator)
                
        # register connections
        self.connections_registry = {}
        self.logger.info("Initializing model evaluator with connections")
        if not self.config.experiment.connections:
            self.logger.warning("No connections found in configuration. Proceeding without connections.")
        else:
            for connection in self.config.experiment.connections:
                self.connections_registry[connection.name] = connection
                
        # register metrics
        self.metrics_registry = {}
        self.logger.info("Registering metrics")
        if not self.config.experiment.metrics:
            self.logger.warning("No metrics found in configuration. Proceeding without metrics.")
        else:
            for metric in self.config.experiment.metrics:
                self._register_metric(metric)
                
        self._current_dir = Path(os.getcwd())
        self._current_experiment_dir = self._create_experiment_dir()
        self.metrics_logger = MetricsLogger(
            metrics_registry=self.metrics_registry,
            output_dir=self._current_experiment_dir,
            experiment_name=self.config.experiment.name,
            log_to_aml=self.config.experiment.log_metrics_to_azure_ml
        )
        
        # Initialize a lock map for thread safety when saving results
        self.lock_map = {}
        self.lock_map_guard = threading.Lock()

    def _register_metric(self, metric: Dict) -> None:
        """Register a metric from configuration.

        Args:
            metric: Metric configuration dictionary
        """
        try:
            metric_dict = metric.to_dict()
            metric_name = metric_dict['name']
            self.logger.debug(f"Registering metric: {metric_name}")

            if self.metrics_registry.get(metric_name):
                raise ValueError(f"Metric {metric_name} is already registered. Each metric must have a unique name.")
            
            # Replace the connections section in the metric config with connection objects
            if metric_dict.get("connections"):
                for key, value in metric_dict["connections"].items():
                    connection = self.connections_registry.get(value)
                    metric_dict[key] = connection

                del metric_dict["connections"]

            metric_instance = self._load_metric(metric_dict)
            
            # Add metric to registry
            self.metrics_registry[metric_name] = metric_instance
            self.logger.debug(f"Metric {metric_name} registered successfully")
        except Exception:
            self.logger.exception(f"Failed to register metric {metric_dict['name'] if 'name' in metric_dict else 'unknown'}")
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
        
        with open(config_path, "r") as f:
            config_dict = yaml.safe_load(f)
            self.logger.info("Configuration loaded successfully")
            return Config(config_dict)
    
    def _register_generator(self, generator: Dict) -> BaseGenerator:
        """Register a generator function by key.


        Args:
            generator: generator configuration dictionary

        Returns:
            Loaded generator function
        """
        self.logger.debug(f"Registering generator: {generator.entry_point}")
        
        # Load the generator function from the entry point
        generator_model = self._load_generator(generator)
        
        # Generate all combinations of arguments for the generator
        generator_args = self._generate_args_combinations(generator)
        
        # Add generator to self.generators_registry
        self._add_simplified_name_suffix(generator_args)
        self.generators_registry[generator.name] = { "model": generator_model, "config": generator, "args": generator_args }
        self.logger.info(f"Generator {generator.entry_point} registered successfully")
    
    def _load_generator(self, generator: Dict) -> tuple[Callable, Any]:
        """Load generator by key from the configuration.

        Args:
            generator: generator configuration dictionary

        Returns:
            Loaded generator function
            
        Raises:
            ValueError: If generator not found in configuration
            ImportError: If module or function cannot be imported
        """
        
        self.logger.debug(f"Loading generator: {generator.entry_point}")
        # Split into module path and function name
        module_parts = generator.entry_point.split('.')
        function_name = module_parts[-1]
        module_path = '.'.join(module_parts[:-1])
        
        # Import the module, get the function and call it
        # with the provided arguments
        try:
            module = importlib.import_module(module_path)
            generator_func = getattr(module, function_name)
            return generator_func()
        except (ImportError, AttributeError) as e:
            error_msg = f"Failed to load generator from {generator.entry_point}: {str(e)}"
            self.logger.exception(error_msg)
            raise ImportError(error_msg)

    def _load_metric(self, metric_config: Dict) -> BaseMetric:
        """Load a custom metric by configuration.

        Args:
            metric_config: Metric Config
            
        Returns:
            Initialized metric instance
            
        Raises:
            ValueError: If entry_point is missing
            ImportError: If module or class cannot be imported
        """
        if 'entry_point' not in metric_config:
            raise ValueError(f"Metric {metric_config['name']} requires 'entry_point' configuration")

        try:
            # Load custom metric class from entry_point
            module_parts = metric_config['entry_point'].split('.')
            class_name = module_parts[-1]
            module_path = '.'.join(module_parts[:-1])
            
            module = importlib.import_module(module_path)
            metric_class = getattr(module, class_name)
            
            if not issubclass(metric_class, BaseMetric):
                raise ValueError(
                    f"Metric class {class_name} must inherit from BaseMetric"
                )
            
            return metric_class(metric_config)
            
        except (ImportError, AttributeError) as e:
            raise ImportError(f"Failed to load metric {metric_config['name']}: {str(e)}")

    def _generate_args_combinations(self, generator_config: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Generate all combinations of arguments for the generator.

        Args:
            generator_config: Configuration dictionary for the generator

        Returns:
            List of dictionaries containing all combinations of arguments (Cartesian product)
        """
        # Convert args to list of dictionaries 
        arg_dicts = []
        for arg in generator_config.args:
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
            combination = dict(zip(keys, values))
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
    
    def _add_simplified_name_suffix(self, configs):
        """
        Generates a unique, simplified name for each config based on the values that differ between them. 
        This name is later used to display human-readable run names.

        Example:
        Given the following configs:
            {"prompt": "prompt1", "temp": 1, "limit": 100}
            {"prompt": "prompt2", "temp": 1, "limit": 100}

        The method will add the following "__simplified_name_suffix" field:
            "__simplified_name_suffix": "prompt1" for the first config
            "__simplified_name_suffix": "prompt2" for the second config

        In this case, the only field that differs between the configs is "prompt," so the simplified names are based on that field.
        """
        if not configs:
            return []   
        # Identify keys that vary across configs
        varying_keys = set()
        for key in configs[0].keys():
            values = set()
            for config in configs:
                value = config.get(key)
                value = value if not isinstance(
                    value, dict) else self._flatten_dict_values(value)
                values.add(value)
            if len(values) > 1:
                varying_keys.add(key)   
        # Generate identifiers and inject name and identifier
        for config in configs:
            values = []
            for key in sorted(varying_keys):
                value = config.get(key)
                value = str(value) if not isinstance(
                    value, dict) else self._flatten_dict_values(value)
                values.append(value)
            simplified_name_suffix = "_".join(values)
            config['__simplified_name_suffix'] = simplified_name_suffix 
        return configs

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
    
    def _evaluate_record(self, record: Dict[str, Any], generator_name: str, generator_model: Any, **kwargs) -> EvaluationOutput:
        """Generate output for a record and compute its metrics.

        Args:
            record: Record to evaluate
            generator_name: Name of the generator to use
            generator_model: Generator model to use for evaluation (object)
            kwargs: Additional arguments for the generator model
            
        Returns:
            EvaluationOutput containing generation output and computed metrics
        """
        start_time = time.perf_counter()
        generation_output = self._generate_record(record, generator_name, generator_model, **kwargs)
        response_time_ms = (time.perf_counter() - start_time) * 1000
        
        metrics = self._compute_metrics(generation_output)
        system_metrics = {"response_time" : {"response_time_ms": response_time_ms}}
        
        return EvaluationOutput(
            generation=generation_output,
            metrics=metrics,
            system_metrics=system_metrics,
            metadata={"experiment_version": self.config.experiment.version}
        )
        
    def _generate_unique_run_id(self, generator_name: str, args: Dict[str, Any]) -> str:
        """Generate a unique run ID for the evaluation.

        Returns:
            Unique run ID
        """
        suffix = args["__simplified_name_suffix"]

        remaining_chars = self._FILE_NAME_LENGTH_LIMIT - len(generator_name)
        if remaining_chars < 0:
            generator_name = generator_name[:self._FILE_NAME_LENGTH_LIMIT]
            remaining_chars = 0

        if len(suffix) > remaining_chars:
            # If suffix is too long, replace it with an 8 character hash
            json_str = json.dumps(args, sort_keys=True, separators=(',', ':'))
            suffix = hashlib.blake2b(json_str.encode(), digest_size=4).hexdigest()
        
        suffix = f"_{suffix}" if suffix else ""
        run_id = f"{generator_name}{suffix}"

        # clean to ensure valid file name
        return re.sub(r'[/:*?"<>|]', '_', run_id)
    
    def _encode_experiment_name(self, experiment_name: str) -> str:
        """Encode the experiment name to be used in the file name.

        Args:
            experiment_name: Name of the experiment
        Returns:
            Encoded experiment name
        """
        # Replace spaces with underscores and remove special characters
        return re.sub(r'[/\\:*?"<>|\s]', '_', experiment_name.lower())

    def _get_lock(self, key) -> threading.Lock:
        with self.lock_map_guard:
            if key not in self.lock_map:
                self.lock_map[key] = threading.Lock()
            return self.lock_map[key]
    
    def _save_evaluation_result(self, evaluation_output: EvaluationOutput) -> None:
        """Save the evaluation results to a file.

        Args:
            evaluation_output: Evaluation output object containing the generation result and metrics
        """
        unique_run_id = self._generate_unique_run_id(
            generator_name=evaluation_output.generation.generator_name,
            args=evaluation_output.generation.args
        )
        
        # ensure the output directory exists
        output_path = self._current_experiment_dir / f"{unique_run_id}.jsonl"
        self.logger.debug(f"Output path: {output_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save the result to a file
        try:
            with self._get_lock(str(output_path)):
                with open(output_path, "a") as f:
                    output_dict = evaluation_output.to_dict()
                    f.write(json.dumps(output_dict) + "\n")
            self.logger.debug(f"Successfully saved evaluation result to {output_path}")
        except Exception:
            self.logger.exception("Failed to save generation result")
            raise

    def log_metric_results(self) -> None:
        """Log metric results using the metrics logger."""
        self.logger.info("Analyzing and logging results...")
        results_analyzer = ResultsAnalyzer(self.metrics_registry)

        result_paths = list(self._current_experiment_dir.glob("*.jsonl"))
        for path in result_paths:
            try:
                analyzed_results = results_analyzer.analyze_results(path)
                self.metrics_logger.log_results(analyzed_results, path)
            except Exception:
                self.logger.exception(f"Failed to analyze and log results for: {path}")

            
    def _compute_metrics(self, generation_output: GenerationOutput) -> Dict[str, Dict[str, Any]]:
        """Compute all registered metrics for a generation output.
        
        Args:
            generation_output: The generation output to compute metrics for
            
        Returns:
            Dictionary of metric results {'metric_name': {'score': value, ...}}
        """
        self.logger.debug(f"Computing metrics for generation output: {generation_output.to_dict()}")
            
        metric_results = {}
        
        for metric_name, metric in self.metrics_registry.items():
            try:
                self.logger.debug(f"Computing metric: {metric_name}")
                result = metric.compute(generation_output)
                metric_results[metric_name] = result
            except Exception:
                metric_results[metric_name] = None
                self.logger.exception(f"Failed to compute metric {metric_name} for generation output: {generation_output.to_dict()}")
              
        return metric_results

    def _generate_record(self, record: Dict[str, Any], generator_name: str, generator_model: Any, **kwargs) -> Dict[str, Any]:
        """Evaluate a single record using the specified generator and args combination.

        Args:
            record: Record to evaluate
            generator_name: Name of the generator to use
            generator_model: Generator model to use for evaluation (object)
            kwargs: Additional arguments for the generator model
        Returns:
            Evaluation result for the record
        """
        try:
            generator_output = generator_model.generate(input=record, connections_registry=self.connections_registry, **kwargs)
            self.logger.debug(f"Generated output: {generator_output}")
        except Exception:
            self.logger.exception(f"Generation failed for {generator_name} with args {kwargs}")
            raise
        
        return GenerationOutput(
            generator_output=generator_output,
            generator_name=generator_name,
            record=record,
            args=kwargs)
    
    def load_dataset(self, dataset_config) -> pd.DataFrame:
            """Return dataset as a pandas DataFrame.

            Args:
                dataset_config: Dataset configuration object

            Returns:
                pd.DataFrame: Loaded dataset as a pandas DataFrame
            """
            
            
            dataset_path = self._current_dir / dataset_config.path
            self.logger.debug(f"Loading dataset: {dataset_config.name} of type {dataset_config.type} from path: {dataset_path}")
            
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
            except Exception as e:
                self.logger.exception(f"Failed to load dataset {dataset_config.name}")
                raise


    def evaluate(self, dataset: pd.DataFrame) -> None:
        """Evaluate all records using registered generators, connections and metrics.
        
        Args:
            dataset: DataFrame containing records to evaluate
        """        # Initialize list to store all futures
        all_futures = []
        
        # Calculate total number of tasks for progress bar
        total_tasks = len(dataset) * sum(len(self.generators_registry[generator]["args"]) for generator in self.generators_registry)
        
        # Create progress bar
        progress_bar = tqdm(total=total_tasks, desc="✨ Evaluating records", unit="record")

        # Create a thread pool for concurrent processing
        raw_max_workers = getattr(self.config.experiment, 'max_workers', None)
        max_workers = int(raw_max_workers) if raw_max_workers != "" else None
        self.logger.debug(f"Creating thread pool for concurrent processing with max workers set to: {max_workers}")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit a task to the executor for every combination of generator and record in the dataset
            for generator in self.generators_registry.keys():
                generator_model = self.generators_registry[generator]["model"]
                generator_args_combinations = self.generators_registry[generator]["args"]

                for generator_args in generator_args_combinations:
                    for row in dataset.itertuples(index=False):
                        self.logger.debug(f"Submitting evaluation task for record with generator: {generator}, and args: {generator_args}")
                        future = executor.submit(
                            self._evaluate_record,
                            record=row._asdict(),
                            generator_name=generator,
                            generator_model=generator_model,
                            **generator_args
                        )
                        all_futures.append(future)

            # Wait for all futures to complete with progress bar
            for future in as_completed(all_futures):
                try:
                    evaluation_output = future.result()
                    self.logger.debug(f"Evaluation result: {evaluation_output}")
                    self._save_evaluation_result(evaluation_output)
                    progress_bar.update(1)
                except Exception:
                    self.logger.exception("Error during evaluation")

        progress_bar.close()

        self.logger.info("Evaluation completed successfully")
