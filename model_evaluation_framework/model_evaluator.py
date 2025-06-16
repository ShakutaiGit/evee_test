"""
Core evaluator class for model evaluation.
"""
import importlib
from abc import ABC, abstractmethod
from itertools import product
from pathlib import Path
from typing import Any, Callable, Dict, List

import yaml
from dotenv import load_dotenv

from model_evaluation_framework.base_generator import BaseGenerator
from model_evaluation_framework.base_metric import BaseMetric
from model_evaluation_framework.logger import setup_logger

from .config import Config


class ModelEvaluator(ABC):
    """Main evaluator class for assessing generative models."""

    def __init__(self, config_path: str = 'config.yaml'):
        """Initialize the evaluator with optional config path.

        Args:
            config_path: Path to configuration YAML file
        """
        # Load environment variables from .env file
        load_dotenv(verbose=True)
                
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
            None
        """
        self.logger.debug(f"Registering generator: {generator.entry_point}")
        
        # Load the generator function from the entry point
        generator_model = self._load_generator(generator)
        
        # Generate all combinations of arguments for the generator
        generator_args = self._generate_args_combinations(generator)
        
        # Add generator to self.generators_registry
        self._add_simplified_names(generator_args)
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
    
    def _add_simplified_names(self, configs):
        """
        Generates a unique, simplified name for each config based on the values that differ between them. 
        This name is later used to display human-readable run names.

        Example:
        Given the following configs:
            {"prompt": "prompt1", "temp": 1, "limit": 100}
            {"prompt": "prompt2", "temp": 1, "limit": 100}

        The method will add the following "_simplified_name" field:
            "_simplified_name": "prompt1" for the first config
            "_simplified_name": "prompt2" for the second config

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
            simplified_name = "_".join(values)
            config['_simplified_name'] = simplified_name 
        return configs

    @abstractmethod
    def _load_dataset(self, dataset_key: str) -> Any:
        """Load dataset by key from the configuration.
        Args:
            dataset_key: Key to access the dataset in the configuration

        Returns:
            Loaded dataset
        """
        # Implement dataset loading logic here
        pass

    @abstractmethod
    def evaluate(self, **kwargs: Any) -> Dict[str, Any]:
        """Evaluate the model output based on configured metrics.

        Args:
            model_output: The output from the model to evaluate
            **kwargs: Additional evaluation parameters

        Returns:
            Dictionary containing evaluation results
        """
        pass
