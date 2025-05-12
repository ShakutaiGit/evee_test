"""
Core evaluator class for model evaluation.
"""
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import importlib
import yaml
from dotenv import load_dotenv

from model_evaluation_framework.base_generator import BaseGenerator
from model_evaluation_framework.connection import Connection
from model_evaluation_framework.logger import setup_logger
from model_evaluation_framework.base_metric import BaseMetric
from .config import Config
from itertools import product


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
        for generator in self.config.experiment.generators:
            self._register_generator(generator)
            
        # register connections
        self.connections_registry = {}
        self.logger.info("Registering connections")
        for connection in self.config.experiment.connections:
            self._register_connection(connection)
            
        # register metrics
        self.metrics_registry = {}
        self.logger.info("Registering metrics")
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
            
            # Replace connection name with actual Connection
            if metric_dict.get('connection'):
                connection = self.connections_registry.get(metric_dict['connection'])
                metric_dict["connection"] = connection

            metric_instance = self._load_metric(metric_dict)
            
            # Add metric to registry
            self.metrics_registry[metric_name] = metric_instance
            self.logger.debug(f"Metric {metric_name} registered successfully")
        except Exception as e:
            error_msg = f"Failed to register metric {metric_dict['name'] if 'name' in metric_dict else 'unknown'}: {str(e)}"
            self.logger.error(error_msg)
            raise

    def _register_connection(self, connection: Dict) -> Connection:
        """Register a connection by key.

        Args:
            connection_key: Key to access the connection in the configuration

        Returns:
            Connection object
        """
        self.connections_registry[connection.name] = Connection(
            name=connection.name, 
            connection_type=connection.connection_type, 
            endpoint=connection.endpoint, 
            api_key=connection.api_key, 
            deployment=connection.deployment, 
            api_version=connection.api_version)
        
        return self.connections_registry[connection.name]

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
        self.generators_registry[generator.entry_point] = { "model": generator_model, "config": generator, "args": generator_args }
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
            self.logger.error(error_msg)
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
