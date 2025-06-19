"""
Base class and decorator for implementing metrics.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Type, TypeVar, Callable
from numbers import Number
import inspect
import re

from model_evaluation_framework.generation_output import GenerationOutput

T = TypeVar("T", bound="BaseMetric")


def metric() -> Callable[[Type[T]], Type[T]]:
    """Class decorator for creating metrics."""

    def decorator(cls: Type[T]) -> Type[T]:
        validate_required_methods(cls, BaseMetric, ['compute', 'aggregate'])

        class MetricWrapper(BaseMetric):
            def __init__(self, config: Dict):
                super().__init__(config)

                # Validate config values
                missing_init_params = self._get_missing_config_params(inspect.signature(cls.__init__), config)
                if missing_init_params:
                    raise ValueError(f"Missing required init parameters for metric '{config['name']}': {', '.join(missing_init_params)}. Please review your config file.")

                # Validate config mapping
                missing_mapping_fields = self._get_missing_config_params(inspect.signature(cls.compute), config["mapping"])
                if missing_mapping_fields:
                    raise ValueError(f"{config['name']} metric mapping must include fields for compute method: {missing_mapping_fields}. Please review your config file.")
                
                # Validate mapping format (generator.X or dataset.X)
                valid_sources = ["generator", "dataset"]
                pattern = re.compile(rf"^({'|'.join(valid_sources)})\.[^\.]+$")
                for field, mapping in config["mapping"].items():
                    if not pattern.match(mapping):
                        raise ValueError(
                            f"'{mapping}' is an invalid mapping for field '{field}' in metric '{config['name']}': expected format 'generator.X' or 'data.X', "
                            f"depending on the source of the value."
                        )

                self.inner = cls(**self._get_parameters_from_config(inspect.signature(cls.__init__), config))

            def compute(self, generation_output: Dict) -> Dict[str, Any]:
                """Compute metric for generation output.

                Args:
                    generation_output: Dictionary containing generation results

                Returns:
                    Dictionary containing metric results
                """
                # Get mapped fields and compute metric
                fields = self._get_mapped_fields(generation_output)
                return self.inner.compute(**fields)

            def aggregate(self, scores: List[Dict[str, Any]]) -> Dict[str, Number]:
                """Delegate aggregation to inner metric instance."""
                return self.inner.aggregate(scores)

            def _get_missing_config_params(self, signature: inspect.Signature, config: Dict) -> set:
                """
                Returns set of required parameters that are missing from the config.
                Parameters with default values and **kwargs are ignored.

                Args:
                    signature: Function signature to check against
                    config: Config
                """
                required_params = [
                    param
                    for param, info in signature.parameters.items()
                    if param not in ["self", "return", "args", "kwargs"]
                    and info.default
                    == inspect.Parameter.empty  # skip parameters with default values
                    and info.kind != inspect.Parameter.VAR_KEYWORD  # skip **kwargs
                ]

                config_params = set(config.keys())
                return set(required_params) - config_params

            def _get_parameters_from_config(self, signature: inspect.Signature, config: Dict) -> dict:
                """
                Returns dictionary of parameters that exist in both function signature and config.

                Args:
                    signature: Function signature to check against
                    config: Config
                """
                config_params = set(config.keys())
                method_params = set(signature.parameters.keys())

                params = config_params.intersection(method_params)
                return {param: config[param] for param in params}

        MetricWrapper.__name__ = cls.__name__
        MetricWrapper.__doc__ = cls.__doc__
        return MetricWrapper

    def validate_required_methods(cls: Type[T], base_cls: Type, required_methods: List[str]) -> None:
        for method_name in required_methods:
            if not hasattr(cls, method_name) or getattr(cls, method_name) == getattr(base_cls, method_name):
                raise NotImplementedError(f"Class '{cls.__name__}' must implement the '{method_name}' method")

    return decorator


class BaseMetric(ABC):
    """Base class for all metrics."""

    def __init__(self, config: Dict):
        """Initialize metric with config.

        Args:
            config: Dictionary containing metric configuration

        Raises:
            ValueError: If config is invalid
        """
        self.name = config["name"]
        if "mapping" not in config:
            raise ValueError(f"{self.name} metric requires 'mapping' configuration")
        self.mapping = config["mapping"]

    @abstractmethod
    def compute(self, generation_output: Dict) -> Dict[str, Any]:
        """Calculate metric; implemented by concrete classes.

        Args:
            generation_output: Dictionary containing generation results

        Returns:
            Dictionary containing metric results
        """
        pass

    @abstractmethod
    def aggregate(self, scores: List[Dict[str, Any]]) -> Dict[str, Number]:
        """
        Aggregate a list of score dictionaries into a single dictionary.

        Combines the outputs of the `compute` method into an overall aggregated score.
        Subclasses must implement this method to define how multiple individual scores should
        be combined (e.g., averaging, summing, etc.).

        Args:
            scores: A list of dictionaries, each returned from the `compute` method for a single data record.

        Returns:
            A dictionary containing the aggregated score.
        """
        pass

    def _get_mapped_fields(self, generation_output: GenerationOutput) -> Dict:
        """Maps fields from generation output to metric inputs.

        Args:
            generation_output: Dictionary containing generation results

        Returns:
            Dictionary with mapped fields

        Raises:
            KeyError: If a required field is missing in the specified source
        """
        data = generation_output.to_dict()
        sources = {
            "generator": data.get("generator_output", {}),
            "dataset": data.get("record", {})
        }
        
        mapped_fields = {}
        for param, mapping in self.mapping.items():
            source, field = mapping.split(".", 1)
            try:
                mapped_fields[param] = sources[source][field]
            except KeyError:
                raise KeyError(
                    f"Field '{field}' not found in '{source}'. Please verify the mapping in the configuration for metric '{self.name}'"
                )
                
        return mapped_fields
