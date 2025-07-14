"""
Base class and decorator for implementing metrics.
"""

import inspect
import re
from abc import ABC, abstractmethod
from numbers import Number
from typing import Any, Callable, Dict, List, Type, TypeVar, cast

from .decorator_helpers import (
    get_missing_config_params,
    get_parameters_from_config,
    validate_required_methods,
)
from .inference_output import InferenceOutput

T = TypeVar("T", bound="BaseMetric")


def metric() -> Callable[[Type[T]], Type[T]]:
    """Class decorator for creating metrics."""

    def decorator(cls: Type[T]) -> Type[T]:
        validate_required_methods(cls, BaseMetric, ['compute', 'aggregate'])

        class MetricWrapper(BaseMetric):
            def __init__(self, config: Dict, connections_registry: Dict[str, Any]):
                super().__init__(config, connections_registry)

                validate_metric_definition(config, cls)

                # Inject init params to the metric class
                cls_signature = inspect.signature(cls.__init__)
                init_params = get_parameters_from_config(cls_signature, config)
                if 'connections_registry' in cls_signature.parameters:
                    init_params['connections_registry'] = connections_registry

                self.inner = cls(**init_params)

            def compute(self, inference_output: Dict) -> Dict[str, Any]:
                """Delegate compute to inner metric instance."""
                # Get mapped fields and compute metric
                fields = self._get_mapped_fields(inference_output)
                return self.inner.compute(**fields)

            def aggregate(self, scores: List[Dict[str, Any]]) -> Dict[str, Number]:
                """Delegate aggregation to inner metric instance."""
                return self.inner.aggregate(scores)

        MetricWrapper.__name__ = cls.__name__
        MetricWrapper.__doc__ = cls.__doc__
        MetricWrapper.__module__ = cls.__module__
        MetricWrapper.__qualname__ = cls.__qualname__

        def validate_metric_definition(config: dict, cls: type) -> None:
            # Validate config values
            missing_init_params = get_missing_config_params(
                inspect.signature(cls.__init__), config)
            if missing_init_params:
                raise ValueError(
                    f"Missing required init parameters for metric '{config['name']}': {', '.join(missing_init_params)}. Please review your config file.")

            # Validate config mapping
            missing_mapping_fields = get_missing_config_params(
                inspect.signature(cls.compute), config["mapping"])
            if missing_mapping_fields:
                raise ValueError(
                    f"{config['name']} metric mapping must include fields for compute method: {missing_mapping_fields}. Please review your config file.")

            # Validate mapping format (model.X or dataset.X)
            valid_sources = ["model", "dataset"]
            pattern = re.compile(rf"^({'|'.join(valid_sources)})\.[^\.]+$")
            for field, mapping in config["mapping"].items():
                if not pattern.match(mapping):
                    raise ValueError(
                        f"'{mapping}' is an invalid mapping for field '{field}' in metric '{config['name']}': expected format 'model.X' or 'data.X', "
                        f"depending on the source of the value.")

        return cast(Type[T], MetricWrapper)
    return decorator


class BaseMetric(ABC):
    """Base class for all metrics."""

    def __init__(self, config: Dict, connections_registry: Dict[str, Any]):
        """Initialize metric with config.

        Args:
            config: Dictionary containing metric configuration
            connections_registry: Optional connections_registry

        Raises:
            ValueError: If config is invalid
        """
        self.name = config["name"]
        self.connections_registry = connections_registry
        self.test = "yuval"
        if "mapping" not in config:
            raise ValueError(
                f"{self.name} metric requires 'mapping' configuration")
        self.mapping = config["mapping"]

    @abstractmethod
    def compute(self, inference_output: Dict) -> Dict[str, Any]:
        """Calculate metric.

        Args:
            inference_output: Dictionary containing model inference results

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

    def _get_mapped_fields(self, inference_output: InferenceOutput) -> Dict:
        """Maps fields from inference output to metric inputs.

        Args:
            inference_output: Dictionary containing model inference results

        Returns:
            Dictionary with mapped fields

        Raises:
            KeyError: If a required field is missing in the specified source
        """
        data = inference_output.to_dict()
        sources = {
            "model": data.get("output", {}),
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
