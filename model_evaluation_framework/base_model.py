import inspect
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, cast, Type, TypeVar

from dotenv import load_dotenv

from model_evaluation_framework.logger import setup_logger
from model_evaluation_framework.decorator_helpers import (
    get_missing_config_params,
    get_parameters_from_config,
    validate_required_methods
)

T = TypeVar("T", bound="BaseModel")

def model() -> Callable[[Type[T]], Type[T]]:
    """Class decorator for creating models."""

    def decorator(cls: Type[T]) -> Type[T]:
        validate_required_methods(cls, BaseModel, ['infer'])

        class ModelWrapper(BaseModel):
            def __init__(self, config: Dict, connections_registry: Dict[str, Any]):
                super().__init__(connections_registry)
                
                # Validate required parameters are present
                cls_signature = inspect.signature(cls.__init__)
                missing_init_params = get_missing_config_params(cls_signature, config)
                if missing_init_params:
                    raise ValueError(f"Missing required init parameters for model '{cls.__name__}': {', '.join(missing_init_params)}. Please review your config file.")

                # Inject init params to the model class 
                init_params = get_parameters_from_config(cls_signature, config)
                if 'connections_registry' in cls_signature.parameters:
                    init_params['connections_registry'] = connections_registry
                
                self.inner = cls(**init_params)

            def infer(self, input: Dict[str, Any]) -> Dict[str, Any]:
                """Delegate infer to inner model instance."""
                return self.inner.infer(input)

        ModelWrapper.__name__ = cls.__name__
        ModelWrapper.__doc__ = cls.__doc__
        ModelWrapper.__module__ = cls.__module__
        ModelWrapper.__qualname__ = cls.__qualname__

        return cast(Type[T], ModelWrapper)
    return decorator

class BaseModel(ABC):
    def __init__(self, connections_registry: Dict[str, Any]):
        """
        Initialize the BaseModel.
        """
        # Load environment variables from .env file
        load_dotenv(verbose=True)
        
        self.connections_registry = connections_registry

        # Set up the logger for this class
        self.logger = setup_logger(self.__class__.__module__)

    @abstractmethod
    def infer(self, input: Dict[str, Any]) -> Dict[str, Any]:
        """
        An abstract method for performing inference using a model, based on the given input and optional parameters.

        Returns:
            dict: Inference result.
        """
        pass
