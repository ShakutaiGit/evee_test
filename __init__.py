"""
model_evaluator - A package for evaluating generative models

Contains main evaluation functionality.
"""

from .config import Config
from .local_model_evaluator import LocalModelEvaluator
from .azureml_model_evaluator import AzureMLModelEvaluator
from .model_evaluator import ModelEvaluator
from .connection import Connection
from .base_generator import BaseGenerator
from .logger import setup_logger

__version__ = "0.1.0"
__all__ = ["ModelEvaluator", "Connection", "Config", "LocalModelEvaluator", "AzureMLModelEvaluator", "BaseGenerator", "setup_logger"]
