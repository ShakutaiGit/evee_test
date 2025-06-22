"""
model_evaluator - A package for evaluating AI models

Contains main evaluation functionality.
"""

from .base_model import BaseModel
from .config import Config
from .logger import setup_logger
from .model_evaluator import ModelEvaluator

__version__ = "0.1.0"
__all__ = ["ModelEvaluator", "Config", "BaseModel", "setup_logger"]
