"""
model_evaluator - A package for evaluating generative models

Contains main evaluation functionality.
"""

from .config import Config
from .model_evaluator import ModelEvaluator
from .base_generator import BaseGenerator
from .logger import setup_logger

__version__ = "0.1.0"
__all__ = ["ModelEvaluator", "Config", "BaseGenerator", "setup_logger"]
