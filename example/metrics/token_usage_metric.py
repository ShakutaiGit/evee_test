from typing import Any, Dict, List
import numpy as np
from model_evaluation_framework.base_metric import metric
from model_evaluation_framework.logger import setup_logger

@metric()
class TokenUsageMetric:
    """Metric to track and aggregate token usage from generation outputs."""

    def __init__(self):
        self.logger = setup_logger(self.__class__.__module__)

    def compute(self, token_usage) -> Dict[str, Any]:
        if not token_usage:
            raise ValueError("token_usage cannot be empty")

        if not isinstance(token_usage, dict):
            raise ValueError("token_usage must be a dictionary")

        for key, value in token_usage.items():
            if not isinstance(value, int):
                raise ValueError(f"Invalid value for key '{key}': expected int, got {type(value).__name__}")
        
        return token_usage

    def aggregate(self, scores: List[Dict[str, float]]) -> Dict[str, float]:
        result = {}
        if not scores:
            return result

        keys = scores[0].keys()
        for key in keys:
            values = [score[key] for score in scores]
            result[f"{key}_mean"] = float(np.mean(values))
            result[f"{key}_sum"] = float(np.sum(values))

        return result
