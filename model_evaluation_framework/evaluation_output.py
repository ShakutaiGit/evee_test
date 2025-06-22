from dataclasses import dataclass
from typing import Any, Dict

from model_evaluation_framework.inference_output import InferenceOutput


@dataclass
class EvaluationOutput:
    """Class to represent the output of a model evaluation process."""

    inference_output: InferenceOutput
    metrics: Dict[str, Dict[str, Any]]
    system_metrics: Dict[str, Dict[str, Any]]
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Convert the EvaluationOutput instance to a dictionary."""
        output_dict = {
            **self.inference_output.to_dict(),
            "metrics": self.metrics,
            "system_metrics": self.system_metrics,
            "metadata": self.metadata
        }

        return output_dict
