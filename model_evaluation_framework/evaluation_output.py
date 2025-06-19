from dataclasses import dataclass
from typing import Any, Dict
from model_evaluation_framework.generation_output import GenerationOutput

@dataclass
class EvaluationOutput:
    """Class to represent the output of a model evaluation process."""
    
    generation: GenerationOutput
    metrics: Dict[str, Dict[str, Any]]
    system_metrics: Dict[str, Dict[str, Any]]
    metadata: Dict[str, Any]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert the EvaluationOutput instance to a dictionary."""
        output_dict = {
            **self.generation.to_dict(),
            "metrics": self.metrics,
            "system_metrics": self.system_metrics,
            "metadata": self.metadata
        }
        
        return output_dict
