from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class GenerationOutput:
    """Class to represent the output of a model generation process."""
    
    generator_output: Any  # The generated model output
    generator_name: str  # Name of the generator used
    connection_name: str  # Name of the connection used 
    record: Dict[str, Any]  # The input record
    args: Dict[str, Any]  # Additional arguments used
    error: str = None # Optional error message if generation fails
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert the GenerationOutput instance to a dictionary."""
        return {
            "generator_output": self.generator_output,
            "generator_name": self.generator_name,
            "connection_name": self.connection_name,
            "record": self.record,
            "args": self.args,
            "error": self.error
        } 
