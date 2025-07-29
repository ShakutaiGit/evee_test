import os
import re
import yaml
from typing import Any, Dict


class Config:
    """A generic configuration class that converts dictionary to object attributes."""
    
    @staticmethod
    def _resolve_env_vars(value: str) -> str:
        """Replace ${VAR} or ${VAR:default} patterns with environment variable values.
        
        Args:
            value: String potentially containing environment variable references
            
        Returns:
            String with environment variables replaced with their values or defaults
            
        Raises:
            ValueError: If referenced environment variable is not found and no default provided
        """
        pattern = r'\${([^}:]+)(?::([^}]*))?\}'
        matches = re.finditer(pattern, value)
        
        for match in matches:
            env_var = match.group(1)
            default_value = match.group(2) if match.group(2) is not None else None
            env_value = os.environ.get(env_var)
            
            if env_value is None:
                if default_value is not None:
                    env_value = default_value
                else:
                    raise ValueError(f"Environment variable '{env_var}' not found")
            
            value = value.replace(match.group(0), env_value)
        
        return value
    
    @staticmethod
    def _parse_env_value(value: str) -> Any:
        """Parse environment variable value to appropriate Python type using YAML.
        
        Uses YAML parsing to convert string values to appropriate Python types:
        - Empty strings become None
        - YAML scalars (booleans, integers, floats, null)
        - YAML sequences (lists)
        - YAML mappings (dictionaries)
        - String fallback for everything else
        
        Args:
            value: String value from environment variable
            
        Returns:
            Parsed value in appropriate Python type
        """
        if not isinstance(value, str):
            return value
        
        # Handle empty strings as None
        if value.strip() == "":
            return None
            
        try:
            # Use yaml.safe_load to parse the value
            parsed = yaml.safe_load(value)
            # If yaml.safe_load returns the same string, it means it's just a plain string
            # In YAML, unquoted strings that don't match special patterns remain as strings
            return parsed
        except (yaml.YAMLError, ValueError):
            # If YAML parsing fails, return as string
            return value

    def __init__(self, config_dict: Dict[str, Any]) -> None:
        """Initialize Config with a dictionary.
        
        Args:
            config_dict: Dictionary containing configuration
            
        Raises:
            ValueError: If config_dict is not a dictionary
        """
        if not isinstance(config_dict, dict):
            raise ValueError("config_dict must be a dictionary")
            
        for key, value in config_dict.items():
            processed_value = self._process_value(value)
            setattr(self, key, processed_value)
            
    def _process_value(self, value: Any) -> Any:
        """Process a configuration value, handling nested structures.
        
        Args:
            value: Value to process
            
        Returns:
            Processed value
        """
        if isinstance(value, str) and '${' in value and '}' in value:
            resolved = self._resolve_env_vars(value)
            # If the entire string was an env var substitution, parse it with YAML
            if resolved != value and not ('${' in resolved and '}' in resolved):
                return self._parse_env_value(resolved)
            return resolved
        if isinstance(value, dict):
            return Config(value)
        if isinstance(value, list):
            return [self._process_value(item) for item in value]
        return value
    
    def __getitem__(self, key: str) -> Any:
        """Allow dictionary-style access with nested key support.
        
        Supports dot notation for nested access and numeric indices for arrays.
        Example:
            config["experiment.name"]  # Access nested dictionary
            config["experiment.connections.0.name"]  # Access array element
        
        Args:
            key: The configuration key to access, can use dot notation for nested access
            
        Returns:
            The value associated with the key
            
        Raises:
            KeyError: If the key doesn't exist or path is invalid
            IndexError: If array index is out of range
        """
        parts = key.split('.')
        current = self
        
        for part in parts:
            if isinstance(current, list):
                if not part.isdigit():
                    raise KeyError(f"Invalid array index: {part}")
                index = int(part)
                if not 0 <= index < len(current):
                    raise IndexError(f"Array index out of range: {index}")
                current = current[index]
            elif isinstance(current, Config):
                try:
                    current = getattr(current, part)
                except AttributeError:
                    raise KeyError(f"Key not found: {part}")
            else:
                raise KeyError(f"Cannot access '{part}' in non-Config object")
        
        return current
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert Config object back to dictionary.
        
        Returns:
            Dictionary representation of the config
        """
        result = {}
        for key, value in self.__dict__.items():
            if isinstance(value, Config):
                result[key] = value.to_dict()
            elif isinstance(value, list):
                result[key] = [
                    item.to_dict() if isinstance(item, Config) else item 
                    for item in value
                ]
            else:
                result[key] = value
        return result
