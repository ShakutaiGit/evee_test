from abc import ABC, abstractmethod
from typing import Any, Dict

from dotenv import load_dotenv

from model_evaluation_framework.connection import Connection
from model_evaluation_framework.logger import setup_logger


class BaseGenerator(ABC):
    def __init__(self):
        """
        Initialize the BaseGenerator.
        """
        # Load environment variables from .env file
        load_dotenv(verbose=True)
        
        # Set up the logger for this class
        self.logger = setup_logger(self.__class__.__module__)
    
    @abstractmethod
    def generate(self, input: Dict[str, Any], connection: Connection, **kwargs) -> Dict[str, Any]:
        """
        An abstract method for generating data based on input, connection and additional hyper-parameters.
        

        Returns:
            dict: Generated data.
        """
        pass