"""
Centralized logging configuration for the model evaluation framework.
"""
import logging
import os
from pathlib import Path
from rich.logging import RichHandler


def setup_logger(logger_name='model_evaluation', logs_path:str="logs") -> logging.Logger:
    """
    Set up and configure the logger for the model evaluation framework.
    
    Args:
        logger_name (str): Name of the logger. Default is 'model_evaluation'.
    
    Returns:
        Configured logger instance
    """
    # Create logger
    logger = logging.getLogger(logger_name)
    
    # Set log level from env variable or default to INFO
    log_level = os.environ.get('LOG_LEVEL', 'INFO').upper()
    logger.setLevel(log_level)
    
    # Create handlers
    # Rich Console handler
    console_handler = RichHandler(rich_tracebacks=True)
    console_handler.setLevel(log_level)
    
    # File handler
    log_dir = Path(os.environ.get("LOG_PATH", logs_path))
    log_dir.mkdir(exist_ok=True, parents=True) 
    file_handler = logging.FileHandler(log_dir / f'{logger_name}.log')
    file_handler.setLevel(log_level)
    
    # Create formatters and add it to handlers
    log_format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    formatter = logging.Formatter(log_format)
    console_handler.setFormatter(formatter)
    file_handler.setFormatter(formatter)
    
    # Add handlers to the logger
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    return logger
