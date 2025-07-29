"""
Logging configuration using Rich for enhanced output formatting.
"""

import os
import logging
from rich.logging import RichHandler
from rich.console import Console


def setup_logger(name: str = __name__, log_level: str = None) -> logging.Logger:
    """
    Set up and configure a Rich logger.
    
    Args:
        name: Logger name (typically __name__ from calling module)
        log_level: Log level string (DEBUG, INFO, WARNING, ERROR, CRITICAL)
                  If None, uses LOG_LEVEL environment variable or defaults to INFO
    
    Returns:
        Configured logger instance
    """
    # Determine log level
    if log_level is None:
        log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    else:
        log_level = log_level.upper()
    
    # Create console for Rich
    console = Console()
    
    # Configure logging with Rich handler
    logging.basicConfig(
        level=log_level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
        force=True  # Override any existing configuration
    )
    
    # Create and return logger
    logger = logging.getLogger(name)
    
    return logger


def get_logger(name: str = __name__) -> logging.Logger:
    """
    Get a logger instance. If logging hasn't been configured yet, 
    it will be set up with default settings.
    
    Args:
        name: Logger name (typically __name__ from calling module)
    
    Returns:
        Logger instance
    """
    # Check if logging has been configured
    root_logger = logging.getLogger()
    if not root_logger.handlers or not any(isinstance(h, RichHandler) for h in root_logger.handlers):
        # Setup logging if not already configured
        setup_logger()
    
    return logging.getLogger(name)
