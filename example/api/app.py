"""
FastAPI application for serving the question answering with generation model.
"""

import importlib
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from functools import lru_cache
import yaml
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware

from evee.base_model import BaseModel

from api.config import Config
from api.question_request import QuestionRequest
from api.question_response import QuestionResponse
from api.health_response import HealthResponse
from api.logging_config import setup_logger



# Configuration constants
DEFAULT_CONFIG_FILE = "config.yaml"
DEFAULT_ENV_FILE = ".env"
DEFAULT_LOG_LEVEL = "info"

# Configure Rich logging
logger = setup_logger(__name__, os.getenv("LOG_LEVEL", DEFAULT_LOG_LEVEL))

class AppState:
    """Application state container for configuration and model instances."""
    
    def __init__(self):
        self.config: Config = None
        self.model_instance = None
        self._initialized = False
    
    def initialize(self):
        """Initialize the app state with configuration and model."""
        if self._initialized:
            return
            
        try:
            self.config = self._load_configuration()
            self.model_instance = self._initialize_model()
            self._initialized = True
            logger.info("Application state initialized successfully")
        except Exception:
            logger.exception("Failed to initialize application state")
            raise

    def _load_configuration(self) -> Config:
        """Load the API configuration."""
        env_file = Path(DEFAULT_ENV_FILE)

        if env_file.exists():
            load_dotenv(env_file, verbose=True)
            
        # Get configuration file path
        config_path = Path(os.getenv("API_CONFIG", DEFAULT_CONFIG_FILE))            

        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")

        with open(config_path, 'r') as file:
            content = file.read()
        
        # Parse YAML
        config = yaml.safe_load(content)
        
        return Config(config)

    def _load_class(self, entry_point: str):
            """Dynamically load and instantiate a class from entry point.

            Args:
                entry_point: Full module path to class

            Returns:
                class
            """
            try:
                module_parts = entry_point.split('.')
                class_name = module_parts[-1]
                module_path = '.'.join(module_parts[:-1])

                module = importlib.import_module(module_path)
                cls = getattr(module, class_name)

                if not issubclass(cls, BaseModel):
                    raise ValueError(f"Class {class_name} must inherit from {BaseModel.__name__}")

                return cls
            except (ImportError, AttributeError) as e:
                raise ImportError(f"Failed to load class from {entry_point}: {str(e)}")
        
    def _initialize_model(self):
        """Initialize the model based on configuration."""
        if not self.config:
            raise RuntimeError("Configuration not loaded")
        
        try:
            # Get model configuration
            model_config = self.config.model
            if not model_config:
                raise ValueError("Model configuration not found")
            
            # Load connections
            connections_registry = {}
            for connection in self.config.connections:
                connections_registry[connection.name] = connection

            # Load model class
            entry_point = model_config.entry_point
            if not entry_point:
                raise ValueError("Model entry_point not specified in configuration")
            
            model_class = self._load_class(entry_point)
            logger.info(f"Loaded model class: {model_class.__name__}")
            
            # Get model parameters
            parameters = model_config.parameters.to_dict()

            # Create model instance
            model_instance = model_class(parameters, connections_registry)
            
            logger.info("Model initialized successfully")
            return model_instance
        except Exception:
            logger.exception("Failed to initialize model")
            raise

@lru_cache()
def get_app_state() -> AppState:
    """Get singleton app state instance."""
    state = AppState()
    state.initialize()
    return state

def get_config(app_state: Annotated[AppState, Depends(get_app_state)]) -> Config:
    """Dependency to get the config instance."""
    if app_state.config is None:
        logger.error("Configuration not loaded")
        raise HTTPException(status_code=503)
    return app_state.config

def get_model(app_state: Annotated[AppState, Depends(get_app_state)]):
    """Dependency to get the model instance."""
    if app_state.model_instance is None:
        logger.error("Model not initialized")
        raise HTTPException(status_code=503)
    return app_state.model_instance

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan context manager."""
    # Startup
    logger.info("Starting up the application...")
    # Initialize the singleton instance during startup
    get_app_state()
    yield
    # Shutdown
    logger.info("Shutting down the application...")

def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    # Initialize app state to get configuration
    app_state = get_app_state()
    api_config = app_state.config.api

    # Create FastAPI app with enhanced OpenAPI documentation
    app = FastAPI(
        title=api_config.name,
        description=api_config.description,
        version=api_config.version,
        lifespan=lifespan,
        docs_url="/docs",  # Swagger UI
        redoc_url="/redoc",  # ReDoc documentation
        openapi_url="/openapi.json",  # OpenAPI schema
        servers=[
            {
                "url": "http://localhost:8000",
                "description": "Development server"
            }
        ]
    )
    
    # Configure CORS
    cors_config = api_config.cors
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_config.allow_origins,
        allow_credentials=cors_config.allow_credentials,
        allow_methods=cors_config.allow_methods,
        allow_headers=cors_config.allow_headers,
    )
    
    return app

# Create the app instance
app = create_app()

@app.get(
    "/health", 
    response_model=HealthResponse,
    tags=["System"],
    summary="Health Check",
    description="Check the health status of the API and model availability",
    responses={
        200: {
            "description": "Service is healthy",
            "content": {
                "application/json": {
                    "example": {
                        "status": "healthy",
                        "model_loaded": True,
                        "config_loaded": True
                    }
                }
            }
        },
        503: {
            "description": "Service is unhealthy",
            "content": {
                "application/json": {
                    "example": {
                        "status": "unhealthy",
                        "model_loaded": False,
                        "config_loaded": True
                    }
                }
            }
        }
    }
)
async def health_check(app_state: Annotated[AppState, Depends(get_app_state)]):
    """Health check endpoint."""
    return HealthResponse(
        status="healthy" if app_state.model_instance is not None else "unhealthy",
        model_loaded=app_state.model_instance is not None,
        config_loaded=app_state.config is not None
    )

@app.post(
    "/predict", 
    response_model=QuestionResponse,
    tags=["Question Answering"],
    summary="Generate Answer",
    description="Generate an answer for a question based on the provided context using AI",
    responses={
        200: {
            "description": "Successfully generated answer",
            "content": {
                "application/json": {
                    "example": {
                        "answer": "France",
                        "token_usage": {
                            "prompt_tokens": 95,
                            "completion_tokens": 8,
                            "total_tokens": 103
                        }
                    }
                }
            }
        },
        422: {
            "description": "Validation error",
            "content": {
                "application/json": {
                    "example": {
                        "detail": [
                            {
                                "loc": ["body", "context"],
                                "msg": "field required",
                                "type": "value_error.missing"
                            }
                        ]
                    }
                }
            }
        },
        500: {
            "description": "Internal server error",
            "content": {
                "application/json": {
                    "example": {
                        "detail": "Prediction failed: Model inference error"
                    }
                }
            }
        },
        503: {
            "description": "Service unavailable",
            "content": {
                "application/json": {
                    "example": {
                        "detail": "Model not initialized"
                    }
                }
            }
        }
    }
)
async def predict(
    request: QuestionRequest,
    model = Depends(get_model)
):
    """
    Generate an answer for a question based on the provided context.
    
    Args:
        request: The question and context
        model: The model instance loaded from configuration
        
    Returns:
        The generated answer with token usage statistics
    """
    try:
        # Prepare input for the model
        input_data = {
            "context": request.context,
            "question": request.question
        }
        
        # Generate the answer
        result = model.infer(input_data)
        logger.debug(f"Model inference result: {result}")
        
        return QuestionResponse(
            answer=result["answer"],
            token_usage=result["token_usage"]
        )
        
    except Exception:
        logger.exception("Error during prediction")
        raise HTTPException(status_code=500)

@app.get(
    "/",
    tags=["System"],
    summary="API Information",
    description="Get basic information about the API and available endpoints",
    responses={
        200: {
            "description": "API information retrieved successfully",
            "content": {
                "application/json": {
                    "example": {
                        "message": "Few-Shot Question Answering API",
                        "version": "1.0.0",
                        "endpoints": {
                            "health": "/health",
                            "predict": "/predict",
                            "docs": "/docs",
                            "redoc": "/redoc"
                        }
                    }
                }
            }
        }
    }
)
async def root(config: Annotated[Config, Depends(get_config)]):
    """Root endpoint with API information."""
    api_config = config.api

    return {
        "message": api_config.name,
        "version": api_config.version,
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs",
            "redoc": "/redoc"
        }
    }

if __name__ == "__main__":
    app_state = get_app_state()
    host = app_state.config.host
    port = int(app_state.config.port)
    log_level = os.getenv("LOG_LEVEL", DEFAULT_LOG_LEVEL).lower()

    uvicorn.run(
        "app:app",
        host=host,
        port=port,
        reload=True,
        log_level=log_level
    )