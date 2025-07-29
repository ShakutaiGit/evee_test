# Example Project: Stanford Question Answering Dataset (SQuAD)

This project demonstrates the evaluation of question answering models using the Stanford Question Answering Dataset (SQuAD). It includes both evaluation frameworks and a production-ready API for serving the best-performing model.

## Project Overview

The project consists of:

1. **Model Evaluation Framework**: Compare different approaches (baseline vs few-shot) for question answering
2. **Production API**: FastAPI-based service for hosting the best model (currently few-shot)
3. **Metrics and Analysis**: Comprehensive evaluation metrics including F1, ROUGE, and LLM-based judgment

## Quick Start

### 1. Setup Environment

```bash
# Install dependencies
make setup

# For API setup
make api-setup
```

### 2. Run Model Evaluation

```bash
# Run evaluation locally
make run_local

# Clear previous results
make clear
```

### 3. Serve the Best Model as API

```bash
# Configure your Azure OpenAI credentials in api/.env
cp api/.env.sample api/.env
# Edit api/.env with your credentials

# Start API in development mode
make api-dev

# View API documentation
make api-docs
```

## Project Structure

```
├── api/                    # FastAPI application for model serving
│   ├── app.py             # Main FastAPI application
│   ├── test_api.py        # API test suite
│   ├── .env.sample       # Environment configuration template
│   └── README.md          # API-specific documentation
├── experiment/            # Evaluation experiments
│   ├── config.yaml        # Experiment configuration
│   ├── data/              # Dataset files
│   └── output/            # Evaluation results
├── models/                # Model implementations
│   ├── baseline/          # Baseline model
│   └── few_shot/          # Few-shot learning model
├── metrics/               # Evaluation metrics
├── prompt_template/       # Prompt templates
├── docker-compose.yml     # Docker Compose configuration
├── Dockerfile.api         # Docker configuration for API
├── Makefile               # Development automation
└── pyproject.toml         # Project dependencies
```

## Models

### Baseline Model
Simple question answering without examples.

### Few-Shot Model (Best Model)
Uses 3 examples in the prompt to demonstrate the question-answering task:
- Normandy location example
- Decision problem integers example  
- Randomized algorithms example

The few-shot approach consistently outperforms the baseline and is currently served via the API.

## API Usage

### Interactive Documentation
Access comprehensive API documentation at:
- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs) - Interactive testing interface
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc) - Clean documentation view

```bash
make api-docs  # Open Swagger UI documentation
```

### Health Check
Use the `/health` endpoint to check API status.

### Generate Answer
Use the `/predict` endpoint with POST requests containing context and question.

### Response
```json
{
  "answer": "France",
  "token_usage": {
    "prompt_tokens": 150,
    "completion_tokens": 10,
    "total_tokens": 160
  }
}
```

## Development

### Available Make Commands

| Command | Description |
|---------|-------------|
| `make help` | Show all available commands |
| `make setup` | Setup development environment |
| `make run_local` | Run evaluation locally |
| `make clear` | Clear output folder |
| `make api-setup` | Setup API environment |
| `make api-dev` | Start API in development mode |
| `make api-prod` | Start API in production mode |
| `make api-test` | Test API endpoints |
| `make api-docs` | Open API documentation |
| `make docker-build` | Build Docker image |
| `make docker-run` | Run API in Docker |

### Configuration

#### Model Evaluation
Configure experiments in `experiment/config.yaml`:
- Model parameters (temperature, max_tokens)
- Dataset settings
- Azure ML configuration
- Evaluation metrics

#### API Configuration
Configure the API via environment variables in `api/.env`:
- Azure OpenAI credentials
- Model parameters  
- Server settings

## Deployment

### Local Development
```bash
make api-dev
```

### Docker
```bash
make docker-build
make docker-run
```

### Docker Compose
```bash
docker-compose up -d
```

### Production
```bash
make api-prod
```

## Monitoring

- **Health Checks**: `/health` endpoint
- **Logging**: Structured logging with configurable levels
- **Metrics**: Token usage tracking per request
- **Error Handling**: Comprehensive error responses

## Testing

### Model Evaluation
The evaluation framework automatically tests models against the SQuAD dataset with multiple metrics.

### API Testing
```bash
make api-test
```

Includes tests for:
- Health check endpoint
- Prediction accuracy
- Error handling
- Invalid request handling

## Future Improvements

1. **Automatic Model Selection**: Implement automatic selection of the best-performing model
2. **Authentication**: Add API key authentication for production use
3. **Rate Limiting**: Implement request rate limiting
4. **Caching**: Add response caching for common questions
5. **Batch Processing**: Support batch question answering
6. **Model Versioning**: Support multiple model versions simultaneously

## Requirements

- Python 3.12+
- Azure OpenAI access
- UV package manager
- Docker (optional)

## License

This project follows the same license as the parent project.