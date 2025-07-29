# Question Answering with Context API

This FastAPI application serves the question answering with context model, allowing you to generate answers to questions based on provided context.

## Quick Start

### 1. Environment Setup

The API uses a YAML configuration file with environment variable substitution. Copy and configure the environment file:

```bash
cp .env.sample .env
```

Edit the `.env` file with your Azure OpenAI settings:

```bash
# Required
AZURE_OPENAI_API_KEY=your_api_key_here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/

# Optional (with defaults)
AZURE_OPENAI_DEPLOYMENT=gpt-4
AZURE_OPENAI_API_VERSION=2024-02-15-preview
MODEL_PROMPT=few_shot
MODEL_TEMPERATURE=1.0
MODEL_MAX_TOKENS=4000
HOST=0.0.0.0
PORT=8000
```

The API configuration is defined in `config.yaml` which supports environment variable substitution using `${VARIABLE_NAME:default_value}` syntax.

### 2. Install Dependencies

```bash
# From the example directory
uv sync
```

### 3. Start the Server

```bash
cd api
uv run uvicorn app:app --host 0.0.0.0 --port 8000
```

### 4. Access the API

- **API Documentation**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health
- **Root**: http://localhost:8000/

## API Documentation

The API provides comprehensive documentation through multiple interfaces:

### 🔧 Interactive Swagger UI
Access the interactive API documentation at [http://localhost:8000/docs](http://localhost:8000/docs):
- Test endpoints directly in the browser
- View request/response schemas
- See real examples and validation rules
- Try different parameter combinations

### 📋 OpenAPI Specification
Raw OpenAPI 3.0 specification at [http://localhost:8000/openapi.json](http://localhost:8000/openapi.json):
- Generate client SDKs
- Import into testing tools
- Integration with other systems

## API Endpoints

### POST /predict

Generate an answer for a question based on provided context.

**Request:**
```json
{
  "context": "The Normans were the people who in the 10th and 11th centuries gave their name to Normandy, a region in France.",
  "question": "In what country is Normandy located?"
}
```

**Response:**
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

### GET /health

Check the health status of the API and model.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### GET /

Root endpoint with API information.

## Example Usage

### Using Python requests

```python
import requests

url = "http://localhost:8000/predict"
data = {
    "context": "The Normans were the people who in the 10th and 11th centuries gave their name to Normandy, a region in France.",
    "question": "In what country is Normandy located?"
}

response = requests.post(url, json=data)
result = response.json()
print(f"Answer: {result['answer']}")
print(f"Tokens used: {result['token_usage']['total_tokens']}")
```

## Configuration

### Environment Variables

| Variable | Description | Default | Required |
|----------|-------------|---------|----------|
| `AZURE_OPENAI_API_KEY` | Azure OpenAI API key | - | Yes |
| `AZURE_OPENAI_ENDPOINT` | Azure OpenAI endpoint URL | - | Yes |
| `AZURE_OPENAI_DEPLOYMENT` | Model deployment name | `gpt-4` | No |
| `AZURE_OPENAI_API_VERSION` | API version | `2024-02-15-preview` | No |
| `AZURE_OPENAI_CONNECTION_NAME` | Connection identifier | `gpt-4.1` | No |
| `MODEL_PROMPT` | Prompt template to use | `few_shot` | No |
| `MODEL_TEMPERATURE` | Model temperature | `1.0` | No |
| `MODEL_MAX_TOKENS` | Maximum tokens to generate | `4000` | No |
| `HOST` | Server host | `0.0.0.0` | No |
| `PORT` | Server port | `8000` | No |
| `TRACING_ENABLED` | Enable MLflow tracing | `false` | No |

### Configuration Structure

```yaml
# config.yaml
model:
  entry_point: "models.few_shot.few_shot.FewShotQuestionWithContextAnswerGenerator"
  parameters:
    prompt: "${MODEL_PROMPT:few_shot}"
    temperature: "${MODEL_TEMPERATURE:1.0}"
    max_tokens: "${MODEL_MAX_TOKENS:4000}"
    chat_connection: "${AZURE_OPENAI_CONNECTION_NAME:gpt-4.1}"

connections:
  gpt-4.1:
    type: "azure_openai"
    name: "${AZURE_OPENAI_DEPLOYMENT:gpt-4}"
    deployment: "${AZURE_OPENAI_DEPLOYMENT:gpt-4}"
    api_key: "${AZURE_OPENAI_API_KEY}"
    endpoint: "${AZURE_OPENAI_ENDPOINT}"
    api_version: "${AZURE_OPENAI_API_VERSION:2024-02-15-preview}"
```
