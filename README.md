# Model Evaluation Framework

A Python framework designed to simplify the process of evaluating generative models by providing abstractions for generating and evaluating against ground truth data both locally and on Azure ML.

## Features

- **Flexible Model Evaluation**
  - Support for both local and Azure ML execution
  - Multi-threaded processing for maximum performance
  - Batch processing support for large datasets
  - Caching of generation results for efficiency

- **Comprehensive Configuration**
  - YAML-based experiment configuration
  - Support for multiple generators and evaluation metrics
  - Environment variable integration for secure credential management
  - Configurable hyperparameters and model settings

- **Extensible Metrics System**
  - Built-in metrics (BLEU, ROUGE, etc.)
  - Easy creation of custom metrics
  - Automatic field mapping from outputs to metrics
  - Support for external API connections in metrics

- **Robust Data Management**
  - Ground truth dataset persistence
  - Batch processing capabilities
  - Cached row-level generation results
  - Support for multiple data formats

## Installation

1. Install the framework package

```bash
cd src/model_evaluation_framework
# Enable per-project envs
poetry config virtualenvs.in-project true
# Install the framework's package
poetry install
```
2. Run SQuAD example (optional)
```bash
cd ../src/example
python -m venv .venv && VIRTUAL_ENV=.venv poetry install
poetry install
poetry run python -m experiment.evaluate_SQuAD
```
## Quick Start

1. Create a configuration file (`config.yaml`):
```yaml
experiment:
  name: "Model Comparison"
  version: "1.0"
  generators:
    - name: "baseline"
      version: 1
      entry_point: "generators.baseline.v1.baseline.BaseLineGenerator"
      args:
        - chat_connection: ["gpt-4"]
        - temperature: [0.7]
  metrics:
    - name: "bleu"
      entry_point: "metrics.bleu_metric.BleuMetric"
      mapping:
        response: "generated_text"
        ground_truth: "reference_text"
```

2. Create your generator:
```python
from model_evaluation_framework import BaseGenerator

class MyGenerator(BaseGenerator):
    def generate(self, input_text: str) -> str:
        # Your generation logic here
        return generated_text
```

3. Run evaluation:
```python
from model_evaluation_framework import LocalModelEvaluator

evaluator = LocalModelEvaluator("config.yaml")
results = evaluator.evaluate()
```

## Configuration Guide

### Experiment Configuration
```yaml
experiment:
  name: "Your Experiment"
  version: "1.0"
  max_workers: 1  # Optional, for parallel processing

  generators:
    - name: "generator_name"
      version: 1
      entry_point: "path.to.GeneratorClass"
      args:
        - parameter_name: [value1, value2]

  metrics:
    - name: "metric_name"
      entry_point: "path.to.MetricClass"
      mapping:
        param1: "field_from_output"
        param2: "field_from_ground_truth"
```

### Connections Configuration
```yaml
connections:
  - name: "connection_name"
    type: "azure_openai"
    deployment: "deployment_name"
    api_key: "${ENV_VAR_NAME}"
    endpoint: "${ENDPOINT_URL}"
```

## Custom Metrics

Create custom metrics by extending the BaseMetric class:

```python
from model_evaluation_framework.metrics import metric

@metric()
class CustomMetric:
    def __init__(self, custom_param1, custom_param2):
        # Initialize metric resources
        pass
        
    def compute(self, param1: str, param2: str) -> Optional[Dict]:
        # Implement metric computation logic
        return {"score": value}
```
