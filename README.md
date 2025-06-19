# Evee - Model Evaluation Framework by Microsoft

![Evee Logo](images/evee-logo-small.png)

Evee simplifies the process of evaluating model evaluation,
it abstracts code which is needed for model inference and evaluation against ground truth dataset with a set of provided metrics both locally (multi-threaded) and on Azure ML (For large scale).

By the end of evaluation process, all configured experiment combinations results will be available for easy comparison along with automatic report analysis and provide easy selection of best model configuration for deployment.

## Table of Contents

- [Getting Started](#getting-started)
- [Architecture Diagram](#architecture-diagram)
- [Data Flow Diagram](#data-flow-diagram)
- [Core Framework Features and Technical Details](#core-framework-features-and-technical-details--roadmap-wip)
- [Experiment Configuration](#experiment-configuration)
  - [Main Configuration Structure](#main-configuration-structure)
  - [Dataset Configuration](#dataset-configuration)
  - [Generator Configuration](#generator-configuration)
  - [Metric Configuration](#metric-configuration)
  - [Connections Configuration](#connections-configuration)
- [Models and Evaluation Metrics Implementation](#models-and-evaluation-metrics-implementation-and-configuration)
- [Best Practices](#best-practices)


## Getting started

1. Clone this repo
2. Reopen in devcontainer (recommended) or install the following prerequisites:
    - [python](https://www.python.org/) (tested with 3.12)
    - [uv](https://docs.astral.sh/uv/) - An extremely fast Python package and project manager, written in Rust.
    - [make](https://www.gnu.org/software/make/manual/make.html) - common commands are defined inside Makefile for each experiment.
    - [az cli](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli?view=azure-cli-latest) - used for authenticating to Azure tenant
3. Try Evee reference experiment example:
    - Deploy Azure Foundry Hub + project (Preferably in sweden central or east us 2 for preview version of Groundedness Pro metric)
    - Deploy gpt-4.1-mini model in your Azure Foundry Project
    - Deploy Azure ML Workspace
    - Copy `/src/example/.env.sample` to `/src/example/.env`
    - Set all needed secrets inside `/src/example/.env`
4. Open terminal and type:
```bash
$ cd src/example
$ az login --tenant <your-tnenat-id-comes-here> # authentication is required for submitting metrics results to azure ml, and also to evaluate Azure AI Foundry Groundedness Pro metric
$ make help       # this will show you a list of supported commands in `Makefile`, you can always tweak that for you need.
$ make setup      # this will create a virtual environment inside `/src/example/.venv` and install all of the experiment dependencies along with framework.
$ make run_local  # this will execute evaluation process locally on your machine, for large scale you can use Azure ML Compute Instance, or use make run_aml to execute remotely on Azure ML Compute Cluster (WIP)
```
5. Copy the URL to Azure ML experiment provided by the framework output to view and compare experiment results in a dashboard view.
6. Generate experiment analysis report - WIP
7. Deploy best model - WIP
8. Ready for implementing your our experiment? simply copy the reference experiment, rename and change it to your needs (stay tuned for experiment scaffolder in Evee CLI - WIP)

Example of an experiment comparison dashboard:

![AML experiment dashboard](images/aml-experiment-dashboard.jpeg)

## Architecture Diagram

![Model evaluation framework architecture](images/model-evaluation-framework-architecture.png)

## Data Flow Diagram

![Data flow diagram](images/dataflow-diagram.png)

```mermaid
---
config:
  layout: fixed
  theme: mc
---
flowchart TD
 subgraph subGraph0["Evaluate combination"]
        E("For each record in dataset")
        F("Infer model using ground truth record")
        G("Evaluate record")
        H("Aggregate metrics")
        I("Log metric results")
  end
    A("Run Experiment locally") --> B("Load experiment configuration")
    B --> C("Load ground truth dataset")
    C --> D("For each run model hyper parameters combination")
    D --> subGraph0
    E --> F
    F --> G
    G --> H & E
    H --> I
    I --> J("Compare results")
    J --> K("Deploy best model")
```

## Core framework features and technical details + Roadmap (WIP)
1. **Data Management**
   - Load ground truth dataset to persisted store (load once, use many)
   - Support batch processing - split large datasets into smaller runs
   - Cache row-level model inference results for cost and efficiency - WIP
2. **Experiment Execution**
   - Support local execution (with debugging) and cloud execution
   - Multi-threading support for maximum machine utilization
   - Support for parallel job runs with different model and it's parameter combinations:
     - Model Hyperparameters tuning
     - Different underlying models (Generative models like GPT4, GPT4.1, Phi4, Specific Vision model, Specific Audio Model, etc.)
     - Different model inference architectures (Plain model inference, RAG based, Agent Based, etc.) 
     - Prompt Engineering strategies
   - Support for scalable remote execution on Azure ML with dataset mini batches - WIP
   - CLI with basic commands - WIP
   - Experiment scaffolding - WIP
3. **Configuration Management**
   - Experiment configuration with all combinations:
     - Name and version
     - Generative approach settings
     - LLM model selections
     - Evaluation metrics
   - Design for API deployment in the inferencing app
4. **Evaluation & Monitoring**
   - Extensible set of evaluation metrics
   - Processing success rate tracking
   - Row-level generative interaction tracing using MLFlow based tracking - WIP
   - Response time metric
   - Custom Aggregation per metric
   - Simple experiment results comparison across different runs
   - Automatic experiment report generation comprised of experiment metrics comparison, statistical analysis, LLM based analysis and recommendations. - WIP
5. **Infrastructure & Deployment**
   - Infrastructure as code (Terraform/Bicep) - WIP
   - Easy deployment of best model as API - WIP
6. **Documentation & Reference Experiment**
   - Setup instructions
   - Development guide for generative approaches
   - Experiment configuration guide
   - Execution and results comparison guide
   - Deployment guide for best approaches - WIP
   - Reference experiment for example
7. **Development Environment**
   - uv package management
   - Devcontainer with all dependencies and recommended VSCode extensions
   - Make commands for task simplification
   - Code linting with ruff - WIP
   - Unit testing - WIP
   - End to end testing - WIP
   - CI pipelines - WIP

## Experiment Configuration

Each experiment is comprised of metadata, dataset, set of models, set of evaluation metrics, and a set of connections,
secrets are stored in a .env file inside the experiment folder, use the `.env.sample` as a template, env variables can be referenced in `config.yaml` file using `${VAR_NAME}` syntax.

**Main configuration structure**

```yaml
experiment:
  name: "Model Comparison Study" # Experiment identifier
  version: "1.0" # For tracking changes
  description: "Comparing different models on medical reports" # Purpose and scope
  log_metrics_to_azure_ml: true  # Enable Azure ML metric logging
  output_path: "experiment/output"  # Results directory
  max_workers: "${MAX_WORKERS}"  # Parallel processing (taken from the .env file)


  dataset:      # ground truth dataset details
  models:       # array of models to evaluate
  metrics:      # array of evaluation metrics
  connections:  # array of connections used by models and metrics (model endpoints and secrets, db connections)

```

**Dataset configuration**
```yaml
experiment:
  dataset:
    - name: "dataset_name"
      type: "jsonl"  # supported types - jsonl, csv - getting loaded as pandas data frames
      path: "path/to/dataset.jsonl"
```
**Generator Configuration**

```yaml
generators:
  - name: "rag"  # Generator identifier
    entry_point: "generators.rag.v1.rag.RAGImpressionGenerator"  # Path to implementation in your project structure
    args:
      - temperature: [1]       
      - max_tokens: [30000]    
      - chat_connection: ["gpt-4", "o3-mini"]  
      - search_type: ["hybrid", "vector", "keyword"]  
```
Based on the args the framework will create multiple experiments.
Total combinations = 1 × 1 × 2 × 3 = 6 combinations

**Metric Configuration**

```yaml
metrics:
  - name: "metric_name"  # Unique metric identifier
    entry_point: "path.to.MetricClass"  # Import path to metric class
    arg1: value  # Arguments required by metric class constructor
    arg2: value
    mapping:  # The mapping connects generator outputs and dataset fields to metric inputs.
      param1: "generator.field_from_output"          
      param2: "dataset.field_from_ground_truth"    
    connections:  # Connections used by the metric (for example gpt model connection for llm based metric)
      api_connection: "connection_1"
```

**Connections Configuration**

Connections section let you define any underlying resource secrets, for example model endpoints and secrets or database connection strings.
```yaml
experiment:
  connections:
    - name: "connection_name"  # Only 'name' is required, All other fields are optional.
      deployment: "deployment_name"
      api_version: "YYYY-MM-DD"
      api_key: "${ENV_VAR_NAME}"  # Use environment variables for secrets
      endpoint: "${ENDPOINT_URL}"
```

### Models and evaluation metrics implementation and configuration

Implementing a model is very simple, all you need to provide is a python class decorated with Evee `@model` decorator and implement `__init__` and `infer` functions.

```python
from model_evaluation_framework.base_model import model

@model()
class CustomModel:

    def __init__(self, connections_registry: Dict[str, Any], arg1, arg2):
        # Initialize model resources
        connection = connections_registry["arg1"]
        self.instance = YourComputeIntensiveLogic(arg1, connection)
        
    def infer(self, input: Dict[str, Any], connections_registry: Dict[str, Any], arg1, arg2) -> Dict[str, Any]:
        # Implement model logic
        return {"result": value}

```

Implementing an evaluation metric is similar to model, provide a python class decorated with Evee `@metric` decorator and implement `__init__`, `compute` and `aggregate` functions.

```python
from model_evaluation_framework.base_metric import metric

@metric()
class CustomMetric:
    def __init__(self, arg1, arg2):
        # Initialize metric resources
        self.instance = YourComputeIntensiveLogic(arg1)
        
    def compute(self, param1: str, param2: str) -> Optional[Dict]:
        # Implement metric computation logic
        return {"score": value}
        
    def aggregate(self, scores: List[Dict[str, Any]]) -> Dict[str, float]:
        # Implement aggregation logic for the scores
        return {
            "mean": statistics.mean([s["score"] for s in scores]),
            "median": statistics.median([s["score"] for s in scores])
        }
```

### Best Practices
1. Version your configurations with meaningful version numbers
2. Use descriptive names for generators and connections
3. Store credentials in environment variables
4. Prepare several datasets (small sample, large sample, and full) with the same schema for easy mappings, small sample will be used for sanity checks during model and metric implementations, large sample for experiment testing (cost effective), and full dataset for final experimentation (most costly). 
6. For debugging purposes set env var `MAX_WORKERS=1` for production leave it empty to maximize cpu utilization
7. Implement meaningful aggregate methods in metrics:
   - Consider what statistics are most relevant (rouge, blue, llm based etc.) the less the better, too many metrics will get you confused and hard to decide how to progress with your experiments and improve models.
   - Results will be prefixed with metric name in Azure ML (e.g., "rouge_f1_mean").
   - Make sure aggregations provide comprehensive view of metric performance.
8. Enable metric logging with `log_metrics_to_azure_ml: true` for experiment tracking (inference, evaluation results with aggregation will always be available in output path).
9. Compare best model along with the best hyper parameters value by the selected metric (each combination will be in a separate job run).
10. Deploy the best model with the correct config value as an API.
