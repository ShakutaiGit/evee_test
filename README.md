# Evee - Model Evaluation Framework by Microsoft

![Evee Logo](images/evee-logo-small.png)

**Evee** makes it easy to evaluate and compare AI models.

Just give it:
1. A ground truth dataset
1. A list of models you want to test
1. The metrics you care about

**Evee** runs the models, scores them, and gives you a clear report - locally (fast and multi-threaded) or on Azure ML (for large datasets or parallel experiment executions).

At the end, you'll get an easy comparison of all results to help you pick the best model for deployment.

## Table of Contents

- [Getting Started](#getting-started)
- [Architecture Diagram](#architecture-diagram)
- [Core Framework Features and Technical Details](#core-framework-features-and-technical-details--roadmap-wip)
- [Experiment Configuration](#experiment-configuration)
- [Models and Evaluation Metrics Implementation](#models-and-evaluation-metrics-implementation-and-configuration)
- [Best Practices](#best-practices)


## Getting started

1. Clone this repo
2. Reopen in devcontainer (recommended) or install the following prerequisites:
    - [python](https://www.python.org/) (tested with 3.12)
    - [uv](https://docs.astral.sh/uv/) - An extremely fast Python package and project manager, written in Rust.
    - [make](https://www.gnu.org/software/make/manual/make.html) - common commands are defined inside Makefile for each experiment.
    - [az cli](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli?view=azure-cli-latest) - used for authenticating to Azure tenant
    - Run the following script to install pre-commit hooks for automatic code linting and formatting:
      ```bash
      sudo ./scripts/install-pre-commit-hook.sh
      ```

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
$ make run_local  # this will execute evaluation process locally on your machine.
$ make run_aml    # this will execute evaluation process on a compute cluster inside Azure ML.
```
5. Copy the URL to Azure ML experiment provided by the framework output to view and compare experiment results in a dashboard view.
6. Generate experiment analysis report - WIP
7. Deploy best model - WIP
8. Ready for implementing your our experiment? simply copy the reference experiment, rename and change it to your needs (stay tuned for experiment scaffolder in Evee CLI - WIP)

Example of an experiment comparison dashboard:

![AML experiment dashboard](images/aml-experiment-dashboard.png)

## Architecture Diagram

![Model evaluation framework architecture](images/model-evaluation-framework-architecture.png)

## Core framework features and technical details + Roadmap (WIP)
1. **Data Management**
   - Load ground truth dataset to persisted store (load once, use many)
   - Support batch processing - split large datasets into smaller runs
   - Cache row-level model inference results for cost and efficiency - WIP
2. **Experiment Execution**
   - Support local execution (with debugging) and remote cloud execution on Azure ML compute cluster.
   - Multi-threading support for maximum machine utilization
   - Support for parallel job runs with different model and it's parameter combinations:
     - Model Hyperparameters tuning
     - Different underlying models (Generative models like GPT4, GPT4.1, Phi4, Specific Vision model, Specific Audio Model, etc.)
     - Different model inference architectures (Plain model inference, RAG based, Agent Based, etc.) 
     - Prompt Engineering strategies
   - CLI with basic commands - WIP
   - Experiment, Generator and Metric scaffolding - WIP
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
  name: "Question answering"                                        # Experiment identifier
  version: "1.0"                                                    # For tracking changes
  description: "Comparing different models for question answering"  # Purpose and scope
  output_path: "experiment/output"                                  # Results directory
  max_workers: "${MAX_WORKERS}"                                     # Parallel processing (taken from the .env file)

  azure_ml:     # Azure ML remote evaluation settings and experiment logging
  dataset:      # ground truth dataset details
  models:       # array of models to evaluate
  metrics:      # array of evaluation metrics
  connections:  # array of connections used by models and metrics (model endpoints and secrets, db connections)

```

**Dataset configuration**
```yaml
experiment:
  dataset:
    - name: "qna_sample"              # dataset identifier
      type: "jsonl"                   # supported types - jsonl, csv
      path: "path/to/dataset.jsonl"   # relative path to the dataset, or Datastore URI (azureml://...) from Azure ML if your dataset is already uploaded and you don't want a copy on your machine
```
**Model Configuration**

```yaml
models:
  - name: "baseline"
    entry_point: "models.baseline.BaselineQuestionAnsweringGenerator" # Path to implementation in your project structure
    args:
      - llm: ["gpt-4", "o4-mini"]

  - name: "rag"  # Model identifier
    entry_point: "models.rag.RAGQuestionAnsweringGenerator"  # Path to implementation in your project structure
    args:
      - llm: ["gpt-4", "o3-mini"]
      - embedding_model: ["text-embedding-3-large"]
      - search_type: ["hybrid", "vector", "keyword"]  
      - vector_db: ["azure_search"]
```
Based on the args the framework will create multiple experiments.
Total combinations = 2 + (2 x 1 x 3 × 1) = 8 combinations

```
model=baseline;llm=gpt-4
model=baseline;llm=o4-mini
model=rag;llm=gpt-4;search_type=hybrid;vector_db=azure_search;embedding_model=text-embedding-3-large
model=rag;llm=gpt-4;search_type=vector;vector_db=azure_search;embedding_model=text-embedding-3-large
model=rag;llm=gpt-4;search_type=keyword;vector_db=azure_search;embedding_model=text-embedding-3-large
model=rag;llm=o3-mini;search_type=hybrid;vector_db=azure_search;embedding_model=text-embedding-3-large
model=rag;llm=o3-mini;search_type=vector;vector_db=azure_search;embedding_model=text-embedding-3-large
model=rag;llm=o3-mini;search_type=keyword;vector_db=azure_search;embedding_model=text-embedding-3-large
```

**Optional Metrics Per Model**

The framework supports specifying which metrics should be computed for each model.

**Configuration:**
- If the `metrics` field is **not specified** for a model → **all registered metrics** are computed (default behavior)
- If the `metrics` field **is specified** for a model → **only the listed metrics** are computed
- Metric names must match exactly with the names defined in the global `metrics` section

example:

```yaml
models:
  - name: "rag"
    entry_point: "models.rag.RAGQuestionAnsweringGenerator"
    args:
      - llm: ["gpt-4", "o3-mini"]
      - search_type: ["hybrid", "vector", "keyword"]
    metrics: ["Bleu", "Rouge"]
```

This configuration ensures that only the specified metrics (Bleu and Rouge) are computed for the "rag" model during evaluation.

**Metric Configuration**

```yaml
metrics:
  - name: "Embedding distance"                                            # Unique metric identifier
      entry_point: "metrics.embedding_distance_metric.EmbeddingDistance"  # Import path to metric class
      embedding_model: "text-embedding-3-large"                           # Arguments required by metric class constructor (Optional field)
      mapping:                                                            # The mapping connects model outputs and dataset fields to metric inputs.
        response: "model.answer"                                          # "answer" is a field in the output of the model inference
        ground_truth: "dataset.ground_truth"                              # "ground_truth" is a field in the dataset
        
  - name: "rouge"                                     # Unique metric identifier
    entry_point: "metrics.rouge_metric.RougeMetric"   # Import path to metric class
    rouge_type: "ROUGE_L"                             # Arguments required by metric class constructor (Optional field)
      mapping:                                        # The mapping connects model outputs and dataset fields to metric inputs.
        response: "model.answer"                      # "answer" is a field in the output of the model inference
        ground_truth: "dataset.ground_truth"          # "ground_truth" is a field in the dataset
```

**Connections Configuration**

Connections section let you define any underlying resource secrets, for example model endpoints and secrets or database connection strings.

```yaml
experiment:
  connections:
    - name: "text-embedding-3-large"          # Only 'name' is required, All other fields are optional.
      deployment: "text-embedding-3-large"    
      api_version: "2024-12-01-preview" 
      api_key: "${ENV_VAR_NAME}"              # Example for usage of environment variables for secrets 
      endpoint: "${ENDPOINT_URL}"
    
    - name: "azure-search"
      key: "${AZURE_SEARCH_KEY}"
      endpoint: "${AZURE_SEARCH_ENDPOINT}"
```

### Models and evaluation metrics implementation and configuration

Implementing a model is very simple, all you need to provide is a python class decorated with Evee `@model` decorator and implement `__init__` and `infer` functions.

**Baseline model**

```python
from model_evaluation_framework import model

@model()
class BaselineQuestionAnsweringGenerator:
    def __init__(self, connections_registry: Dict[str, Any], llm):
        # Initialize model resources
        connection = connections_registry["llm"]     # dictionary of all configured connection properties 
        self.llm = LLM(self.connection["api_key"])
        
    def infer(self, input: Dict[str, Any]) -> Dict[str, Any]:
        # Implement model logic
        response = self.llm.generate(input["question"])
        return {"answer": response.text, "tokens_used": response.tokens}

```

**RAG based model**

```python
from model_evaluation_framework import model

@model()
class RAGQuestionAnsweringGenerator:
    def __init__(self, connections_registry: Dict[str, Any], llm, search_type, vector_db):
        # Initialize model resources
        llm_connection = connections_registry["llm"]                                # dictionary of all configured connection properties 
        self.llm = LLM(llm_connection["api_key"])

        embedding_connection = connections_registry["embedding_model"]              
        self.embedding_model = Embedding(embedding_connection["api_key"])

        azure_search = connections_registry["azure_search"]                         
        self.vector_db = AzureSearch(azure_search["key"], azure_search["endpoint"])
        
    def infer(self, input: Dict[str, Any]) -> Dict[str, Any]:
        # Implement model logic
        vector = self.embedding_model.embed(input["question"])
        context = self.vector_db.search(vector)
        response = self.llm.generate(input["question"], context)

        return {"answer": response.text, "tokens_used": response.tokens}

```

Implementing an evaluation metric is similar to model, provide a python class decorated with Evee `@metric` decorator and implement `__init__`, `compute` and `aggregate` functions.

```python
from model_evaluation_framework import metric

@metric()
class EmbeddingDistance:
    def __init__(self, connections_registry: Dict[str, Any], embedding_model):
        # Initialize metric resources
        embedding_connection = connections_registry["embedding_model"]              
        self.embedding_model = Embedding(embedding_connection["api_key"])
        self.similarity_calculator = CosineSimilarity()
        
    def compute(self, response: str, ground_truth: str) -> Optional[Dict]:
        # Implement metric computation logic
        response_vector = self.embedding_model(response)
        ground_truth_vector = self.embedding_model(ground_truth)
        
        similarity_score = self.similarity_calculator.compute(response_vector, ground_truth_vector)

        return {"score": similarity_score }
        
    def aggregate(self, scores: List[Dict[str, Any]]) -> Dict[str, float]:
        # Implement aggregation logic for the scores
        return {
            "mean": statistics.mean([s["score"] for s in scores]),
            "median": statistics.median([s["score"] for s in scores])
        }
```


**Azure ML Configuration**

```yaml
azure_ml:
    log_enabled: true # if true experiment results including inference, ground truth, metrics and code will be logged to Azure ML workspace
    mlflow_tracking_uri: "http://localhost:5000" # leave empty for azure ml tracking server or set to your mlflow server
    workspace: # optional if log_enabled is false and running locally or if using a different tracking server
      tenant_id: "${AZURE_ML_TENANT_ID}"
      name: "${AZURE_ML_WORKSPACE_NAME}"
      resource_group: "${AZURE_ML_RESOURCE_GROUP}"
      subscription_id: "${AZURE_ML_SUBSCRIPTION_ID}"
    compute_target: # optional if running locally
      name: "cpu-cluster"
      size: "STANDARD_DS3_v2"
      location: "swedencentral"
      min_instances: 0
      max_instances: 4 # setting large scale cluster will allow many experiments execution in parallel (auto scaler)
      idle_time_before_scale_down: "3600" # in seconds
      tier: "Dedicated" # or "LowPriority"
    environment: # optional if running locally
      name: "SQuAD"
      version: "1.0.3" # increment this version when the experiment environment or framework changes (docker image, dependencies, etc.)
```

### Best Practices
1. Use descriptive names for models and connections they will be used in the report and in Azure ML dashboard
1. Store credentials in environment variables
1. Prepare several datasets (small sample, large sample, and full) with the same schema for easy mappings, small sample will be used for sanity checks during model and metric implementations, large sample for experiment testing (cost effective), and full dataset for final experimentation (most costly). 
1. For debugging purposes set env var `MAX_WORKERS=1` for production leave it empty to maximize cpu utilization
1. Choose best metrics for your use case (rouge, blue, llm based etc.) the less the better, too many metrics will get you confused and hard to decide how to progress with your experiments and improve models.
1. Enable metric logging with `azure_ml.log_enabled: true` and set `azure_ml.workspace` for experiment tracking (inference, evaluation results with aggregation will always be available in output path).
1. Enable LLM tracing `azure_ml.tracing_enabled` in case you want to trace all LLM prompts and responses (requires autolog() or manual tracing + MLFLOW server - https://github.com/mlflow/mlflow )
1. Compare best model along with the best hyper parameters value by the selected metric (each combination will be in a separate job run).
