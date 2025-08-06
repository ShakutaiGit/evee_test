import argparse
import os
from logging import Logger
from pathlib import Path

from azure.ai.ml import Input, MLClient, command
from azure.ai.ml.constants import AssetTypes, InputOutputModes
from azure.ai.ml.entities import AmlCompute, BuildContext, Data, Environment, Job
from azure.core.exceptions import ResourceNotFoundError
from azure.identity import (
    AzureCliCredential,
    ChainedTokenCredential,
    InteractiveBrowserCredential,
    ManagedIdentityCredential,
)
from dotenv import dotenv_values, load_dotenv
from rich.console import Console
from rich.prompt import Confirm

from .logger import setup_logger
from .model_evaluator import ModelEvaluator


def authenticate(logger: Logger, azure_tenant_id: str) -> None:
    """Authenticate using Azure CLI or Interactive Browser Credential.

    Args:
        azure_tenant_id: The Azure tenant ID for authentication.

    Raises:
        Exception: If authentication fails.
    """
    try:
        logger.info("Attempting to authenticate using CLI Credential, Managed Identity, or Interactive Browser Credential")
        credential = ChainedTokenCredential(AzureCliCredential(tenant_id=azure_tenant_id), ManagedIdentityCredential(tenant_id=azure_tenant_id), InteractiveBrowserCredential(tenant_id=azure_tenant_id))
        credential.get_token("https://management.azure.com/.default")

        logger.info("Authentication successful")
        return credential
    except Exception as e:
        logger.exception("Failed to authenticate using Azure credentials")
        raise e


def init_ml_client(logger: Logger, model_evaluator: ModelEvaluator, credential: ChainedTokenCredential) -> MLClient:
    """Initialize the Azure ML client."""
    try:
        workspace_config = model_evaluator.config.experiment.azure_ml.workspace
        logger.info(f"Initializing Azure ML Client for workspace: {workspace_config.name}")
        ml_client = MLClient(credential=credential, subscription_id=workspace_config.subscription_id, resource_group_name=workspace_config.resource_group, workspace_name=workspace_config.name)

        logger.info("Azure ML Client initialized successfully")
        return ml_client

    except Exception as e:
        logger.exception("Failed to initialize Azure ML Client")
        raise e


def init_compute_target(ml_client: MLClient, model_evaluator: ModelEvaluator, logger: Logger) -> AmlCompute:
    """Initialize the compute target for Azure ML."""
    try:
        compute_target_config = model_evaluator.config.experiment.azure_ml.compute_target

        # Check if the compute target already exists
        try:
            logger.info(f"Checking if compute target '{compute_target_config.name}' exists...")
            compute_target = ml_client.compute.get(name=compute_target_config.name)
            logger.info(f"Compute target '{compute_target_config.name}' already exists, using existing compute target.")
            return compute_target
        except ResourceNotFoundError:
            logger.info(f"Initializing compute target: {compute_target_config.name}")

            aml_compute = AmlCompute(
                name=compute_target_config.name,
                type="amlcompute",
                size=compute_target_config.size,
                location=compute_target_config.location,
                min_instances=compute_target_config.min_instances,
                max_instances=compute_target_config.max_instances,
                idle_time_before_scale_down=compute_target_config.idle_time_before_scale_down,
                tier=compute_target_config.tier,
            )
            compute_target = ml_client.compute.begin_create_or_update(aml_compute).result()
            logger.info(f"Compute target '{compute_target_config.name}' initialized successfully")

            return compute_target
    except Exception as e:
        logger.exception("Failed to initialize compute target")
        raise e


def init_environment(ml_client: MLClient, model_evaluator: ModelEvaluator, logger: Logger) -> Environment:
    """Initialize the environment for Azure ML."""

    env_config = model_evaluator.config.experiment.azure_ml.environment
    logger.info(f"Initializing Azure ML environment: {env_config.name}:{env_config.version}")

    # check if the environment already exists
    try:
        environment = ml_client.environments.get(name=env_config.name, version=env_config.version)
        logger.info(f"Environment {env_config.name}:{env_config.version} already exists, using existing environment.")
        return environment
    except ResourceNotFoundError:
        try:
            logger.info(f"Environment {env_config.name}:{env_config.version} does not exist, creating a new environment.")
            # create the environment
            environment = Environment(
                build=BuildContext(path="../", dockerfile_path=f"{os.path.basename(os.getcwd())}/Dockerfile.aml"),
                name=env_config.name,
                version=env_config.version,
            )

            environment = ml_client.environments.create_or_update(environment)
            logger.info(f"Environment initialized: {env_config.name}:{env_config.version}")

            return environment
        except Exception as e:
            logger.exception("Failed to initialize environment")
            raise e


def init_dataset(ml_client: MLClient, model_evaluator: ModelEvaluator, logger: Logger) -> Data:
    dataset_config = model_evaluator.config.experiment.dataset

    try:
        logger.info(f"Initializing dataset {dataset_config.name} with version {dataset_config.version} from path {dataset_config.path}")
        data = ml_client.data.get(name=dataset_config.name, version=dataset_config.version)
        logger.info(f"Dataset {dataset_config.name} already exists in Azure ML, using existing dataset.")
        return data
    except ResourceNotFoundError:
        logger.info(f"Dataset {dataset_config.name} does not exist, creating a new dataset in Azure ML.")
        data = Data(name=dataset_config.name, version=dataset_config.version, description=model_evaluator.config.experiment.description, path=dataset_config.path, type=AssetTypes.URI_FILE)

        return ml_client.data.create_or_update(data)
    except Exception as e:
        logger.exception("Failed to initialize dataset")
        raise e


def evaluate(ml_client: MLClient, config_path: str, compute_target: AmlCompute, environment: Environment, env_variables: dict[str, str | None], model_evaluator: ModelEvaluator, dataset: Data, logger: Logger) -> Job:
    logger.info("Initializing evaluation job on Azure ML...")

    job_command = command(
        experiment_name=model_evaluator.config.experiment.name,
        display_name=model_evaluator.config.experiment.name,
        inputs={
            "config": Input(
                type=AssetTypes.URI_FILE,
                path=config_path,
                mode=InputOutputModes.RO_MOUNT,
            ),
            "dataset": Input(
                type=AssetTypes.URI_FILE,
                path=dataset.path,
                mode=InputOutputModes.RO_MOUNT,
            ),
        },
        compute=compute_target.name,
        environment=environment,
        environment_variables=env_variables,
        code=str(Path.cwd().parent),
        command="cd " + os.path.basename(os.getcwd()) + " && uv sync && source .venv/bin/activate && uv run python -m evee.evaluate_locally --config ${{inputs.config}} --dataset ${{inputs.dataset}}",
    )

    return ml_client.jobs.create_or_update(job_command)


def main(config_path: str, env_path: str, stream_logs: bool):
    """Model evaluator for Azure ML-based evaluation."""

    # Load environment variables from .env file
    load_dotenv(dotenv_path=env_path, verbose=True)
    # Load the environment variables into the current process
    env_variables = dotenv_values(dotenv_path=env_path)
    env_variables["IS_AZURE_ML"] = "true"

    # setup logger
    logger = setup_logger("azureml_model_evaluator")

    model_evaluator = ModelEvaluator(config_path, load_config_only=True)
    prompt_evaluation_confirmation(model_evaluator)
    credential = authenticate(logger, model_evaluator.config.experiment.azure_ml.workspace.tenant_id)
    ml_client = init_ml_client(logger, model_evaluator, credential)
    compute_target = init_compute_target(ml_client, model_evaluator, logger)
    environment = init_environment(ml_client, model_evaluator, logger)
    dataset = init_dataset(ml_client, model_evaluator, logger)
    job = evaluate(ml_client, config_path, compute_target, environment, env_variables, model_evaluator, dataset, logger)
    if stream_logs:
        logger.info(f"Streaming logs for job: {job.name}")
        ml_client.jobs.stream(job.name)
    else:
        logger.info(f"Job {job.name} submitted successfully, you can check the status in Azure ML Studio and submit more jobs.")

def prompt_evaluation_confirmation(model_evaluator):
    console = Console()
    console.print("Calculating the number of model combinations to evaluate...", style="bold blue")
    count = 0
    for model in model_evaluator.config.experiment.models:
        model_combinations = model_evaluator.generate_args_combinations(model)
        count += len(model_combinations)
        console.print(f"Model [bold cyan]{model.name}[/bold cyan] has [bold yellow]{len(model_combinations)}[/bold yellow] combinations to evaluate.")
    
    console.print(f"\nTotal number of model combinations to evaluate: [bold red]{count}[/bold red]")
    
    # Use rich's Confirm for better UX
    if not Confirm.ask("Do you want to continue?", default=True):
        console.print("Evaluation cancelled.", style="bold red")
        exit(0)


if __name__ == "__main__":
    print(r"""
                                                                  
⠀⠀⠀⠀⠀⠀⣀⣠⣤⡔⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⡴⣧                             
⠀⠀⣀⣤⣶⣿⣿⣿⣿⣏⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢠⡾⠁⣼                            
⢠⣾⣿⣿⣿⣿⣿⣿⣿⣿⢷⣆⣤⣀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⣰⡟⠀⠀⣿                           
⣾⣿⣿⣟⢛⣛⣛⣛⣋⠭⠥⠿⣿⣿⣷⣤⠀⠀⠀⢀⣀⣀⣠⣀⡀⢿⡇⠀⣸⡇                          
⣿⣿⣿⠻⢧⠙⢯⡀⠈⠉⠙⠛⠳⢦⣝⢿⣷⢠⣾⣿⣿⣿⣿⣿⣯⣬⡥⢰⡟⠀                         
⢹⣯⣛⠯⢿⣾⣷⣍⡳⣤⣀⠀⠀⠀⠉⠳⣍⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡃⠀⠀    _____                
⠈⠹⣿⣿⣾⣿⣿⣿⣿⣷⣭⣛⠷⢦⣤⣤⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣿⣷⠀⠀   |  ___|                
⠀⠀⠈⠛⠿⣿⣿⣿⣿⣿⢋⣵⡾⣣⣤⣦⢻⣿⣿⣿⣻⠻⣿⣿⣿⡏⠖⢻⠀⠀   | |____   _____  ___   
⠀⠀⠀⠀⠀⠀⠈⠉⠉⣱⣿⡟⠼⣻⣿⣿⢸⣿⣿⡇⡛⠀⣿⣿⣿⣧⡠⣸⡇⠀   |  __\ \ / / _ \/ _ \   
⠀⠀⠀⠀⠀⠀⠀⠀⢠⣿⣿⣷⢹⣿⣿⣿⣏⢿⣿⣷⣕⣧⣿⣿⣿⢿⣿⡿⠀⠀   | |___\ V /  __/  __/   
⠀⠀⠀⠀⠀⠀⠀⠀⠸⣿⣿⣿⣠⢿⣿⡟⣿⣷⣭⣻⠿⢿⠿⠷⢞⣫⣵⠿⠀⠀   \____/ \_/ \___|\___|   
⠀⠀⠀⠀⠀⠀⠀⠀⢀⣿⣿⣿⡟⣎⢿⣧⢿⣿⣿⣿⣿⣿⣿⣿⣿⣿⡟⠀⠀⠀                           
⠀⠀⠀⠀⠀⠀⠀⠀⠸⣿⣿⣿⠁⠻⣷⡝⣩⣿⣿⣿⣿⣿⣿⣿⠿⠁⠀⠀⠀⠀                           
⠀⠀⠀⠀⠀⠀⠀⠀⠀⢻⣿⣿⠀⠀⠀⠀⣿⣿⣿⠉⠙⢻⢟⣿⡇⠀⠀⠀⠀⠀     Simplifying model evaluation                       
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⢹⣿⣿⡀⠀⠸⣿⣿⡇⠀⠀⠀⠀⠀                             
⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠀⠈⢿⢿⡧⠀⠀⠈⠉⠀⠀⠀⠀⠀⠀                              
""")

    parser = argparse.ArgumentParser(description="Model Evaluation Framework")
    parser.add_argument("-c", "--config", type=str, required=True, help="Path to config file")
    parser.add_argument("-e", "--env", type=str, default=".env", help="Path to .env file (default: .env)")
    parser.add_argument("-s", "--stream-logs", type=bool, default=True, help="Stream logs (default: True)")
    args = parser.parse_args()

    main(args.config, args.env, args.stream_logs)
