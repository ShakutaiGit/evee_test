from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
from model_evaluation_framework.generation_output import GenerationOutput
from model_evaluation_framework.model_evaluator import ModelEvaluator, Connection
import pandas as pd
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm.rich import tqdm
import re


class LocalModelEvaluator(ModelEvaluator):
    """Model evaluator for local model evaluation."""

    def _load_dataset(self, dataset_config) -> List[Dict]:
        """Load dataset by key from the configuration.

        Args:
            dataset_key: Key to access the dataset in the configuration

        Returns:
            Loaded dataset
        """
        
        self.logger.debug(f"Loading dataset: {dataset_config.name} of type {dataset_config.type}")
        # Get path to dataset file relative to this python class
        current_dir = Path(__file__).parent.parent.parent
        dataset_path = current_dir / dataset_config.path
        self.logger.debug(f"Dataset path: {dataset_path}")
        
        # load the dataset based on its type
        try:
            if dataset_config.type == "csv":
                # Load CSV dataset
                dataset = pd.read_csv(dataset_path)
            elif dataset_config.type == "json":
                # Load JSON dataset
                with open(dataset_path, "r") as f:
                    dataset = json.load(f)
            elif dataset_config.type == "jsonl":
                # Load JSONL dataset
                with open(dataset_path, "r") as f:
                    dataset = [json.loads(line) for line in f]
            else:
                error_msg = f"Unsupported dataset type: {dataset.type}"
                self.logger.error(error_msg)
                raise ValueError(error_msg)
            
            self.logger.info(f"Successfully loaded dataset {dataset_config.name} with {len(dataset)} records")
            return dataset
        except Exception as e:
            error_msg = f"Failed to load dataset {dataset_config.name}: {str(e)}"
            self.logger.error(error_msg)
            raise

    def _generate_record(self, record: Dict[str, Any], generator_name: str, generator_model: Any, connection_name: str, connection: Connection, **kwargs) -> Dict[str, Any]:
        """Evaluate a single record using the specified generator and connection.

        Args:
            record: Record to evaluate
            generator_name: Name of the generator to use
            generator_model: Generator model to use for evaluation (object)
            connection_name: Name of the connection to use
            connection: Connection object to use for evaluation
            kwargs: Additional arguments for the generator model
        Returns:
            Evaluation result for the record
        """
        try:
            generator_output = generator_model.generate(input=record, connection=connection, **kwargs)
            self.logger.debug(f"Generated output: {generator_output}")
        except Exception as e:
            self.logger.error(f"Generation failed for {generator_name} with connection {connection_name}: {str(e)}")
            raise
        
        return GenerationOutput(
            generator_output=generator_output,
            generator_name=generator_name,
            connection_name=connection_name,
            record=record,
            args=kwargs)
    
    def _generate_unique_run_id(self, experiment_name: str, generator_name: str, connection_name: str, args: Dict[str, Any]) -> str:
        """Generate a unique run ID for the evaluation.

        Returns:
            Unique run ID
        """
        
        encoded_experiment_name = self._encode_experiment_name(experiment_name)
        
        # args are a dictionary key (string) and array of values, flatten them into a single string
        # e.g. {"arg1": ["value1"], "arg2": ["value2a", "value2b"]} -> "arg1_value1_arg2_value2a_value2b"
        flat_args = "_".join([f"{key}_{str(value) if not isinstance(value, (list, tuple)) else '_'.join(map(str, value))}" for key, value in args.items()])
        
        return f"exp_{encoded_experiment_name}_gen_{generator_name}_con_{connection_name}_args_{flat_args}"
    
    def _encode_experiment_name(self, experiment_name: str) -> str:
        """Encode the experiment name to be used in the file name.

        Args:
            experiment_name: Name of the experiment
        Returns:
            Encoded experiment name
        """
        # Replace spaces with underscores and remove special characters
        return re.sub(r'[/\\:*?"<>|\s]', '_', experiment_name.lower())
    
    def _save_generation_result(self, result: GenerationOutput) -> None:
        """Save the generation result to a file.

        Args:
            result: Generation output object containing the result
        """
        unique_run_id = self._generate_unique_run_id(
            experiment_name=self.config.experiment.name,
            generator_name=result.generator_name,
            connection_name=result.connection_name,
            args=result.args
        )
        
        # Get path to output file relative to this python class
        current_dir = Path(__file__).parent.parent.parent
        output_path = current_dir / self.config.experiment.output_path / f"{unique_run_id}.jsonl"
        
        # ensure the output directory exists, create it if not
        self.logger.debug(f"Output path: {output_path}")
        output_dir = output_path.parent
        if not output_dir.exists():
            output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save the result to a file
        try:
            with open(output_path, "a") as f:
                f.write(json.dumps(result.to_dict()) + "\n")
            self.logger.debug(f"Successfully saved generation result to {output_path}")
        except Exception as e:
            error_msg = f"Failed to save generation result: {str(e)}"
            self.logger.error(error_msg)
            raise

    def evaluate(self, **kwargs: Any) -> Dict[str, Any]:
        """Evaluate models on datasets using registered generators.

        Args:
            **kwargs: Additional evaluation parameters

        Returns:
            Dictionary containing evaluation results
        """
        self.logger.info("Starting model evaluation")

        # Initialize list to store all futures
        all_futures = []
        
        # Load datasets specified in the configuration
        self.logger.info("Loading datasets for evaluation")
        datasets = {}
        for dataset_config in self.config.experiment.datasets:
            self.logger.info(f"Processing dataset: {dataset_config.name}")
            # Load each dataset specified in the configuration
            datasets[dataset_config.name] = self._load_dataset(dataset_config)
        
        # Calculate total number of tasks for progress bar
        total_tasks = sum(len(datasets[dataset_name]) for dataset_name in datasets) * \
            sum(len(generator.connections) for generator in self.config.experiment.generators) * \
            sum(len(self.generators_registry[generator]["args"]) for generator in self.generators_registry)
        
        # Create progress bar
        progress_bar = tqdm(total=total_tasks, desc="✨ Evaluating records", unit="record")

        # Create a thread pool for concurrent processing
        max_workers = getattr(self.config.experiment, 'max_workers', None)
        self.logger.debug(f"Creating thread pool for concurrent processing with max workers set to: {max_workers}")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Iterate through the datasets specified in the configuration
            for dataset_name in datasets:
                self.logger.debug(f"Processing dataset: {dataset_name}")
                
                # Submit a task to the executor for every combination of generator, connection, and record in the dataset
                for generator in self.generators_registry.keys():
                    generator_model = self.generators_registry[generator]["model"]
                    generator_config = self.generators_registry[generator]["config"]
                    generator_args_combinations = self.generators_registry[generator]["args"]
                    for connection_name in generator_config.connections:
                        connection = self.connections_registry[connection_name]
                        
                        for generator_args in generator_args_combinations:
                            for record in datasets[dataset_name]:
                                self.logger.debug(f"Submitting evaluation task for record with generator: {generator}, connection: {connection_name} and args: {generator_args}")
                                future = executor.submit(
                                    self._generate_record,
                                    record=record,
                                    generator_name=generator,
                                    generator_model=generator_model,
                                    connection_name=connection_name,
                                    connection=connection,
                                    **generator_args
                                )
                                all_futures.append(future)

            # Wait for all futures to complete with progress bar
            for future in as_completed(all_futures):
                try:
                    result = future.result()
                    self.logger.debug(f"Evaluation result: {result}")
                    self._save_generation_result(result)
                    progress_bar.update(1)
                except Exception as e:
                    self.logger.error(f"Error during evaluation: {str(e)}")
                    progress_bar.update(1)

        progress_bar.close()
        
        self.logger.info("Evaluation completed successfully")
        results = {}
        return results
