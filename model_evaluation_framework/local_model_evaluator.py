import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from tqdm.rich import tqdm

from model_evaluation_framework.evaluation_output import EvaluationOutput
from model_evaluation_framework.generation_output import GenerationOutput
from model_evaluation_framework.metrics_logger import MetricsLogger
from model_evaluation_framework.model_evaluator import ModelEvaluator
from model_evaluation_framework.results_analyzer import ResultsAnalyzer

FILE_NAME_LENGTH_LIMIT = 240

class LocalModelEvaluator(ModelEvaluator):
    """Model evaluator for local model evaluation."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._current_dir = Path(os.getcwd())
        self._current_experiment_dir = self._create_experiment_dir()
        self.metrics_logger = MetricsLogger(
            metrics_registry=self.metrics_registry,
            output_dir=self._current_experiment_dir,
            experiment_name=self.config.experiment.name,
            log_to_aml=self.config.experiment.log_metrics_to_azure_ml
        )

    def _load_dataset(self, dataset_config) -> List[Dict]:
        """Load dataset by key from the configuration.

        Args:
            dataset_key: Key to access the dataset in the configuration

        Returns:
            Loaded dataset
        """
        
        
        dataset_path = self._current_dir / dataset_config.path
        self.logger.debug(f"Loading dataset: {dataset_config.name} of type {dataset_config.type} from path: {dataset_path}")
        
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
                self.logger.exception(error_msg)
                raise ValueError(error_msg)
            
            self.logger.info(f"Successfully loaded dataset {dataset_config.name} with {len(dataset)} records")
            return dataset
        except Exception:
            self.logger.exception(f"Failed to load dataset {dataset_config.name}")
            raise

    def _generate_record(self, record: Dict[str, Any], generator_name: str, generator_model: Any, **kwargs) -> Dict[str, Any]:
        """Evaluate a single record using the specified generator and args combination.

        Args:
            record: Record to evaluate
            generator_name: Name of the generator to use
            generator_model: Generator model to use for evaluation (object)
            kwargs: Additional arguments for the generator model
        Returns:
            Evaluation result for the record
        """
        try:
            generator_output = generator_model.generate(input=record, connections_registry=self.connections_registry, **kwargs)
            self.logger.debug(f"Generated output: {generator_output}")
        except Exception:
            self.logger.exception(f"Generation failed for {generator_name} with args {kwargs}")
            raise
        
        return GenerationOutput(
            generator_output=generator_output,
            generator_name=generator_name,
            record=record,
            args=kwargs)
    
    def _evaluate_record(self, record: Dict[str, Any], generator_name: str, generator_model: Any, **kwargs) -> EvaluationOutput:
        """Generate output for a record and compute its metrics.

        Args:
            record: Record to evaluate
            generator_name: Name of the generator to use
            generator_model: Generator model to use for evaluation (object)
            kwargs: Additional arguments for the generator model
            
        Returns:
            EvaluationOutput containing generation output and computed metrics
        """
        start_time = time.perf_counter()
        generation_output = self._generate_record(record, generator_name, generator_model, **kwargs)
        response_time_ms = (time.perf_counter() - start_time) * 1000
        
        metrics = self._compute_metrics(generation_output)
        system_metrics = {"response_time" : {"response_time_ms": response_time_ms}}
        
        return EvaluationOutput(
            generation=generation_output,
            metrics=metrics,
            system_metrics=system_metrics
        )
    
    def _create_experiment_dir(self) -> str:
        """Create and return the experiment directory name with version and timestamp.
        
        Returns:
            Directory name for this experiment run
        """
        encoded_experiment_name = self._encode_experiment_name(self.config.experiment.name)
        version = self.config.experiment.version
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        experiment_dir = f"{encoded_experiment_name}_v{version}__{timestamp}"
        
        # Create the experiment directory
        output_path = self._current_dir / self.config.experiment.output_path / experiment_dir
        output_path.mkdir(parents=True, exist_ok=True)
        
        return output_path

    def _generate_unique_run_id(self, generator_name: str, args: Dict[str, Any]) -> str:
        """Generate a unique run ID for the evaluation.

        Returns:
            Unique run ID
        """
        suffix = args["_simplified_name"]

        remaining_chars = FILE_NAME_LENGTH_LIMIT - len(generator_name)
        if remaining_chars < 0:
            generator_name = generator_name[:FILE_NAME_LENGTH_LIMIT]
            remaining_chars = 0

        if len(suffix) > remaining_chars:
            # If suffix is too long, replace it with an 8 character hash
            json_str = json.dumps(args, sort_keys=True, separators=(',', ':'))
            suffix = hashlib.blake2b(json_str.encode(), digest_size=4).hexdigest()
        
        suffix = f"_{suffix}" if suffix else ""
        run_id = f"{generator_name}{suffix}"

        # clean to ensure valid file name
        return re.sub(r'[/:*?"<>|]', '_', run_id)
    
    def _encode_experiment_name(self, experiment_name: str) -> str:
        """Encode the experiment name to be used in the file name.

        Args:
            experiment_name: Name of the experiment
        Returns:
            Encoded experiment name
        """
        # Replace spaces with underscores and remove special characters
        return re.sub(r'[/\\:*?"<>|\s]', '_', experiment_name.lower())
    
    def _save_evaluation_result(self, evaluation_output: EvaluationOutput) -> None:
        """Save the evaluation results to a file.

        Args:
            evaluation_output: Evaluation output object containing the generation result and metrics
        """
        unique_run_id = self._generate_unique_run_id(
            generator_name=evaluation_output.generation.generator_name,
            args=evaluation_output.generation.args
        )
        
        # ensure the output directory exists
        output_path = self._current_experiment_dir / f"{unique_run_id}.jsonl"
        self.logger.debug(f"Output path: {output_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save the result to a file
        try:
            with open(output_path, "a") as f:
                output_dict = evaluation_output.to_dict()
                f.write(json.dumps(output_dict) + "\n")
            self.logger.debug(f"Successfully saved evaluation result to {output_path}")
        except Exception:
            self.logger.exception("Failed to save generation result")
            raise

    def _log_metric_results(self) -> None:
        """Log metric results using the metrics logger."""
        self.logger.info("Analyzing and logging results...")
        results_analyzer = ResultsAnalyzer(self.metrics_registry)

        result_paths = list(self._current_experiment_dir.glob("*.jsonl"))
        for path in result_paths:
            try:
                analyzed_results = results_analyzer.analyze_results(path)
                self.metrics_logger.log_results(analyzed_results, path)
            except Exception:
                self.logger.exception(f"Failed to analyze and log results for: {path}")
            
    def _compute_metrics(self, generation_output: GenerationOutput) -> Dict[str, Dict[str, Any]]:
        """Compute all registered metrics for a generation output.
        
        Args:
            generation_output: The generation output to compute metrics for
            
        Returns:
            Dictionary of metric results {'metric_name': {'score': value, ...}}
        """
        self.logger.debug(f"Computing metrics for generation output: {generation_output.to_dict()}")
            
        metric_results = {}
        
        for metric_name, metric in self.metrics_registry.items():
            try:
                self.logger.debug(f"Computing metric: {metric_name}")
                result = metric.compute(generation_output)
                metric_results[metric_name] = result
            except Exception:
                metric_results[metric_name] = None
                self.logger.exception(f"Failed to compute metric {metric_name} for generation output: {generation_output.to_dict()}")
                
        return metric_results
        
    def evaluate(self) -> Dict:
        """Evaluate all records using registered generators and connections.
        
        Returns:
            Dictionary containing evaluation results
        """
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
            sum(len(self.generators_registry[generator]["args"]) for generator in self.generators_registry)
        
        # Create progress bar
        progress_bar = tqdm(total=total_tasks, desc="✨ Evaluating records", unit="record")

        # Create a thread pool for concurrent processing
        raw_max_workers = getattr(self.config.experiment, 'max_workers', None)
        max_workers = int(raw_max_workers) if raw_max_workers != "" else None
        self.logger.debug(f"Creating thread pool for concurrent processing with max workers set to: {max_workers}")
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Iterate through the datasets specified in the configuration
            for dataset_name in datasets:
                self.logger.debug(f"Processing dataset: {dataset_name}")
                
                # Submit a task to the executor for every combination of generator and record in the dataset
                for generator in self.generators_registry.keys():
                    generator_model = self.generators_registry[generator]["model"]
                    generator_args_combinations = self.generators_registry[generator]["args"]

                    for generator_args in generator_args_combinations:
                        for record in datasets[dataset_name]:
                            self.logger.debug(f"Submitting evaluation task for record with generator: {generator}, and args: {generator_args}")
                            future = executor.submit(
                                self._evaluate_record,
                                record=record,
                                generator_name=generator,
                                generator_model=generator_model,
                                **generator_args
                            )
                            all_futures.append(future)

            # Wait for all futures to complete with progress bar
            for future in as_completed(all_futures):
                try:
                    evaluation_output = future.result()
                    self.logger.debug(f"Evaluation result: {evaluation_output}")
                    self._save_evaluation_result(evaluation_output)
                except Exception:
                    self.logger.exception("Error during evaluation")
                finally:
                    progress_bar.update(1)

        progress_bar.close()

        self._log_metric_results()

        self.logger.info("Evaluation completed successfully")
        results = {}
        return results
