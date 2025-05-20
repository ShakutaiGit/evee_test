from dotenv import load_dotenv
from pathlib import Path
import sys
import os

from model_evaluation_framework import LocalModelEvaluator, setup_logger

def main():
    try:
        # Set up basic logging for the main script
        logger = setup_logger("stanford_question_answering_dataset_evaluation")
        logger.info("Starting Stanford Question Answering Dataset Evaluation")
        
        # load .env file
        logger.info(f"Current working directory: {os.getcwd()}")
        logger.info("Loading environment variables from .env file")
        load_dotenv(verbose=True, override=True)
        
        # Get path to config file relative to this script
        script_dir = Path(__file__).parent
        config_path = script_dir / "config.yaml"
        
        # Check if the config file exists
        if not config_path.exists():
            logger.error(f"Config file not found: {config_path}")
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        logger.info("Initializing model evaluator")
        evaluator = LocalModelEvaluator(str(config_path))
        
        # Run evaluation
        logger.info("Starting evaluation process")
        results = evaluator.evaluate()
        
        logger.info("Evaluation completed successfully")
        return results
        
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}", exc_info=True)
        raise


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        sys.exit(1)
