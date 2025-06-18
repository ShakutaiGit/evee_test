
from dotenv import load_dotenv

from model_evaluation_framework.model_evaluator import ModelEvaluator
from model_evaluation_framework.logger import setup_logger
import argparse

def main(config_path: str, env_path: str) -> None:
    
    print("Starting local model evaluation, loading environment variables file.")
    
    load_dotenv(dotenv_path=env_path, verbose=True)
    logger = setup_logger("local_model_evaluator")

    model_evaluator = ModelEvaluator(config_path)

    # TODO: handle data loading in a separate method, not inside model_evaluator
    dataset = model_evaluator.load_dataset(model_evaluator.config.experiment.dataset)

    model_evaluator.evaluate(dataset)       

    model_evaluator.log_metric_results()
    logger.info("Evaluation completed successfully")
    
if __name__ == "__main__":
    print(r"""
 __  __           _      _   _____            _             _   _             
|  \/  | ___   __| | ___| | | ____|_   ____ _| |_   _  __ _| |_(_) ___  _ __  
| |\/| |/ _ \ / _` |/ _ \ | |  _| \ \ / / _` | | | | |/ _` | __| |/ _ \| '_ \ 
| |  | | (_) | (_| |  __/ | | |___ \ V / (_| | | |_| | (_| | |_| | (_) | | | |
|_|  |_|\___/ \__,_|\___|_| |_____| \_/ \__,_|_|\__,_|\__,_|\__|_|\___/|_| |_|
                                                                             
 _____                                            _    
|  ___| __ __ _ _ __ ___   _____      _____  _ __| | __
| |_ | '__/ _` | '_ ` _ \ / _ \ \ /\ / / _ \| '__| |/ /
|  _|| | | (_| | | | | | |  __/\ V  V / (_) | |  |   < 
|_|  |_|  \__,_|_| |_| |_|\___| \_/\_/ \___/|_|  |_|\_\\
                                                       
""")

    parser = argparse.ArgumentParser(description='Model Evaluation Framework')
    parser.add_argument('-c', '--config', type=str, required=True, help='Path to config file')
    parser.add_argument('-e', '--env', type=str, default='.env', help='Path to .env file (default: .env)')
    args = parser.parse_args()

    main(args.config, args.env)
