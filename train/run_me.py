import sys
import os
import argparse
import tensorflow as tf
import numpy as np
import random
import importlib.util

# Ensure the project root is in the Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from utils import logs
from pipeline.crossvalidation_pipeline import CrossvalidationPipeline as CV_Pipeline
from pipeline.final_model_pipeline import FinalModelPipeline

def load_params_from_file(params_file_path):
    spec = importlib.util.spec_from_file_location("params", params_file_path)
    params = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(params)
    return params

def main():
    parser = argparse.ArgumentParser(description="MDD-Net Training Pipeline")
    parser.add_argument('--params_file', required=True, help='Path to the experiment parameter file')
    args = parser.parse_args()

    params_file_path = os.path.abspath(args.params_file)
    print(f"Loading parameters from: {params_file_path}")
    if not os.path.exists(params_file_path):
        raise FileNotFoundError(f"Parameter file not found: {params_file_path}")
    
    params = load_params_from_file(params_file_path)

    random_seed = 234
    np.random.seed(random_seed)
    tf.random.set_seed(random_seed)
    random.seed(random_seed)
    print(f"Random seed set to {random_seed}")

    if params.logs['do_log']:
        logs.set_logging(params.logs['log_path'])
        print(f"Logs will be saved to: {params.logs['log_path']}")

    # --- CORRECTED CONTROL FLOW ---
    pipeline = None
    print(f"Initializing {params.pipeline_type} pipeline...")
    if params.pipeline_type == 'crossvalidation':
        pipeline = CV_Pipeline(params.task, params.data_params, params.pre_params, params.feature_params, params.model_params, params.pipeline_params, params.exp_name)
    elif params.pipeline_type == 'final_model':
        pipeline = FinalModelPipeline(params.task, params.data_params, params.pre_params, params.feature_params, params.model_params, params.pipeline_params, params.exp_name)
    else:
        raise ValueError(f"Unknown pipeline type specified: {params.pipeline_type}")
    
    # The .run() call is now guaranteed to execute after the pipeline is created.
    if pipeline:
        pipeline.run()
    # --- END OF FIX ---
    
    print("Pipeline execution finished.")

if __name__ == "__main__":
    main()
