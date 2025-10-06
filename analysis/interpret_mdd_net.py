# /home/zlli/mddnet_human/analysis/interpret_mdd_net.py
import sys
import os
# Add project root to path to allow imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import tensorflow as tf
from model.builders.mdd_models import build_mdd_net
from deepexplain.tensorflow import DeepLIFT

def interpret_model(params_file, model_checkpoint, output_dir):
    """
    Loads a trained MDD-Net model and calculates gene and pathway importance scores.
    """
    # --- 1. Load Data and Metadata ---
    print("--- Loading data and metadata ---")
    # Dynamically load the experiment parameters
    from importlib.machinery import SourceFileLoader
    params = SourceFileLoader("params", params_file).load_module()

    # We will calculate importance scores on the independent test set
    data_folder = os.path.dirname(params.data_params[0]['data_file'])
    X_test = np.load(os.path.join(data_folder, 'test_data.npy'))
    y_test = np.load(os.path.join(data_folder, 'test_labels.npy'))

    with open(os.path.join(data_folder, 'gene_list.txt'), 'r') as f:
        gene_list = [line.strip() for line in f.readlines()]

    # Load pathway names from the GMT file
    pathway_df = pd.read_csv(params.model_params['params']['pathway_file'], sep='\t', header=None)
    pathway_names = pd.Series(pathway_df.iloc[:, 1].values, index=pathway_df.iloc[:, 0].values).to_dict()

    # --- 2. Build and Load Trained Model ---
    print("--- Building and loading trained model ---")
    model_args = params.model_params['params']
    model = build_mdd_net(model_args, gene_list)
    model.load_weights(model_checkpoint)
    print(f"Successfully loaded model weights from {model_checkpoint}")

    # --- 3. Calculate Importance Scores with DeepLIFT ---
    print("--- Calculating importance scores with DeepLIFT ---")
    # We need a "reference" or "background" to compare against.
    # A common choice is an all-zeros input.
    reference = np.zeros_like(X_test[:1]) 

    # Get the gene and pathway layers by name
    gene_layer = model.get_layer('gene_layer')
    pathway_layer = model.get_layer('pathway_layer')

    # DeepLIFT requires the model's output tensor and input tensor
    with tf.GradientTape() as tape:
        # We are interested in the final output neuron
        final_output = model.output

        # The DeepLIFT explainer
        explainer = DeepLIFT(model, reference, [gene_layer.output, pathway_layer.output], model.input)

        # Calculate attribution scores for all test samples
        attribution_scores = explainer.explain(X_test)

        # Sum the absolute scores across all samples to get a total importance score
        gene_importance = np.sum(np.abs(attribution_scores[0]), axis=0)
        pathway_importance = np.sum(np.abs(attribution_scores[1]), axis=0)

    # --- 4. Save Results ---
    print("--- Saving results ---")
    os.makedirs(output_dir, exist_ok=True)

    # Gene Importance
    gene_scores_df = pd.DataFrame({'gene': gene_list, 'importance': gene_importance})
    gene_scores_df = gene_scores_df.sort_values('importance', ascending=False)
    gene_output_file = os.path.join(output_dir, 'gene_importance.csv')
    gene_scores_df.to_csv(gene_output_file, index=False)
    print(f"Top 10 Genes:\n{gene_scores_df.head(10)}")

    # Pathway Importance
    pathway_ids = pathway_layer.get_weights()[0].T.sum(axis=1) != 0 # Hacky way to get pathway names in order
    pathway_list = np.array(list(pathway_names.keys()))

    pathway_scores_df = pd.DataFrame({'pathway_id': pathway_list, 'importance': pathway_importance})
    pathway_scores_df['pathway_name'] = pathway_scores_df['pathway_id'].map(pathway_names)
    pathway_scores_df = pathway_scores_df.sort_values('importance', ascending=False)
    pathway_output_file = os.path.join(output_dir, 'pathway_importance.csv')
    pathway_scores_df.to_csv(pathway_output_file, index=False)
    print(f"\nTop 10 Pathways:\n{pathway_scores_df.head(10)}")

    print(f"\nInterpretation complete. Results saved to {output_dir}")


if __name__ == '__main__':
    # --- CONFIGURATION ---
    # Path to the same parameter file you used for training
    PARAMS_FILE = '/home/zlli/mddnet_human/train/params/MDD/mdd_exp_2_all_pathways.py'

    # The training process created a log directory. Inside, find the 'ckpt' folder.
    # Pick one of the trained models from a fold, e.g., 'model_fold_0.h5'.
    # You will need to find the exact name from your log directory.
    MODEL_CHECKPOINT = '/home/zlli/mddnet_human/_logs/MDD_exp_2_all_pathways/ckpt/model_fold_0.h5' # <-- UPDATE THIS PATH

    # Where to save the output CSV files
    OUTPUT_DIR = '/home/zlli/mddnet_human/analysis/results/MDD_exp_2'

    interpret_model(PARAMS_FILE, MODEL_CHECKPOINT, OUTPUT_DIR)