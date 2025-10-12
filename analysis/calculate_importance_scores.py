# /home/zlli/mddnet_human/analysis/calculate_importance_scores.py

import numpy as np
import pandas as pd
import os
import sys
import tensorflow as tf

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.layers_custom import SparseTF 
from model import pathway_connection as pc

def calculate_and_save_importance():
    project_root = '/home/zlli/mddnet_human'
    
    # --- This is the final, validated model we are interpreting ---
    model_name = 'mdd_net_model_human' 
    
    log_dir = os.path.join(project_root, f'_logs/{model_name}')
    model_path = os.path.join(log_dir, 'final_model.h5')
    data_dir = os.path.join(project_root, 'data/processed')
    pathway_dir = os.path.join(project_root, 'data/pathways/MDD_Combined')

    print(f"--- Running Interpretation for model: {model_name} ---")
    
    print("Loading final trained model...")
    custom_objects = {'SparseTF': SparseTF} 
    model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)

    print("Loading independent test data...")
    X_test_np = np.load(os.path.join(data_dir, 'test_data.npy'))
    X_test = tf.convert_to_tensor(X_test_np, dtype=tf.float32)

    with open(os.path.join(data_dir, 'gene_list.txt'), 'r') as f:
        gene_list = [line.strip() for line in f.readlines()]

    _, pathway_names, _, _, _ = pc.load_pathway(
        os.path.join(pathway_dir, 'all_pathways.gmt'), 
        '', '', target_gene_list=gene_list
    )

    print("Calculating importance scores for Genes...")
    with tf.GradientTape() as tape:
        tape.watch(X_test)
        predictions = model(X_test, training=False)
    
    gradients = tape.gradient(predictions, X_test)
    input_x_gradient = X_test * gradients
    total_gene_importance = np.sum(np.abs(input_x_gradient.numpy()), axis=0)

    # --- Save results to the correct directory ---
    output_dir = os.path.join(log_dir, 'interpretation_results')
    os.makedirs(output_dir, exist_ok=True)

    gene_importance_df = pd.DataFrame({
        'gene': gene_list,
        'importance': total_gene_importance
    }).sort_values(by='importance', ascending=False)
    gene_importance_df.to_csv(os.path.join(output_dir, 'gene_importance.csv'), index=False)
    
    print(f"\nInterpretation complete! Gene importance saved in:\n{output_dir}")
    print("\nTop 10 Genes:")
    print(gene_importance_df.head(10))

if __name__ == '__main__':
    calculate_and_save_importance()
