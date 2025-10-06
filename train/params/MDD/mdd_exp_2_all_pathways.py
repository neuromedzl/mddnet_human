# /home/zlli/mddnet_human/train/params/MDD/mdd_exp_2_all_pathways.py

import config_path as path
import os

# --- Basic Experiment Info ---
exp_name = 'MDD_exp_2_all_pathways'
task = 'classification'

# --- Path Definitions ---
data_folder = '/home/zlli/mddnet_human/data/processed/'
pathway_folder = '/home/zlli/mddnet_human/data/pathways/MDD_Combined'

# --- Log and output settings ---
# DEFINED FIRST, so it can be referenced by other dictionaries
logs = {
    'do_log': True,
    'do_ckpt': True,
    'log_path': os.path.join(path.LOG_PATH, exp_name),
    'ckpt_path': os.path.join(path.LOG_PATH, exp_name, 'ckpt')
}

# --- Model Hyperparameters ---
model_type = 'mdd_net'
model_params = {
    'model_type': model_type,
    'params': {
        'dropout': 0.5,
        'kernel_l1': 0.01,
        'kernel_l2': 0.01,
        'activity_l1': 0.0,
        'activity_l2': 0.0,
        'lr': 0.001,
        'nb_epoch': 100,
        'batch_size': 32,
        'early_stopping_patience': 10,
        'pathway_file': os.path.join(pathway_folder, 'all_pathways.gmt'),
        'h_pathway_file': os.path.join(pathway_folder, 'all_relations.txt'),
        'entrez_gene_file': '',
        'log_path': logs['log_path'] # <-- THE CRITICAL MISSING KEY
    }
}

# --- Data loading settings ---
n_folds = 5
data_params = [
    {
        'id': 'mdd_data',
        'data_file': os.path.join(data_folder, 'train_val_data.npy'),
        'label_file': os.path.join(data_folder, 'train_val_labels.npy'),
        'cv_file': os.path.join(data_folder, 'cross_validation_splits.npy'),
        'n_folds': n_folds
    }
]

# --- Placeholder parameters ---
pre_params = {}
feature_params = {}

# --- Pipeline settings ---
pipeline_type = 'crossvalidation'
pipeline_params = {
    'params': {'n_splits': n_folds}
}

# --- Evaluation settings ---
evaluate = {
    'do_test': False,
    'do_val_eval': True
}
