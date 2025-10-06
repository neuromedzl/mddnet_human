# /home/zlli/mddnet_human/train/params/MDD/mdd_exp_1.py

# --- Set up all paths ---
import config_path as path
import os

# The name of the experiment
exp_name = 'MDD_exp_1'

# The folder where the processed data is stored
data_folder = os.path.join(path.DATA_PATH, 'processed')

# --- Location of data files ---
data_file = os.path.join(data_folder, 'train_val_data.npy')
label_file = os.path.join(data_folder, 'train_val_labels.npy')
cv_file = os.path.join(data_folder, 'cross_validation_splits.npy')

# --- Location of pathway files ---
pathway_folder = os.path.join(path.DATA_PATH, 'pathways/Reactome')
pathway_file = os.path.join(pathway_folder, 'ReactomePathways.gmt')
h_pathway_file = os.path.join(pathway_folder, 'ReactomePathwaysRelation.txt')
entrez_gene_file = '' # Not needed for our model which uses gene symbols

# --- Experiment settings ---
pipeline_type = 'crossvalidation'  # Use k-fold cross-validation
model_type = 'mdd_net'            # Use our custom MDD-Net model!
n_folds = 5                       # Number of cross-validation folds

# --- Model Hyperparameters ---
model_params = {
    'model_type': model_type,
    'params': {
        'dropout': 0.5,           # Regularization to prevent overfitting
        'kernel_l1': 0.01,        # L1 regularization encourages sparsity
        'kernel_l2': 0.01,
        'activity_l1': 0.0,
        'activity_l2': 0.0,
        'lr': 0.001,              # Learning rate for the optimizer
        'nb_epoch': 100,          # Number of training epochs
        'batch_size': 32,
        'early_stopping_patience': 10,
        'pathway_file': pathway_file,
        'h_pathway_file': h_pathway_file,
        'entrez_gene_file': entrez_gene_file
    }
}

# --- Data loading settings ---
data_params = {
    'data_file': data_file,
    'label_file': label_file,
    'cv_file': cv_file,
    'n_folds': n_folds
}

# --- Evaluation settings ---
evaluate = {
    'do_test': False, # Set to True after finding best model on validation sets
    'do_val_eval': True
}

# --- Log and output settings ---
logs = {
    'do_log': True,
    'do_ckpt': True,
    'log_path': os.path.join(path.LOG_PATH, exp_name),
    'ckpt_path': os.path.join(path.LOG_PATH, exp_name, 'ckpt')
}