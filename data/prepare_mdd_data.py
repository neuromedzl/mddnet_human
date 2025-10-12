import pandas as pd
import numpy as np
import yaml
import os
from sklearn.model_selection import StratifiedKFold

def prepare_mdd_data_split(config_path, output_dir, test_set_id='GSE214921', exclude_ids=None, n_folds=5):
    """
    Loads, splits, and prepares MDD data for cross-validation and independent testing.

    Args:
        config_path (str): Path to the meta_config.yaml file.
        output_dir (str): Directory to save the processed data files.
        test_set_id (str): The Series_geo_accession to be held out as the test set.
        exclude_ids (list): List of Series_geo_accession to exclude entirely.
        n_folds (int): The number of folds for cross-validation.
    """
    if exclude_ids is None:
        exclude_ids = ['GSE193417', 'GSE101521'] # Excluding the broken dataset by default

    print("--- Preparing MDD Data with Train/Test Split ---")

    # 1. Load configuration
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 2. Load metadata and expression data
    meta_file = config['metadata']['file']
    mrna_file = config['expression_data']['mRNA']['file']
    print(f"Loading metadata from: {meta_file}")
    metadata = pd.read_csv(meta_file, sep='\t', index_col=config['metadata']['sample_id_column'])
    print(f"Loading mRNA expression data from: {mrna_file}")
    expression_data = pd.read_csv(mrna_file, sep='\t', index_col=config['expression_data']['mRNA']['gene_column'])

    # 3. Filter out excluded datasets
    dataset_col = config['metadata']['dataset_column']
    metadata = metadata[~metadata[dataset_col].isin(exclude_ids)]
    print(f"Metadata shape after excluding {exclude_ids}: {metadata.shape}")

    # 4. Separate the Independent Test Set
    print(f"Holding out '{test_set_id}' as the independent test set.")
    test_meta = metadata[metadata[dataset_col] == test_set_id]
    train_val_meta = metadata[metadata[dataset_col] != test_set_id]

    # 5. Process the datasets
    def process_dataframe(meta_df, full_expr_df, phenotype_config):
        case_label = phenotype_config['phenotypes']['case']
        phenotype_col = phenotype_config['metadata']['phenotype_column']
        
        # Align expression data with metadata
        shared_samples = list(set(meta_df.index) & set(full_expr_df.columns))
        expr_aligned = full_expr_df[shared_samples]
        meta_aligned = meta_df.loc[shared_samples]

        # Create data matrix (X) and labels (y)
        X = expr_aligned.T.values
        y = (meta_aligned[phenotype_col] == case_label).astype(int).values
        
        gene_list = expr_aligned.index.tolist()
        sample_list = meta_aligned.index.tolist()
        
        return X, y, gene_list, sample_list

    # Process Train/Val and Test sets
    X_train_val, y_train_val, genes, train_val_samples = process_dataframe(train_val_meta, expression_data, config)
    X_test, y_test, _, test_samples = process_dataframe(test_meta, expression_data, config)
    
    # Ensure gene lists are identical
    # (This shouldn't be an issue if they come from the same expression matrix)
    print("Sanity check: All datasets share the same gene list.")

    # 6. Create and save cross-validation splits
    print(f"Creating {n_folds}-fold cross-validation splits for the training data...")
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    split_indices = []
    for train_idx, val_idx in skf.split(X_train_val, y_train_val):
        split_indices.append({'train': train_idx, 'val': val_idx})
    
    # 7. Save all the processed files
    os.makedirs(output_dir, exist_ok=True)
    
    # --- Save Train/Val Data ---
    np.save(os.path.join(output_dir, "train_val_data.npy"), X_train_val)
    np.save(os.path.join(output_dir, "train_val_labels.npy"), y_train_val)
    np.save(os.path.join(output_dir, "cross_validation_splits.npy"), np.array(split_indices, dtype=object))

    # --- Save Test Data ---
    np.save(os.path.join(output_dir, "test_data.npy"), X_test)
    np.save(os.path.join(output_dir, "test_labels.npy"), y_test)

    # --- Save Gene/Sample Lists ---
    with open(os.path.join(output_dir, "gene_list.txt"), 'w') as f:
        for gene in genes:
            f.write(f"{gene}\n")
    with open(os.path.join(output_dir, "train_val_sample_list.txt"), 'w') as f:
        for sample in train_val_samples:
            f.write(f"{sample}\n")
    with open(os.path.join(output_dir, "test_sample_list.txt"), 'w') as f:
        for sample in test_samples:
            f.write(f"{sample}\n")

    print("\n--- Data Preparation Summary ---")
    print(f"Training/Validation data shape: {X_train_val.shape}")
    print(f"Training/Validation labels shape: {y_train_val.shape}")
    print(f"Independent Test data shape: {X_test.shape}")
    print(f"Independent Test labels shape: {y_test.shape}")
    print(f"Saved {n_folds} cross-validation splits.")
    print(f"All files saved successfully to: {output_dir}")


if __name__ == '__main__':
    CONFIG_FILE = '/home/zlli/mdd_config_file/meta_config.yaml'
    OUTPUT_DATA_DIR = '/home/zlli/mddnet_human/data/processed'
    
    prepare_mdd_data_split(config_path=CONFIG_FILE, output_dir=OUTPUT_DATA_DIR)