# /home/zlli/mddnet_human/data/data_access.py
import numpy as np
import logging

class Data:
    """
    A simple, generic data loader for the MDD-Net project.
    It loads data from the .npy files created by our prepare_mdd_data.py script.
    """
    def __init__(self, data_file, label_file, cv_file, n_folds, **kwargs):
        logging.info("Initializing Generic Data Loader")
        self.data_file = data_file
        self.label_file = label_file
        self.cv_file = cv_file
        self.n_folds = n_folds

        self.load_data()

    def load_data(self):
        logging.info(f"Loading data from {self.data_file}")
        self.data = np.load(self.data_file)
        
        logging.info(f"Loading labels from {self.label_file}")
        self.labels = np.load(self.label_file)

        logging.info(f"Loading CV splits from {self.cv_file}")
        self.cv_splits = np.load(self.cv_file, allow_pickle=True)
        
        logging.info("Data loading complete.")
        logging.info(f"Data shape: {self.data.shape}")
        logging.info(f"Labels shape: {self.labels.shape}")

    def get_data(self):
        return self.data

    def get_labels(self):
        return self.labels

    def get_cv_splits(self):
        return self.cv_splits
