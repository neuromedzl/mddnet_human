import logging
import numpy as np
from os.path import join, dirname
from data.data_access import Data
from preprocessing import pre
from model.builders.mdd_models import build_mdd_net
from tensorflow.keras.callbacks import EarlyStopping

class FinalModelPipeline:
    def __init__(self, task, data_params, pre_params, feature_params, model_params, pipeline_params, exp_name):
        self.data_params = data_params[0]
        self.model_params = model_params
        self.directory = self.model_params['params']['log_path']

    def run(self):
        logging.info('Loading all training data for final model...')
        data = Data(**self.data_params)
        X = data.get_data()
        y = data.get_labels()

        gene_list_file = join(dirname(self.data_params['data_file']), 'gene_list.txt')
        with open(gene_list_file, 'r') as f:
            gene_list = [line.strip() for line in f.readlines()]
        logging.info(f"Loaded {len(gene_list)} genes for model alignment.")

        logging.info("Applying standard scaling to the data...")
        # We create a dummy validation set to fit the scaler, but don't use it for training
        scaler = pre.StandardScaler()
        X_scaled = scaler.fit_transform(X)

        logging.info("Building and compiling the final MDD-Net model...")
        model_args = self.model_params['params']
        model = build_mdd_net(model_args, gene_list=gene_list)
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        model.summary()

        logging.info("Fitting the final model on all training data...")
        # No validation data or early stopping; we train for a fixed number of epochs
        model.fit(
            X_scaled, y,
            epochs=20, # A reasonable number of epochs for a final model
            batch_size=model_args.get('batch_size', 32),
            verbose=2
        )

        # Save the final trained model
        model_save_path = join(self.directory, 'final_model.h5')
        logging.info(f"Saving final trained model to: {model_save_path}")
        model.save(model_save_path)
