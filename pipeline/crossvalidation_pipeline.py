import logging
import numpy as np
import pandas as pd
import yaml
from os.path import join, dirname

from data.data_access import Data
from preprocessing import pre
from model.builders.mdd_models import build_mdd_net
from tensorflow.keras.callbacks import EarlyStopping

class CrossvalidationPipeline:
    def __init__(self, task, data_params, pre_params, feature_params, model_params, pipeline_params, exp_name):
        self.task = task
        self.data_params = data_params[0]
        self.model_params = model_params
        self.pipeline_params = pipeline_params
        self.exp_name = exp_name
        self.directory = self.model_params['params']['log_path']

    def run(self):
        logging.info('loading data....')
        data = Data(**self.data_params)
        X = data.get_data()
        y = data.get_labels()
        cv_splits = data.get_cv_splits()

        # --- THE CRITICAL FIX ---
        # Load the gene list that corresponds to the columns of X
        gene_list_file = join(dirname(self.data_params['data_file']), 'gene_list.txt')
        with open(gene_list_file, 'r') as f:
            gene_list = [line.strip() for line in f.readlines()]
        logging.info(f"Loaded {len(gene_list)} genes for model alignment.")
        # --- END OF FIX ---

        logging.info('Starting cross-validation...')
        
        scores = []
        fold_num = 0
        for split in cv_splits:
            train_index, val_index = split['train'], split['val']
            logging.info(f'--- FOLD {fold_num + 1}/{len(cv_splits)} ---')

            x_train, x_val = X[train_index], X[val_index]
            y_train, y_val = y[train_index], y[val_index]

            logging.info("Applying standard scaling to the data...")
            x_train, x_val = pre.standard_scale(x_train, x_val)

            logging.info("Building and compiling the MDD-Net model...")
            model_args = self.model_params['params']
            # Pass the loaded gene_list to the model builder
            model = build_mdd_net(model_args, gene_list=gene_list)
            
            model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
            model.summary() # Print model summary

            early_stopping = EarlyStopping(
                monitor='val_loss', 
                patience=model_args.get('early_stopping_patience', 10),
                restore_best_weights=True
            )

            logging.info("Fitting the model...")
            history = model.fit(
                x_train, y_train,
                epochs=model_args.get('nb_epoch', 100),
                batch_size=model_args.get('batch_size', 32),
                validation_data=(x_val, y_val),
                callbacks=[early_stopping],
                verbose=2
            )

            logging.info("Evaluating the model on the validation set...")
            loss, accuracy = model.evaluate(x_val, y_val, verbose=0)
            score = {'accuracy': accuracy, 'loss': loss}
            scores.append(score)
            logging.info(f"Fold {fold_num + 1} score: {score}")

            fold_num += 1

        logging.info("\n--- Cross-Validation Complete ---")
        scores_df = pd.DataFrame(scores)
        mean_scores = scores_df.mean()
        std_scores = scores_df.std()

        logging.info("Fold-by-fold scores:")
        logging.info(scores_df)
        logging.info("\nAverage scores:")
        logging.info(mean_scores)
        logging.info("\nStandard deviation of scores:")
        logging.info(std_scores)

        scores_df.to_csv(join(self.directory, 'cv_scores.csv'))
        mean_scores.to_csv(join(self.directory, 'cv_mean_scores.csv'))
