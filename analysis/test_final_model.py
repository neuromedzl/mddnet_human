import numpy as np
import os
import sys
import tensorflow as tf
from sklearn.metrics import accuracy_score, roc_auc_score
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model.layers_custom import SparseTF
from preprocessing import pre

def test_model():
    print("--- Evaluating Final Model on Independent Test Set ---")
    project_root = '/home/zlli/mddnet_human'
    model_path = os.path.join(project_root, '_logs/MDD_final_model/final_model.h5')
    data_dir = os.path.join(project_root, 'data/processed')

    # Load Model
    custom_objects = {'SparseTF': SparseTF}
    model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)

    # Load Data
    X_train = np.load(os.path.join(data_dir, 'train_val_data.npy'))
    X_test = np.load(os.path.join(data_dir, 'test_data.npy'))
    y_test = np.load(os.path.join(data_dir, 'test_labels.npy'))

    # IMPORTANT: Scale the test data using a scaler fitted ONLY on the training data
    scaler = pre.StandardScaler()
    scaler.fit(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Evaluate
    y_pred_proba = model.predict(X_test_scaled).ravel()
    y_pred_class = (y_pred_proba > 0.5).astype(int)

    accuracy = accuracy_score(y_test, y_pred_class)
    auc = roc_auc_score(y_test, y_pred_proba)

    print("\n--- Performance on Independent Test Set ---")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"AUC:      {auc:.4f}")

if __name__ == '__main__':
    test_model()