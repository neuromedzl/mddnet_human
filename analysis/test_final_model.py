import numpy as np
import os
import sys
import tensorflow as tf
from sklearn.metrics import (accuracy_score, roc_auc_score, confusion_matrix, 
                             classification_report, precision_recall_curve, roc_curve, auc)
import matplotlib.pyplot as plt
import seaborn as sns

# Add project root to allow imports
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from model.layers_custom import SparseTF
from sklearn.preprocessing import StandardScaler

def test_model():
    print("--- Evaluating Final Model with Comprehensive Metrics ---")
    project_root = '/home/zlli/mddnet_human'
    
    # This should be the name of the final, validated model experiment
    model_name = 'MDD_final_validated_model' 
    
    model_path = os.path.join(project_root, f'_logs/{model_name}/final_model.h5')
    output_dir = os.path.join(project_root, f'_logs/{model_name}/evaluation_results')
    os.makedirs(output_dir, exist_ok=True)
    data_dir = os.path.join(project_root, 'data/processed')

    print(f"Loading model: {model_path}")
    custom_objects = {'SparseTF': SparseTF}
    model = tf.keras.models.load_model(model_path, custom_objects=custom_objects)

    # Load and scale data
    X_train = np.load(os.path.join(data_dir, 'train_val_data.npy'))
    X_test = np.load(os.path.join(data_dir, 'test_data.npy'))
    y_test = np.load(os.path.join(data_dir, 'test_labels.npy'))
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Make predictions
    y_pred_proba = model.predict(X_test_scaled).ravel()
    y_pred_class = (y_pred_proba > 0.5).astype(int)

    # --- 1. TEXT-BASED METRICS ---
    print("\n--- Performance on Independent Test Set ---")
    print(classification_report(y_test, y_pred_class, target_names=['Control', 'MDD']))

    # --- 2. FIGURE: CONFUSION MATRIX HEATMAP ---
    cm = confusion_matrix(y_test, y_pred_class)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Control', 'MDD'], yticklabels=['Control', 'MDD'])
    plt.title('Confusion Matrix on Independent Test Set')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    cm_path = os.path.join(output_dir, 'confusion_matrix.png')
    plt.savefig(cm_path)
    print(f"Confusion matrix plot saved to: {cm_path}")
    plt.close()

    # --- 3. FIGURE: PRECISION-RECALL (PR) CURVE ---
    precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
    pr_auc = auc(recall, precision)
    plt.figure(figsize=(7, 6))
    plt.plot(recall, precision, lw=2, color='blue', label=f'PR Curve (area = {pr_auc:0.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve on Independent Test Set')
    plt.legend(loc="lower left")
    plt.grid(True)
    pr_curve_path = os.path.join(output_dir, 'precision_recall_curve.png')
    plt.savefig(pr_curve_path)
    print(f"Precision-Recall curve saved to: {pr_curve_path}")
    plt.close()

    # --- 4. FIGURE: RECEIVER OPERATING CHARACTERISTIC (ROC) CURVE ---
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:0.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.grid(True)
    roc_curve_path = os.path.join(output_dir, 'roc_curve.png')
    plt.savefig(roc_curve_path)
    print(f"ROC curve saved to: {roc_curve_path}")
    plt.close()

if __name__ == '__main__':
    test_model()
