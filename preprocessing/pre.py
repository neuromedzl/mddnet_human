# /home/zlli/mddnet_human/preprocessing/pre.py
import numpy as np
from sklearn.preprocessing import StandardScaler

def standard_scale(x_train, x_val):
    """
    Applies standard scaling to training and validation data.
    
    The scaler is FIT ONLY on the training data and then used to
    TRANSFORM both the training and validation data. This prevents
    data leakage from the validation set into the training process.
    """
    scaler = StandardScaler()
    
    # Fit the scaler on the training data and transform it
    x_train_scaled = scaler.fit_transform(x_train)
    
    # Use the same fitted scaler to transform the validation data
    x_val_scaled = scaler.transform(x_val)
    
    return x_train_scaled, x_val_scaled

