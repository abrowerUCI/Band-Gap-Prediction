import numpy as np
import pickle

def load_data(path="data/features_1or2_stable.pkl", y_feature="band_gap"):
    with open(path, "rb") as f:
        data = pickle.load(f)
    
    X_df = data["X"]                          # Keep as DataFrame for column names
    X = X_df.values.astype(np.float32)
    y = data["y"]["band_gap"].values.astype(np.float32)
    
    print(f"Loaded {X.shape[0]} samples with {X.shape[1]} features")
    return X, y, X_df