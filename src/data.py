import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LassoCV, RidgeCV

def load_data(path="data/features_1or2_stable.pkl", y_feature="band_gap"):
    with open(path, "rb") as f:
        data = pickle.load(f)
    
    X_df = data["X"]                          # Keep as DataFrame for column names
    X = X_df.values.astype(np.float32)
    y = data["y"]["band_gap"].values.astype(np.float32)
    
    print(f"Loaded {X.shape[0]} samples with {X.shape[1]} features")
    return X, y, X_df

def split_and_scale(X, y, SEED, n_bins=10):
    """
    Splits, stratifies scales X and y data into training, validation, and test data.

    Args:
        X: input data
        y: output date
    
    Return:
        scaled X and y train, validation, and test data, fitted y_scaler
    """
    bins = np.quantile(y, np.linspace(0, 1, n_bins + 1)[1:-1])
    strata = np.digitize(y, bins)

    X_tr, X_n, y_tr, y_n, s_tr, s_n = train_test_split(X, y, strata, train_size=0.7, random_state=SEED, stratify=strata)
    X_va, X_te, y_va, y_te = train_test_split(X_n, y_n, train_size=0.5, random_state=SEED, stratify=s_n)

    X_scaler = StandardScaler()
    X_tr = X_scaler.fit_transform(X_tr)
    X_va = X_scaler.transform(X_va)
    X_te = X_scaler.transform(X_te)

    y_scaler = StandardScaler()
    y_tr = y_scaler.fit_transform(y_tr)
    y_va = y_scaler.transform(y_va)
    y_te = y_scaler.transform(y_te)

    return X_tr, X_va, X_te, y_tr, y_va, y_te, y_scaler


def regularization(X_tr, y_tr, X_va, method=None, folds=5, seed=0):
    if method == None:
        return None
    elif method == "Lasso":
        lasso = LassoCV(cv=folds, random_state=seed)
        lasso.fit(X_tr, y_tr)
        lasso.predict(X_va)