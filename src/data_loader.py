import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_synthetic_data(n_samples=10000, n_features=20, random_state=42):
    """
    Generates synthetic data acting as a proxy for the CICIoT2023 dataset.
    Creates correlated features to make XAI evaluation meaningful.
    """
    np.random.seed(random_state)
    
    # Generate random features
    X = np.random.randn(n_samples, n_features)
    
    # Introduce explicit dependencies so models can learn them and XAI can find them
    # Feature 0, 1, and 2 will be the most important.
    y_prob = 1 / (1 + np.exp(-(X[:, 0] * 1.8 + X[:, 1] * 1.2 - X[:, 2] * 1.5 + np.random.randn(n_samples) * 0.5)))
    y = (y_prob > 0.5).astype(int)
    
    feature_names = ["flow_duration", "Header_Length", "Rate", "Srate", "Drate", "ack_count", 
                     "syn_count", "fin_count", "urg_count", "rst_count"] + [f"feature_{i}" for i in range(10, n_features)]
    
    df = pd.DataFrame(X, columns=feature_names)
    df['Label'] = y
    
    print(f"[Data Loader] Generated synthetic dataset with {n_samples} samples and {n_features} features.")
    print(f"[Data Loader] Class distribution: Benign (0): {sum(y==0)}, Malicious (1): {sum(y==1)}")
    return df

def preprocess_data(df, target_col='Label', test_size=0.2, random_state=42):
    """
    Splits and scales the data. Crucially, scaling is fit on the training data only
    to prevent data leakage (Stage 7).
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
    
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns, index=X_test.index)
    
    print("[Data Loader] Data preprocessed. Train shape:", X_train_scaled.shape, "Test shape:", X_test_scaled.shape)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
