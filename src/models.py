import time
import xgboost as xgb
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

def train_decision_tree(X_train, y_train, random_state=42):
    print("[Models] Training Decision Tree...")
    model = DecisionTreeClassifier(max_depth=5, random_state=random_state)
    start_time = time.time()
    model.fit(X_train, y_train)
    print(f"[Models] Decision Tree trained in {time.time() - start_time:.4f}s")
    return model

def train_xgboost(X_train, y_train, random_state=42):
    print("[Models] Training XGBoost...")
    model = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=random_state, eval_metric='logloss')
    start_time = time.time()
    model.fit(X_train, y_train)
    print(f"[Models] XGBoost trained in {time.time() - start_time:.4f}s")
    return model

def train_mlp(X_train, y_train, random_state=42):
    print("[Models] Training Multi-Layer Perceptron (MLP)...")
    model = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=random_state)
    start_time = time.time()
    model.fit(X_train, y_train)
    print(f"[Models] MLP trained in {time.time() - start_time:.4f}s")
    return model

def evaluate_model(model, X_test, y_test, model_name="Model"):
    """
    Evaluates the model for detection performance and inference latency.
    """
    start_time = time.time()
    y_pred = model.predict(X_test)
    inference_time = time.time() - start_time
    latency_ms_per_sample = (inference_time / len(X_test)) * 1000
    
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else y_pred
    
    metrics = {
        'model': model_name,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_proba),
        'inference_latency_ms': latency_ms_per_sample
    }
    
    print(f"\n[{model_name} Evaluation]")
    for k, v in metrics.items():
        if k != 'model':
            print(f"  {k}: {v:.4f}")
            
    return metrics
