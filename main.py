import numpy as np
import json
import warnings
# Suppress some noisy warnings for cleaner output
warnings.filterwarnings("ignore")

from src.data_loader import load_synthetic_data, preprocess_data
from src.models import train_decision_tree, train_xgboost, train_mlp, evaluate_model
from src.xai_evaluator import XAIEvaluator
from src.realtime_pipeline import RealtimeAlertSystem

def run_benchmark():
    print("==================================================")
    print("  XAI for IoT Intrusion Detection - Benchmarking  ")
    print("==================================================\n")
    
    # 1. Load Data
    print("--- Stage 1: Data Preparation ---")
    # Using 5000 samples for a quick run. In a real experiment, this would load CICIoT2023.
    df = load_synthetic_data(n_samples=5000) 
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    
    # 2. Train Models
    print("\n--- Stage 2: Model Training ---")
    models = {
        "DecisionTree": train_decision_tree(X_train, y_train),
        "XGBoost": train_xgboost(X_train, y_train),
        "MLP": train_mlp(X_train, y_train)
    }
    
    # 3. Evaluate Models (Detector Baseline)
    print("\n--- Stage 3: Detector Baselines ---")
    for name, model in models.items():
        evaluate_model(model, X_test, y_test, model_name=name)
        
    # 4. XAI Evaluation
    print("\n--- Stage 4: XAI Evaluation (Using XGBoost) ---")
    xgb_model = models["XGBoost"]
    
    # We explain a subset of 50 samples to simulate the benchmark without waiting hours
    X_test_sample = X_test.iloc[:50]
    y_test_sample = y_test.iloc[:50]
    
    evaluator = XAIEvaluator(xgb_model, X_train, feature_names=list(X_train.columns))
    
    # SHAP
    print("\n[XAI] Running SHAP...")
    shap_importances, shap_latency = evaluator.explain_shap(X_test_sample)
    print(f"SHAP Average Latency: {shap_latency:.2f} ms/sample")
    
    # LIME
    print("\n[XAI] Running LIME...")
    lime_importances, lime_latency = evaluator.explain_lime(X_test_sample, xgb_model.predict_proba)
    print(f"LIME Average Latency: {lime_latency:.2f} ms/sample")
    
    # Permutation Importance (The "Additional Method")
    print("\n[XAI] Running Permutation Importance (Global baseline)...")
    perm_importances, perm_latency = evaluator.explain_permutation(X_test_sample, y_test_sample)
    print(f"Permutation Avg Latency: {perm_latency:.2f} ms/sample")
    
    # 5. Perturbation Experiment (Stage 10 from the Research Guide)
    print("\n--- Stage 10: Perturbation Experiment (Fidelity) ---")
    print("Testing if removing the top 3 explained features drops accuracy more than random features...")
    
    shap_acc_drop, shap_rand_drop = evaluator.perturbation_experiment(X_test_sample, y_test_sample, shap_importances, top_k=3)
    print(f"SHAP   - Top-3 Drop: {shap_acc_drop*100:.2f}% | Random-3 Drop: {shap_rand_drop*100:.2f}%")
    
    lime_acc_drop, lime_rand_drop = evaluator.perturbation_experiment(X_test_sample, y_test_sample, lime_importances, top_k=3)
    print(f"LIME   - Top-3 Drop: {lime_acc_drop*100:.2f}% | Random-3 Drop: {lime_rand_drop*100:.2f}%")
    
    # 6. Realtime Pipeline (Stage 12)
    print("\n--- Stage 12: Realtime Alert Architecture ---")
    rt_system = RealtimeAlertSystem(xgb_model, evaluator.explain_shap, list(X_train.columns))
    
    # Stream 10 samples
    stream_data = X_test.iloc[:10]
    alerts = rt_system.process_stream(stream_data)
    
    if alerts:
        print("\nSample Realtime Alert JSON:")
        print(json.dumps(alerts[0], indent=2))
        
    print("\n==================================================")
    print("Benchmark complete. The pipeline structure is ready.")
    print("==================================================")

if __name__ == "__main__":
    run_benchmark()
