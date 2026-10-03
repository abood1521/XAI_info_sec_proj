import time
import numpy as np
import pandas as pd
import shap
import lime
import lime.lime_tabular
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score

class XAIEvaluator:
    def __init__(self, model, X_train, feature_names):
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        
        # Initialize SHAP Explainer
        # TreeExplainer is faster for tree-based models
        if hasattr(model, 'tree_') or type(model).__name__ == 'XGBClassifier':
            self.explainer_shap = shap.TreeExplainer(model)
            self.shap_type = 'tree'
        else:
            # Note: For MLP, we use KernelExplainer. Since KernelExplainer is slow, 
            # we summarize the background dataset to 50 samples (K-means).
            background = shap.kmeans(X_train, 50)
            self.explainer_shap = shap.KernelExplainer(model.predict_proba, background)
            self.shap_type = 'kernel'
            
        # Initialize LIME Explainer
        self.explainer_lime = lime.lime_tabular.LimeTabularExplainer(
            training_data=np.array(X_train),
            feature_names=feature_names,
            class_names=['Benign', 'Malicious'],
            mode='classification'
        )

    def explain_shap(self, X_sample):
        """Returns global feature importances for a sample and average explanation latency."""
        start = time.time()
        
        if self.shap_type == 'tree':
            shap_values = self.explainer_shap.shap_values(X_sample)
            # Depending on xgboost version/task, shap_values might be 3D
            if isinstance(shap_values, list): # For multi-class or some setups
                importances = np.abs(shap_values[1]).mean(axis=0)
            else:
                importances = np.abs(shap_values).mean(axis=0)
        else:
            shap_values = self.explainer_shap.shap_values(X_sample, l1_reg="num_features(10)")
            importances = np.abs(shap_values[1]).mean(axis=0) if isinstance(shap_values, list) else np.abs(shap_values).mean(axis=0)

        latency = (time.time() - start) / len(X_sample) * 1000
        return importances, latency

    def explain_lime(self, X_sample, predict_fn):
        """Returns global aggregated feature importances from local LIME explanations and average latency."""
        start = time.time()
        importances = np.zeros(len(self.feature_names))
        
        for i in range(len(X_sample)):
            exp = self.explainer_lime.explain_instance(
                data_row=X_sample.iloc[i].values, 
                predict_fn=predict_fn, 
                num_features=len(self.feature_names)
            )
            for feature_idx, weight in exp.local_exp[1]:
                importances[feature_idx] += np.abs(weight)
                
        importances /= len(X_sample)
        latency = (time.time() - start) / len(X_sample) * 1000
        return importances, latency

    def explain_permutation(self, X_sample, y_sample):
        """Returns feature importances using Permutation Importance (model agnostic)."""
        start = time.time()
        result = permutation_importance(self.model, X_sample, y_sample, n_repeats=5, random_state=42, n_jobs=-1)
        latency = (time.time() - start) / len(X_sample) * 1000
        return result.importances_mean, latency

    def perturbation_experiment(self, X_sample, y_sample, importances, top_k=3):
        """
        Stage 10: The Perturbation Experiment
        Removes the top_k features (sets them to train mean) and measures the drop in accuracy.
        A faithful explanation should cause a larger drop when its top features are perturbed 
        than when random features are perturbed.
        """
        top_k_indices = np.argsort(importances)[-top_k:]
        
        X_perturbed = X_sample.copy()
        for idx in top_k_indices:
            col_name = self.feature_names[idx]
            X_perturbed[col_name] = self.X_train[col_name].mean()
            
        y_pred = self.model.predict(X_perturbed)
        acc_drop = accuracy_score(y_sample, self.model.predict(X_sample)) - accuracy_score(y_sample, y_pred)
        
        # Random perturbation for control
        random_indices = np.random.choice(len(self.feature_names), top_k, replace=False)
        X_rand_perturbed = X_sample.copy()
        for idx in random_indices:
            col_name = self.feature_names[idx]
            X_rand_perturbed[col_name] = self.X_train[col_name].mean()
            
        y_pred_rand = self.model.predict(X_rand_perturbed)
        acc_drop_rand = accuracy_score(y_sample, self.model.predict(X_sample)) - accuracy_score(y_sample, y_pred_rand)
        
        return acc_drop, acc_drop_rand
