import time
import json
from datetime import datetime

class RealtimeAlertSystem:
    def __init__(self, model, explainer_func, feature_names):
        self.model = model
        self.explainer_func = explainer_func
        self.feature_names = feature_names

    def process_stream(self, traffic_stream_df):
        """
        Simulates ingesting a traffic stream, predicting, explaining, and alerting.
        (Stage 12 of the research guide)
        """
        print("\n[Realtime Pipeline] Starting stream processing...")
        alerts = []
        
        for idx, row in traffic_stream_df.iterrows():
            flow_start = time.time()
            
            # 1. Prediction
            X_single = row.to_frame().T
            pred_class = self.model.predict(X_single)[0]
            
            # Only alert on malicious traffic (class 1)
            if pred_class == 1:
                prob = self.model.predict_proba(X_single)[0][1] if hasattr(self.model, 'predict_proba') else 1.0
                pred_latency = (time.time() - flow_start) * 1000
                
                # 2. XAI Layer (Using the provided explainer function)
                exp_start = time.time()
                importances, _ = self.explainer_func(X_single)
                exp_latency = (time.time() - exp_start) * 1000
                
                # Get top 3 contributing features
                top_3_idx = importances.argsort()[-3:][::-1]
                top_3_features = [self.feature_names[i] for i in top_3_idx]
                
                # 3. Alert Formatting
                alert = {
                    "timestamp": datetime.now().isoformat(),
                    "flow_id": idx,
                    "prediction": "Malicious",
                    "confidence": f"{prob:.2f}",
                    "top_contributors": top_3_features,
                    "latencies_ms": {
                        "detection": f"{pred_latency:.2f}",
                        "explanation": f"{exp_latency:.2f}"
                    }
                }
                alerts.append(alert)
                
        print(f"[Realtime Pipeline] Processed {len(traffic_stream_df)} flows. Generated {len(alerts)} alerts.")
        return alerts
