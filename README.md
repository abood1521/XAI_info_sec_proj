# XAI for IoT Intrusion Detection 🔍🛡️

An empirical evaluation framework for testing the effectiveness, fidelity, and performance of Explainable AI (XAI) methods when applied to IoT Intrusion Detection Systems (IDS).

## Overview
This project benchmarks various machine learning and deep learning models against modern explainability techniques to determine not just **if** we can detect network intrusions, but **why** a model made a specific detection, and whether that explanation is trustworthy and fast enough for edge deployment.

### Key Objectives:
- **Detector Baseline:** Train Decision Tree, XGBoost, and Multi-Layer Perceptron (MLP) on IoT network traffic.
- **XAI Evaluation:** Compare SHAP (TreeSHAP/KernelSHAP), LIME, and Permutation Importance.
- **Perturbation Fidelity:** Test whether the features flagged by XAI actually influence the model by dynamically perturbing them and measuring accuracy drop.
- **Real-Time Simulation:** Measure the latency overhead of adding XAI to a real-time alerting pipeline.

## Project Structure
```text
.
├── src/
│   ├── data_loader.py       # Handles data ingestion, splitting, and safe scaling (no data leakage)
│   ├── models.py            # Model training and baseline evaluation logic
│   ├── xai_evaluator.py     # LIME, SHAP, Permutation, and the Perturbation Experiment
│   └── realtime_pipeline.py # Simulates streaming traffic, latency tracking, and JSON alert generation
├── main.py                  # Main orchestrator to run the complete benchmark
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

## Setup & Installation
1. **Clone the repository and navigate to the root directory.**
2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate   # On Windows
   # source .venv/bin/activate # On Linux/Mac
   ```
3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Usage
To execute the full benchmarking pipeline using the synthetic proxy data:
```bash
python main.py
```

### Next Steps / Data Integration
To run this on a real dataset like **CICIoT2023**:
1. Download the dataset and place the CSV in a `data/` folder.
2. Open `main.py` and modify the `load_synthetic_data()` call to use pandas `pd.read_csv()` pointing to your real data. Ensure `preprocess_data()` handles the correct target column name.

## Research Context
This codebase corresponds to a structured empirical research study. The evaluation focuses heavily on quantifiable XAI metrics (fidelity, stability, sparsity, latency) rather than qualitative visual plots alone.
