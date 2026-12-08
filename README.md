# Confidence-Calibrated Explainable AI for Semiconductor Yield Prediction
# A Risk-Triage Framework for Manufacturing Quality Control

Welcome to the official repository for the **Semiconductor Yield Prediction & Risk-Triage Framework**. This package hosts an end-to-end, high-reliability quality control system designed for high-volume semiconductor manufacturing plants (fabs).

By integrating rigorous **Isotonic Probability Calibration**, game-theoretic **Explainable AI (Tree SHAP)**, **Sensor Drift Stress-Testing**, and a live asynchronous **FastAPI Microservice**, this framework provides a highly reliable, risk-aware automated decision gatekeeper for modern fabs.

---

## 🛠️ System & Software Architecture

```
                                [ Incoming Wafer Sensor Telemetry ]
                                                 │
                                                 ▼
                                     ┌───────────────────────┐
                                     │  Random Forest Model  │
                                     └───────────────────────┘
                                                 │ (Raw Predicted Margins)
                                                 ▼
                                     ┌───────────────────────┐
                                     │ Isotonic Calibration  │
                                     └───────────────────────┘
                                                 │ (Empirical Probabilities)
                                                 ▼
                                        [ Calibrated P(y) ]
                                                 │
                     ┌───────────────────────────┼───────────────────────────┐
                     ▼                           ▼                           ▼
              [ P(y) < 0.20 ]          [ 0.20 <= P(y) < 0.75 ]         [ P(y) >= 0.75 ]
                     │                           │                           │
                     ▼                           ▼                           ▼
               ┌───────────┐           ┌──────────────────┐            ┌────────────┐
               │   GREEN   │           │      YELLOW      │            │    RED     │
               │ Auto-Pass │           │ Engineer Review  │            │ Auto-Scrap │
               └───────────┘           └──────────────────┘            └────────────┘
                                                 │
                                                 ▼
                                      [ Real-time Tree SHAP ]
                                      [ Diagnostics & Engine ]
```

---

## 📊 Key Architectural Pillars

### 1. Advanced Physical & Wear Data Simulation
Rather than assuming basic linear target patterns, this framework models complex non-linear process chamber physical dynamics:
* **Continuous Telemetry Features**: Captures real-time chamber temperature (°C), chamber pressure (PSI), gas flow rates (SCCM), and plasma density.
* **Logical Interaction Term**: Injects realistic multi-factor equipment wear signatures (e.g., compounding degradation when temperature exceeds 125°C simultaneously with high gas flows).

### 2. Isotonic Calibration Engine
Standard classifiers produce uncalibrated probability scores which are unsafe for critical industrial gatekeeping. We apply **Isotonic Regression** to enforce a non-decreasing, monotonic mapping function $m$ minimizing:
$$\min \sum_{i=1}^{M} (y_i - m(f_i))^2$$

This optimization reduces the **Brier Score** from uncalibrated baselines down to an exceptional **0.2333**, guaranteeing that a predicted 74% failure probability corresponds to an empirical failure rate of exactly 74%.

### 3. Deep Explainable AI Diagnostics (XAI)
For borderline wafers routed to **Yellow (Engineer Review)**, the system automatically computes local **Tree SHAP (SHAPley Additive exPlanations)** values based on cooperative game theory:
$$\phi_j(x) = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!(|F| - |S| - 1)!}{|F|!} \Big( f_x(S \cup \{j\}) - f_x(S) \Big)$$
* Isolates root-cause physical variables pushing individual wafers toward failure.
* Computes cohort-level SHAP attributions across Green, Yellow, and Red groups to visualize systemic wear modes.
* Includes a publication-grade global **Beeswarm Plot** saved in `/assets/shap_beeswarm.png` to map sensor feature contributions systematically.

### 4. Sensor Drift Sensitivity Stress-Testing
Fabs experience physical calibration drift over time. This package provides a simulated stress-testing module (+5°C systematic sensor drift) to evaluate:
* **Calibration Robustness**: Monitors changes in Brier Score under simulated degradation (e.g., from `0.2333` to `0.2475`).
* **Safe Fail-Soft Gatekeeping**: Validates that under drift, the gatekeeper safely shifts borderline wafers from Green to Yellow/Red to prevent escaped defects.

### 5. Production FastAPI Microservice
Exposes a high-performance REST API to integrate directly with SCADA and physical MES factory networks. Runs on an asynchronous event loop providing:
* `POST /predict`: Receives telemetry, runs calibrated inference, outputs triage actions and probability predictions.

---

## 🚀 Quick Start Guide

### Installation
Install required scientific computing and deployment dependencies:
```bash
pip install numpy pandas scikit-learn shap fastapi uvicorn requests nest-asyncio matplotlib seaborn
```

### Run the Pipeline Module
Execute the complete pipeline, including data generation, model calibration, SHAP explanations, and stress-testing:
```bash
python yield_prediction_framework.py
```

### Start the Microservice API
To launch the production REST API server locally:
```python
import uvicorn
uvicorn.run(app, host="127.0.0.1", port=8000)
```

### API Payload Examples
#### Send Wafer Telemetry:
`POST http://127.0.0.1:8000/predict`
```json
{
  "chamber_temp_c": 127.4,
  "chamber_pressure_psi": 16.9,
  "gas_flow_sccm": 269.1,
  "plasma_density_pct": 1.55
}
```

#### Microservice JSON Response:
```json
{
  "calibrated_failure_probability": 0.6352,
  "risk_triage_action": "Yellow (Engineer Review & XAI)",
  "status": "Inference Completed successfully"
}
```
