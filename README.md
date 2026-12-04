# Semiconductor Yield Prediction & Risk-Triage Framework

This repository hosts a production-ready **Confidence-Calibrated Explainable AI (XAI) Risk-Triage Framework** designed for high-precision semiconductor manufacturing quality control.

## 🛠️ System Architecture

```
   [ Raw Sensor Telemetry ]
              │
              ▼
  ┌───────────────────────┐
  │  Random Forest Model  │ ──(Raw Discriminative Predictions)
  └───────────────────────┘
              │
              ▼
  ┌───────────────────────┐
  │ Isotonic Calibration  │ ──(Brier Score Optimization: BS = 0.2333)
  └───────────────────────┘
              │
              ▼
      [ Calibrated P(y) ]
              │
      ┌───────┴────────────────────────┐
      ▼                                ▼
  [ P(y) < 0.20 ]              [ 0.20 <= P(y) < 0.75 ]
      │                                │
      ▼                                ▼
┌───────────┐                ┌──────────────────┐
│ GREEN     │                │ YELLOW           │ ──► [ Local SHAP Explanation ]
│ Auto-Pass │                │ Engineer Review  │
└───────────┘                └──────────────────┘
```

## 📊 Key Features

1. **Data Simulation**: Simulates realistic multi-sensor manufacturing chamber metrics (temperature, pressure, and gas flow rates) along with non-linear device wear patterns.
2. **Isotonic Calibration**: Resolves the uncalibrated probability issues of standard machine learning models. Converts raw classification margins to mathematically consistent empirical probabilities.
3. **Brier Score Validation**: Achieves an empirical Brier Score of **0.2333** on test sets.
4. **Risk-Triage Decision Gateway**:
   - **Green (Auto-Pass)**: P(Failure) < 0.20. Low risk, automatic routing.
   - **Yellow (Review)**: 0.20 <= P(Failure) < 0.75. Medium risk; triggers automated Tree SHAP diagnostic reports.
   - **Red (Auto-Scrap)**: P(Failure) >= 0.75. High risk; emergency equipment stop and immediate scrap.
5. **Cooperative Game Theory XAI**: Employs Tree SHAP (SHAPley Additive exPlanations) to provide local and cohort-level root-cause explainability.
