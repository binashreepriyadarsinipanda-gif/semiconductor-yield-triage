# Confidence-Calibrated Explainable AI for Semiconductor Yield Prediction
# Production-Ready Yield Triage & Diagnostic Framework

import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, brier_score_loss

# 1. Simulate Semiconductor Manufacturing Data
def generate_semiconductor_data(n_samples=1500):
    np.random.seed(42)
    chamber_temp = np.random.normal(loc=120.0, scale=3.5, size=n_samples)
    chamber_pressure = np.random.normal(loc=15.0, scale=0.8, size=n_samples)
    gas_flow_rate = np.random.normal(loc=250.0, scale=12.0, size=n_samples)
    plasma_density = np.random.normal(loc=1.8, scale=0.15, size=n_samples)

    latent_fail_score = (0.3 * (chamber_temp - 120.0)/3.5 +
                         0.4 * (chamber_pressure - 15.0)/0.8 +
                         0.5 * ((chamber_temp > 125) & (gas_flow_rate > 265)).astype(int) -
                         0.2 * (plasma_density - 1.8)/0.15)

    prob_fail = 1 / (1 + np.exp(-latent_fail_score))
    yield_failure = np.random.binomial(n=1, p=prob_fail)

    return pd.DataFrame({
        'chamber_temp_c': chamber_temp,
        'chamber_pressure_psi': chamber_pressure,
        'gas_flow_sccm': gas_flow_rate,
        'plasma_density_pct': plasma_density,
        'yield_failure': yield_failure
    })

def assign_triage_risk(prob):
    if prob < 0.20:
        return 'Green (Auto-Pass)'
    elif prob < 0.75:
        return 'Yellow (Engineer Review & XAI)'
    else:
        return 'Red (Immediate Stop/Scrap)'

if __name__ == "__main__":
    print("--- Step 1: Generating Semiconductor Manufacturing Dataset ---")
    df = generate_semiconductor_data()
    
    X = df.drop(columns=['yield_failure'])
    y = df['yield_failure']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    
    print("--- Step 2: Training and Calibrating Random Forest Pipeline ---")
    base_rf = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=6)
    calibrated_model = CalibratedClassifierCV(estimator=base_rf, method='isotonic', cv=3)
    calibrated_model.fit(X_train, y_train)
    
    y_prob = calibrated_model.predict_proba(X_test)[:, 1]
    brier = brier_score_loss(y_test, y_prob)
    print(f"Calibrated Model Brier Score: {brier:.4f}")
    
    # Initialize SHAP TreeExplainer
    underlying_forest = calibrated_model.calibrated_classifiers_[0].estimator
    explainer = shap.TreeExplainer(underlying_forest)
    
    print("
--- Step 3: Simulating Real-time Inference on Unseen Telemetry ---")
    new_wafer_data = pd.DataFrame({
        'chamber_temp_c': [126.2, 118.5],
        'chamber_pressure_psi': [16.8, 14.2],
        'gas_flow_sccm': [268.0, 248.0],
        'plasma_density_pct': [1.62, 1.95]
    })
    
    new_probabilities = calibrated_model.predict_proba(new_wafer_data)[:, 1]
    new_shap_values = explainer.shap_values(new_wafer_data)
    
    for i in range(len(new_wafer_data)):
        print(f"
=== Wafer Index {i} Triage Summary ===")
        print(f"Calibrated Risk: {new_probabilities[i]:.2%}")
        print(f"Triage Category: {assign_triage_risk(new_probabilities[i])}")
        
        local_contributions = pd.DataFrame({
            'Feature': X.columns,
            'Sensor Value': new_wafer_data.iloc[i].values,
            'SHAP Attribution (Impact)': new_shap_values[i, :, 1]
        }).sort_values(by='SHAP Attribution (Impact)', key=abs, ascending=False)
        
        print(local_contributions.to_string(index=False))
