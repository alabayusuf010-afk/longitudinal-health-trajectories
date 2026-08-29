# Longitudinal Patient Trajectory & Survival Modeling

A dynamic survival analysis and machine learning pipeline for predicting patient mortality trajectories and time-to-event outcomes using longitudinal clinical indicators.

## Key Findings & Clinical Insights
- Key Hazard Drivers: Cox Proportional Hazards modeling identified Serum Creatinine (HR = 1.38, p < 0.005), Age (HR = 1.05, p < 0.005), and High Blood Pressure (HR = 1.61, p = 0.03) as primary predictors of mortality hazard.
- Protective Factors: Ejection Fraction (HR = 0.95, p < 0.005) demonstrated a statistically significant protective effect on patient survival.
- Model Performance:
  - Survival C-Index: 0.7408
  - Machine Learning AUC-ROC: 0.7689

## Visualizations
- Kaplan-Meier & Clinical EDA: clinical_survival_eda.png
- Sample Patient Survival Trajectory: patient_trajectory_prediction.png
# longitudinal-health-trajectories
