# Dynamic Longitudinal Health Trajectory & Survival Modeling

A machine learning and survival analysis pipeline for predicting patient mortality trajectories and time-to-event outcomes using longitudinal clinical indicators.

## 📌 Key Findings & Clinical Insights
- **Key Hazard Drivers:** Cox Proportional Hazards modeling identified **Serum Creatinine** ($HR = 1.38, p < 0.005$), **Age** ($HR = 1.05, p < 0.005$), and **High Blood Pressure** ($HR = 1.61, p = 0.03$) as primary predictors of mortality hazard.
- **Protective Factors:** **Ejection Fraction** ($HR = 0.95, p < 0.005$) demonstrated a statistically significant protective effect on patient survival.
- **Model Performance:**
  - **Survival C-Index:** `0.7408`
  - **Machine Learning AUC-ROC:** `0.7689`

## 🛠️ Pipeline Architecture
1. **Exploratory Survival Analysis:** Non-parametric Kaplan-Meier survival curves for dynamic risk estimation over time.
2. **Semi-Parametric Survival Modeling:** Cox Proportional Hazards regression for feature hazard ratios and time-to-event statistical inference.
3. **Patient Risk Stratification:** Gradient Boosting Classifier to predict discrete high-risk patient trajectories.
4. **Individual Trajectory Simulation:** Dynamic survival probability modeling across individual patient follow-up horizons.

## 📊 Visualizations
| Kaplan-Meier & Clinical EDA | Sample Patient Survival Trajectory |
|---|---|
| ![EDA](clinical_survival_eda.png) | ![Trajectory](patient_trajectory_prediction.png) |

## 🚀 Quickstart
```bash
# Clone the repository
git clone https://github.com/alabayusuf010-afk/longitudinal-health-trajectories.git
cd longitudinal-health-trajectories

# Create and activate a virtual environment (optional but recommended)
python -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the pipeline
python longitudinal_health_trajectories.py
```

This project downloads the heart failure clinical dataset from the UCI Machine Learning Repository, fits a Cox proportional hazards model, evaluates a gradient boosting classifier, and saves key plots including the Kaplan-Meier analysis and patient survival trajectory visualizations.