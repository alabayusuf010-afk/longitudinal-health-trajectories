import matplotlib
matplotlib.use('Agg')  # Headless backend (prevents plot rendering freezes)

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomTreesEmbedding
from sklearn.metrics import roc_auc_score, classification_report

from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.utils import concordance_index

# ---------------------------------------------------------
# 1. LOAD LIGHTWEIGHT CLINICAL DATASET DIRECTLY FROM URL
# ---------------------------------------------------------
print("--> Downloading dataset...")
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00519/heart_failure_clinical_records_dataset.csv"
df = pd.read_csv(url)

print(f"Dataset Loaded Successfully! Shape: {df.shape}")
print(df.head())

# Features: age, anaemia, creatinine_phosphokinase, diabetes, ejection_fraction,
# high_blood_pressure, platelets, serum_creatinine, serum_sodium, sex, smoking
# Targets: time (follow-up duration in days), DEATH_EVENT (0=survived, 1=deceased)

# ---------------------------------------------------------
# 2. EXPLORATORY DATA ANALYSIS & VISUALIZATION
# ---------------------------------------------------------
plt.figure(figsize=(10, 4))

# Plot Kaplan-Meier Survival Curve
kmf = KaplanMeierFitter()
kmf.fit(durations=df['time'], event_observed=df['DEATH_EVENT'], label='Patient Survival Trajectory')

ax = plt.subplot(1, 2, 1)
kmf.plot_survival_function(ax=ax)
plt.title("Kaplan-Meier Patient Survival Curve")
plt.xlabel("Follow-up Time (Days)")
plt.ylabel("Survival Probability")

# Plot Serum Creatinine Distribution by Outcome
plt.subplot(1, 2, 2)
sns.boxplot(data=df, x='DEATH_EVENT', y='serum_creatinine')
plt.title("Serum Creatinine vs Event Outcome")
plt.xticks([0, 1], ['Survived', 'Deceased'])

plt.tight_layout()
plt.savefig('clinical_survival_eda.png')
print("--> EDA plot saved as 'clinical_survival_eda.png'")

# ---------------------------------------------------------
# 3. STATISTICAL SURVIVAL MODELING (Cox Proportional Hazards)
# ---------------------------------------------------------
print("\n--> Training Cox Proportional Hazards Model for Trajectory Risk...")
cph = CoxPHFitter()
cph.fit(df, duration_col='time', event_col='DEATH_EVENT')

cph.print_summary()

# Save Cox Summary table as an image file
summary_df = cph.summary[['coef', 'exp(coef)', 'p', 'z']]
fig, ax = plt.subplots(figsize=(8, 4))
ax.axis('off')
table = ax.table(cellText=summary_df.round(3).values, 
                 colLabels=summary_df.columns, 
                 rowLabels=summary_df.index, 
                 loc='center')
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.2)
plt.tight_layout()
plt.savefig('cox_summary_table.png', bbox_inches='tight', dpi=300)
print("--> Cox Summary table image saved as 'cox_summary_table.png'")

# Calculate Concordance Index (C-Index)
c_index = cph.concordance_index_
print(f"\n[SURVIVAL MODEL METRIC] Cox Model C-Index: {c_index:.4f}")

# ---------------------------------------------------------
# 4. TIME-TO-EVENT RISK CLASSIFICATION (Predictive ML Pipeline)
# ---------------------------------------------------------
X = df.drop(columns=['time', 'DEATH_EVENT'])
y = df['DEATH_EVENT']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train Gradient Boosting Classifier for patient stratification
from sklearn.ensemble import GradientBoostingClassifier

print("\n--> Training Gradient Boosting Patient Stratification Model...")
gb_model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=42)
gb_model.fit(X_train_scaled, y_train)

# Evaluate predictions
y_pred_proba = gb_model.predict_proba(X_test_scaled)[:, 1]
auc_score = roc_auc_score(y_test, y_pred_proba)

print(f"[MACHINE LEARNING METRIC] Patient Outcome AUC-ROC Score: {auc_score:.4f}\n")
print("Classification Report:")
print(classification_report(y_test, gb_model.predict(X_test_scaled)))

# ---------------------------------------------------------
# 5. INDIVIDUAL PATIENT TRAJECTORY PREDICTION (PROTOTYPE DEMO)
# ---------------------------------------------------------
# Select sample test patient to predict dynamic survival probabilities over time
sample_patient = df.iloc[[0]]
survival_trajectory = cph.predict_survival_function(sample_patient)

plt.figure(figsize=(6, 4))
plt.plot(survival_trajectory.index, survival_trajectory.values, label="Patient #1 Predicted Trajectory", color='red')
plt.title("Sample Patient Longitudinal Survival Trajectory")
plt.xlabel("Days")
plt.ylabel("Estimated Survival Probability")
plt.grid(True)
plt.savefig('patient_trajectory_prediction.png')
print("--> Trajectory prediction plot saved as 'patient_trajectory_prediction.png'")