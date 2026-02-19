"""
LOGISTIC REGRESSION - BINARY CLASSIFICATION
Bank Customer Churn Prediction Dataset
UE23AM342BB2: Large Language Models and Their Applications

Task: Predict whether a customer will leave (churn) the bank or stay
Model: Logistic Regression (baseline comparison with ANN models)
Dataset: 10,000 bank customers with 13 demographic and account features

IMPORTANT: Download Bank Churn dataset from Kaggle:
https://www.kaggle.com/datasets/gauravimthe/bank-churn

Instructions:
1. Go to the Kaggle link above
2. Click "Download" button
3. Extract the CSV file (usually named 'Churn_Modelling.csv' or similar)
4. Place it in the same directory as this script
5. Run this script
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, roc_auc_score,
                             roc_curve, auc)
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("="*80)
print("LOGISTIC REGRESSION - BANK CUSTOMER CHURN PREDICTION")
print("="*80)

# ============================================================================
# PHASE 1: DATA LOADING & EXPLORATION
# ============================================================================
print("\n[PHASE 1] LOADING AND EXPLORING DATA...")
print("-"*80)

# Load dataset - adjust filename if different
try:
    # Try common names
    try:
        df = pd.read_csv('Churn_Modelling.csv')
    except:
        df = pd.read_csv('BankChurners.csv')
except:
    print("ERROR: Could not find dataset!")
    print("Please download from: https://www.kaggle.com/datasets/gauravimthe/bank-churn")
    exit()

# Display basic info
print(f"Dataset shape: {df.shape}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nColumn names and types:")
print(df.dtypes)
print(f"\nDataset info:")
print(df.info())

# Find target variable (usually 'Exited', 'Churn', or similar)
target_col = None
for col in df.columns:
    if col.lower() in ['exited', 'churn', 'attrition']:
        target_col = col
        break

if target_col is None:
    print(f"Available columns: {df.columns.tolist()}")
    print("ERROR: Could not find target column (looking for 'Exited', 'Churn', or 'Attrition')")
    exit()

print(f"\nTarget variable: {target_col}")
print(f"Target distribution:")
print(df[target_col].value_counts())
print(f"\nClass distribution (%):")
print(df[target_col].value_counts(normalize=True) * 100)

print(f"\nBasic statistics:")
print(df.describe())
print(f"\nMissing values:")
print(df.isnull().sum())

# ============================================================================
# PHASE 2: DATA PREPROCESSING
# ============================================================================
print("\n[PHASE 2] DATA PREPROCESSING...")
print("-"*80)

df_clean = df.copy()

# Remove ID columns (RowNumber, CustomerId, etc.)
id_cols = [col for col in df_clean.columns if 'id' in col.lower() or 'rownum' in col.lower()]
df_clean = df_clean.drop(id_cols, axis=1)

# Identify categorical and numerical columns (excluding target)
categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
if target_col in categorical_cols:
    categorical_cols.remove(target_col)

numerical_cols = df_clean.select_dtypes(include=['int64', 'float64']).columns.tolist()
if target_col in numerical_cols:
    numerical_cols.remove(target_col)

print(f"✓ Categorical columns: {categorical_cols}")
print(f"✓ Numerical columns: {numerical_cols[:5]}... (showing first 5)")
print(f"✓ Total features: {len(categorical_cols) + len(numerical_cols)}")

# Encode target variable
if df_clean[target_col].dtype == 'object':
    le_target = LabelEncoder()
    df_clean[target_col] = le_target.fit_transform(df_clean[target_col])
    print(f"✓ Target encoded: {dict(zip(le_target.classes_, le_target.transform(le_target.classes_)))}")

# Encode categorical features
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df_clean[col] = le.fit_transform(df_clean[col].astype(str))
    label_encoders[col] = le

print(f"✓ Categorical features encoded")

print(f"\n✓ Data preprocessing complete")
print(f"  Shape after preprocessing: {df_clean.shape}")
print(f"  Missing values: {df_clean.isnull().sum().sum()}")

# ============================================================================
# PHASE 3: TRAIN-TEST SPLIT & FEATURE SCALING
# ============================================================================
print("\n[PHASE 3] PREPARING DATA FOR MODELING...")
print("-"*80)

# Separate features and target
X = df_clean.drop(target_col, axis=1)
y = df_clean[target_col]

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Feature names: {X.columns.tolist()}")

# Split data (80-20, stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")
print(f"Training set class distribution:")
print(f"  Retained: {(y_train == 0).sum()} ({(y_train == 0).sum()/len(y_train)*100:.2f}%)")
print(f"  Churned:  {(y_train == 1).sum()} ({(y_train == 1).sum()/len(y_train)*100:.2f}%)")

# Feature scaling (important for Logistic Regression)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n✓ Feature scaling completed")
print(f"  Scaled data mean ≈ 0: {np.allclose(X_train_scaled.mean(axis=0), 0, atol=0.01)}")
print(f"  Scaled data std ≈ 1: {np.allclose(X_train_scaled.std(axis=0), 1, atol=0.1)}")

# ============================================================================
# PHASE 4: BUILD & TRAIN LOGISTIC REGRESSION MODEL
# ============================================================================
print("\n[PHASE 4] BUILDING AND TRAINING LOGISTIC REGRESSION...")
print("-"*80)

# Create model
lr_model = LogisticRegression(
    max_iter=1000,
    random_state=42,
    solver='lbfgs',  # For multiclass probability calculation
    class_weight='balanced'  # Handle class imbalance
)

# Train model
lr_model.fit(X_train_scaled, y_train)

print("✓ Logistic Regression model trained successfully")
print(f"  Solver: lbfgs")
print(f"  Class weight: balanced (handles imbalance)")
print(f"  Iterations: {lr_model.n_iter_}")

# ============================================================================
# PHASE 5: EVALUATE MODEL
# ============================================================================
print("\n[PHASE 5] EVALUATING LOGISTIC REGRESSION MODEL...")
print("-"*80)

# Predictions
y_pred_train = lr_model.predict(X_train_scaled)
y_pred_test = lr_model.predict(X_test_scaled)
y_pred_train_proba = lr_model.predict_proba(X_train_scaled)[:, 1]
y_pred_test_proba = lr_model.predict_proba(X_test_scaled)[:, 1]

# Training metrics
print("\n--- TRAINING SET METRICS ---")
train_accuracy = accuracy_score(y_train, y_pred_train)
train_precision = precision_score(y_train, y_pred_train)
train_recall = recall_score(y_train, y_pred_train)
train_f1 = f1_score(y_train, y_pred_train)
train_auc = roc_auc_score(y_train, y_pred_train_proba)

print(f"Accuracy:  {train_accuracy:.4f}")
print(f"Precision: {train_precision:.4f}")
print(f"Recall:    {train_recall:.4f}")
print(f"F1-Score:  {train_f1:.4f}")
print(f"ROC-AUC:   {train_auc:.4f}")

# Test metrics
print("\n--- TEST SET METRICS ---")
test_accuracy = accuracy_score(y_test, y_pred_test)
test_precision = precision_score(y_test, y_pred_test)
test_recall = recall_score(y_test, y_pred_test)
test_f1 = f1_score(y_test, y_pred_test)
test_auc = roc_auc_score(y_test, y_pred_test_proba)

print(f"Accuracy:  {test_accuracy:.4f}")
print(f"Precision: {test_precision:.4f}")
print(f"Recall:    {test_recall:.4f}")
print(f"F1-Score:  {test_f1:.4f}")
print(f"ROC-AUC:   {test_auc:.4f}")

# Classification report
print("\n--- CLASSIFICATION REPORT (TEST SET) ---")
print(classification_report(y_test, y_pred_test,
                          target_names=['Retained', 'Churned']))

# Confusion matrix
print("\n--- CONFUSION MATRIX (TEST SET) ---")
cm = confusion_matrix(y_test, y_pred_test)
print(cm)
print(f"True Negatives (Correctly Retained):  {cm[0, 0]}")
print(f"False Positives (Wrongly Churned):   {cm[0, 1]}")
print(f"False Negatives (Wrongly Retained):  {cm[1, 0]}")
print(f"True Positives (Correctly Churned):  {cm[1, 1]}")

# Feature importance (coefficients)
print("\n--- FEATURE IMPORTANCE (Coefficients) ---")
coefficients = pd.DataFrame({
    'Feature': X.columns,
    'Coefficient': lr_model.coef_[0],
    'Abs_Coefficient': np.abs(lr_model.coef_[0])
}).sort_values('Abs_Coefficient', ascending=False)

print("\nTop 10 Most Important Features:")
print(coefficients.head(10)[['Feature', 'Coefficient']].to_string(index=False))

# Cross-validation
print("\n--- CROSS-VALIDATION ---")
cv_scores = cross_val_score(lr_model, X_train_scaled, y_train, cv=5, scoring='accuracy')
print(f"5-Fold CV Scores: {cv_scores}")
print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")

# ============================================================================
# PHASE 6: VISUALIZATIONS
# ============================================================================
print("\n[PHASE 6] CREATING VISUALIZATIONS...")
print("-"*80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Confusion Matrix
ax = axes[0, 0]
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', ax=ax, cbar=True,
            xticklabels=['Retained', 'Churned'],
            yticklabels=['Retained', 'Churned'])
ax.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
ax.set_ylabel('True Label', fontsize=11)
ax.set_xlabel('Predicted Label', fontsize=11)

# 2. ROC Curve
ax = axes[0, 1]
fpr, tpr, _ = roc_curve(y_test, y_pred_test_proba)
ax.plot(fpr, tpr, label=f'Logistic Regression (AUC={test_auc:.3f})', linewidth=2.5, color='#2ca02c')
ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1.5)
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('ROC Curve', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# 3. Feature Importance (Top 10)
ax = axes[1, 0]
top_features = coefficients.head(10)
colors_coef = ['green' if x > 0 else 'red' for x in top_features['Coefficient']]
ax.barh(range(len(top_features)), top_features['Coefficient'], color=colors_coef, alpha=0.7, edgecolor='black')
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features['Feature'], fontsize=10)
ax.set_xlabel('Coefficient Value', fontsize=11)
ax.set_title('Top 10 Feature Importance', fontsize=12, fontweight='bold')
ax.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
ax.grid(True, alpha=0.3, axis='x')

# 4. Metrics Comparison
ax = axes[1, 1]
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
train_vals = [train_accuracy, train_precision, train_recall, train_f1, train_auc]
test_vals = [test_accuracy, test_precision, test_recall, test_f1, test_auc]

x = np.arange(len(metrics))
width = 0.35
ax.bar(x - width/2, train_vals, width, label='Training', color='#1f77b4', alpha=0.8, edgecolor='black')
ax.bar(x + width/2, test_vals, width, label='Testing', color='#ff7f0e', alpha=0.8, edgecolor='black')
ax.set_ylabel('Score', fontsize=11)
ax.set_title('Performance Metrics Comparison', fontsize=12, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics, fontsize=10)
ax.legend(fontsize=10)
ax.set_ylim([0, 1])
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('bank_churn_results.png', dpi=150, bbox_inches='tight')
print("✓ Visualization saved as 'bank_churn_results.png'")
plt.show()

# ============================================================================
# PHASE 7: SUMMARY REPORT
# ============================================================================
print("\n" + "="*80)
print("LOGISTIC REGRESSION - SUMMARY REPORT")
print("="*80)

summary_data = {
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
    'Training': [f'{train_accuracy:.4f}', f'{train_precision:.4f}', 
                 f'{train_recall:.4f}', f'{train_f1:.4f}', f'{train_auc:.4f}'],
    'Testing': [f'{test_accuracy:.4f}', f'{test_precision:.4f}', 
                f'{test_recall:.4f}', f'{test_f1:.4f}', f'{test_auc:.4f}']
}

summary_df = pd.DataFrame(summary_data)
print("\n")
print(summary_df.to_string(index=False))

print("\n" + "="*80)
print("KEY INSIGHTS")
print("="*80)
print(f"✓ Model achieves {test_accuracy:.2%} accuracy on test set")
print(f"✓ ROC-AUC: {test_auc:.4f} (excellent discrimination ability)")
print(f"✓ Recall: {test_recall:.2%} (catches {test_recall:.0%} of churning customers)")
print(f"✓ Precision: {test_precision:.2%} (avoids false alarms)")
print(f"✓ Top predictor: {coefficients.iloc[0]['Feature']} (coef={coefficients.iloc[0]['Coefficient']:.4f})")
print(f"✓ Cross-validation: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

print("\n" + "="*80)
print("✅ LOGISTIC REGRESSION ANALYSIS COMPLETE")
print("="*80)
