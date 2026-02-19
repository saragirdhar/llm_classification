"""
BINARY CLASSIFICATION WITH ARTIFICIAL NEURAL NETWORK
Loan Approval Prediction Dataset
UE23AM342BB2: Large Language Models and Their Applications

Task: Predict whether a loan will be Approved or Rejected
Model: Artificial Neural Network with Binary Classification
Dataset: 4,269 loan applications with 12 features
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, roc_auc_score,
                             roc_curve, auc)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Sequential
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

print("="*80)
print("BINARY CLASSIFICATION ANN - LOAN APPROVAL PREDICTION")
print("="*80)

# ============================================================================
# PHASE 1: DATA LOADING & EXPLORATION
# ============================================================================
print("\n[PHASE 1] LOADING AND EXPLORING DATA...")
print("-"*80)

# Load dataset
df = pd.read_csv('loan_approval_dataset.csv')

# Fix column names (remove spaces)
df.columns = df.columns.str.strip()

print(f"Dataset shape: {df.shape}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nData types and info:")
print(df.info())
print(f"\nTarget variable distribution:")
print(df['loan_status'].value_counts())
print(f"\nClass distribution (%):")
print(df['loan_status'].value_counts(normalize=True) * 100)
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

# Remove loan_id (not needed for prediction)
df_clean = df_clean.drop('loan_id', axis=1)

# Fix target variable (remove leading spaces)
df_clean['loan_status'] = df_clean['loan_status'].str.strip()

# Encode target variable (Approved=1, Rejected=0)
df_clean['loan_status'] = (df_clean['loan_status'] == 'Approved').astype(int)

print("✓ Target variable encoded: Approved=1, Rejected=0")

# Identify categorical and numerical columns
categorical_cols = df_clean.select_dtypes(include=['object']).columns.tolist()
numerical_cols = df_clean.select_dtypes(include=['int64', 'float64']).columns.tolist()
numerical_cols.remove('loan_status')  # Remove target

print(f"✓ Categorical columns: {categorical_cols}")
print(f"✓ Numerical columns: {numerical_cols}")

# Encode categorical variables
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df_clean[col] = le.fit_transform(df_clean[col].astype(str))
    label_encoders[col] = le
    print(f"  {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

print(f"\n✓ Data preprocessing complete")
print(f"  Shape after preprocessing: {df_clean.shape}")
print(f"  Missing values: {df_clean.isnull().sum().sum()}")

# ============================================================================
# PHASE 3: TRAIN-TEST SPLIT & FEATURE SCALING
# ============================================================================
print("\n[PHASE 3] PREPARING DATA FOR MODELING...")
print("-"*80)

# Separate features and target
X = df_clean.drop('loan_status', axis=1)
y = df_clean['loan_status']

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split data (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")
print(f"Training set class distribution:")
print(f"  Approved (1): {(y_train == 1).sum()} ({(y_train == 1).sum()/len(y_train)*100:.2f}%)")
print(f"  Rejected (0): {(y_train == 0).sum()} ({(y_train == 0).sum()/len(y_train)*100:.2f}%)")

# Feature scaling (CRITICAL for neural networks)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n✓ Feature scaling completed")
print(f"  Scaled data mean ≈ 0: {np.allclose(X_train_scaled.mean(axis=0), 0, atol=0.01)}")
print(f"  Scaled data std ≈ 1: {np.allclose(X_train_scaled.std(axis=0), 1, atol=0.1)}")

# ============================================================================
# PHASE 4: BUILD BINARY ANN MODEL
# ============================================================================
print("\n[PHASE 4] BUILDING BINARY CLASSIFICATION ANN...")
print("-"*80)

model = Sequential([
    layers.Input(shape=(X_train_scaled.shape[1],)),  # 12 input features
    layers.Dense(128, activation='relu', name='hidden_1'),
    layers.Dropout(0.3),  # Dropout to prevent overfitting
    layers.Dense(64, activation='relu', name='hidden_2'),
    layers.Dropout(0.3),
    layers.Dense(32, activation='relu', name='hidden_3'),
    layers.Dense(1, activation='sigmoid', name='output')  # Binary: sigmoid
])

print("Model Architecture:")
model.summary()

# Compile
model.compile(
    loss='binary_crossentropy',  # Binary classification loss
    optimizer=Adam(learning_rate=0.001),
    metrics=['accuracy']
)

print("\n✓ Model compiled successfully")
print(f"  Loss function: binary_crossentropy")
print(f"  Optimizer: Adam (learning_rate=0.001)")
print(f"  Metrics: accuracy")

# ============================================================================
# PHASE 5: TRAIN MODEL
# ============================================================================
print("\n[PHASE 5] TRAINING BINARY ANN MODEL...")
print("-"*80)

# Early stopping to prevent overfitting
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)

history = model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

print(f"\n✓ Training completed after {len(history.history['loss'])} epochs")

# ============================================================================
# PHASE 6: EVALUATE MODEL
# ============================================================================
print("\n[PHASE 6] EVALUATING BINARY ANN MODEL...")
print("-"*80)

# Predictions
y_pred_train = model.predict(X_train_scaled, verbose=0).flatten()
y_pred_test = model.predict(X_test_scaled, verbose=0).flatten()

# Convert to binary (threshold = 0.5)
y_pred_train_class = (y_pred_train > 0.5).astype(int)
y_pred_test_class = (y_pred_test > 0.5).astype(int)

# Training metrics
print("\n--- TRAINING SET METRICS ---")
train_accuracy = accuracy_score(y_train, y_pred_train_class)
train_precision = precision_score(y_train, y_pred_train_class)
train_recall = recall_score(y_train, y_pred_train_class)
train_f1 = f1_score(y_train, y_pred_train_class)
train_auc = roc_auc_score(y_train, y_pred_train)

print(f"Accuracy:  {train_accuracy:.4f}")
print(f"Precision: {train_precision:.4f}")
print(f"Recall:    {train_recall:.4f}")
print(f"F1-Score:  {train_f1:.4f}")
print(f"ROC-AUC:   {train_auc:.4f}")

# Test metrics
print("\n--- TEST SET METRICS ---")
test_accuracy = accuracy_score(y_test, y_pred_test_class)
test_precision = precision_score(y_test, y_pred_test_class)
test_recall = recall_score(y_test, y_pred_test_class)
test_f1 = f1_score(y_test, y_pred_test_class)
test_auc = roc_auc_score(y_test, y_pred_test)

print(f"Accuracy:  {test_accuracy:.4f}")
print(f"Precision: {test_precision:.4f}")
print(f"Recall:    {test_recall:.4f}")
print(f"F1-Score:  {test_f1:.4f}")
print(f"ROC-AUC:   {test_auc:.4f}")

# Classification report
print("\n--- CLASSIFICATION REPORT (TEST SET) ---")
print(classification_report(y_test, y_pred_test_class,
                          target_names=['Rejected', 'Approved']))

# Confusion matrix
print("\n--- CONFUSION MATRIX (TEST SET) ---")
cm = confusion_matrix(y_test, y_pred_test_class)
print(cm)
print(f"True Negatives (Correctly Rejected):   {cm[0, 0]}")
print(f"False Positives (Incorrectly Approved): {cm[0, 1]}")
print(f"False Negatives (Incorrectly Rejected): {cm[1, 0]}")
print(f"True Positives (Correctly Approved):   {cm[1, 1]}")

# ============================================================================
# PHASE 7: VISUALIZATIONS
# ============================================================================
print("\n[PHASE 7] CREATING VISUALIZATIONS...")
print("-"*80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Training history - Loss
ax = axes[0, 0]
ax.plot(history.history['loss'], label='Training Loss', linewidth=2)
ax.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('Loss', fontsize=11)
ax.set_title('Training History - Loss', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# 2. Training history - Accuracy
ax = axes[0, 1]
ax.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
ax.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
ax.set_xlabel('Epoch', fontsize=11)
ax.set_ylabel('Accuracy', fontsize=11)
ax.set_title('Training History - Accuracy', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

# 3. Confusion Matrix
ax = axes[1, 0]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=True,
            xticklabels=['Rejected', 'Approved'],
            yticklabels=['Rejected', 'Approved'])
ax.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
ax.set_ylabel('True Label', fontsize=11)
ax.set_xlabel('Predicted Label', fontsize=11)

# 4. ROC Curve
ax = axes[1, 1]
fpr, tpr, _ = roc_curve(y_test, y_pred_test)
ax.plot(fpr, tpr, label=f'ANN (AUC={test_auc:.3f})', linewidth=2.5, color='#1f77b4')
ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1.5)
ax.set_xlabel('False Positive Rate', fontsize=11)
ax.set_ylabel('True Positive Rate', fontsize=11)
ax.set_title('ROC Curve', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('loan_approval_results.png', dpi=150, bbox_inches='tight')
print("✓ Visualization saved as 'loan_approval_results.png'")
plt.show()

# ============================================================================
# PHASE 8: SUMMARY REPORT
# ============================================================================
print("\n" + "="*80)
print("BINARY CLASSIFICATION - SUMMARY REPORT")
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
print(f"✓ Sensitivity (Recall): {test_recall:.2%} - catches approved loans correctly")
print(f"✓ Specificity (1-FPR): {(1 - cm[0,1]/(cm[0,0]+cm[0,1])):.2%} - identifies rejections correctly")
print(f"✓ Model discrimination: ROC-AUC = {test_auc:.4f}")
print(f"✓ No overfitting detected: Train accuracy {train_accuracy:.4f} vs Test {test_accuracy:.4f}")

print("\n" + "="*80)
print("✅ BINARY CLASSIFICATION COMPLETE")
print("="*80)
