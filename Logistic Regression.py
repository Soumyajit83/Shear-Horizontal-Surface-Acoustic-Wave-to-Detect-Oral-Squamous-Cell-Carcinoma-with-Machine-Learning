import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.linalg import svd
import statsmodels.api as sm
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                             confusion_matrix, matthews_corrcoef, roc_auc_score)
from matplotlib.patches import Ellipse
from mpl_toolkits.mplot3d import Axes3D
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import LabelBinarizer
import warnings
from sklearn.ensemble import RandomForestClassifier

# Suppress warnings for clean output
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=sm.tools.sm_exceptions.PerfectSeparationWarning)

# ========================
# Load TRAINING data (Healthy, OPMD, OSCC)
# ========================
df = pd.read_csv('biomarkers_updated_review.csv',
                 na_values=['', ' ', 'NA', 'null', 'NULL', '#N/A'],
                 skipinitialspace=True)

biomarkers = ['CD44', 'CD59', 'CD9']

for col in biomarkers:
    df[col] = pd.to_numeric(df[col], errors='coerce')

X = df[biomarkers].copy()
labels = df['Group']  # 'Healthy', 'OPMD', 'OSCC'

print("Training dataset loaded. Groups found:", labels.unique())

# Mean imputation
print("\nBefore imputation - NaN counts:")
print(X.isna().sum())

train_means = X.mean()
for col in biomarkers:
    X[col] = X[col].fillna(train_means[col])

print("\nAfter imputation - NaN counts:")
print(X.isna().sum())

# Standardization - training statistics are saved for the test set
train_mean = X.mean()
train_std = X.std()
X_scaled = (X - train_mean) / train_std
X_scaled_np = X_scaled.to_numpy()

print("\nData preparation complete. Shape:", X_scaled_np.shape)

# ========================
# Load TESTING data (independent samples)
# ========================
df_test = pd.read_csv('new_updated_review.csv',
                      na_values=['', ' ', 'NA', 'null', 'NULL', '#N/A'],
                      skipinitialspace=True)

for col in biomarkers:
    df_test[col] = pd.to_numeric(df_test[col], errors='coerce')

X_test = df_test[biomarkers].copy()
labels_test = df_test['Group']
sample_ids_test = df_test['Sample_ID']

# Impute and standardize the test set with TRAINING statistics only
X_test = X_test.fillna(train_means)
X_test_scaled = (X_test - train_mean) / train_std
X_test_scaled_np = X_test_scaled.to_numpy()

print(f"\nTesting dataset loaded: {len(df_test)} samples. Groups found:", labels_test.unique())

# ========================
# PCA for 2D visualization (training data)
# ========================
def pca(X, n_components=2):
    U, S, Vt = svd(X, full_matrices=False)
    return np.dot(X, Vt[:n_components].T)

X_pca = pca(X_scaled_np, n_components=2)
print("PCA complete. 2D shape:", X_pca.shape)

# ========================
# Multiclass Logistic Regression (One-vs-Rest), trained on TRAINING data
# ========================
print("\nTraining Multiclass Logistic Regression (One-vs-Rest)...")

classes = ['Healthy', 'OPMD', 'OSCC']
class_to_int = {'Healthy': 0, 'OPMD': 1, 'OSCC': 2}
y_multi = labels.map(class_to_int).to_numpy()
y_test = labels_test.map(class_to_int).to_numpy()

# Add intercept
X_scaled_const = sm.add_constant(X_scaled_np)
X_test_const = sm.add_constant(X_test_scaled_np, has_constant='add')

# Train one model per class (OvR)
models = {}
probs_all = np.zeros((len(y_multi), len(classes)))
probs_test = np.zeros((len(y_test), len(classes)))

for i, cls in enumerate(classes):
    y_ovr = (y_multi == i).astype(int)  # Binary: 1 = current class, 0 = others
    try:
        model = sm.Logit(y_ovr, X_scaled_const)
        result = model.fit(disp=0, maxiter=200)
        models[cls] = result
        probs_all[:, i] = result.predict(X_scaled_const)
        probs_test[:, i] = result.predict(X_test_const)
    except Exception as e:
        print(f"Warning: Fitting failed for {cls} - {str(e)}")
        probs_all[:, i] = 0.0  # Fallback
        probs_test[:, i] = 0.0

# Normalize probabilities (softmax-like)
probs_all = np.exp(probs_all) / np.sum(np.exp(probs_all), axis=1, keepdims=True)
preds = np.argmax(probs_all, axis=1)

probs_test = np.exp(probs_test) / np.sum(np.exp(probs_test), axis=1, keepdims=True)
preds_test = np.argmax(probs_test, axis=1)

# Training accuracy
train_accuracy = accuracy_score(y_multi, preds)
print(f"Multiclass Logistic Regression Training Accuracy: {train_accuracy:.3f} ({train_accuracy*100:.1f}%)")

# ========================
# Predictions and performance on the TEST set
# ========================
print("\nPredictions for test samples:")
for sid, p, t in zip(sample_ids_test, preds_test, labels_test):
    print(f"  {sid}: Predicted -> {classes[p]} | True -> {t}")

def specificity_score(y_true, y_pred, n_classes):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    spec = []
    for i in range(n_classes):
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        spec.append(tn / (tn + fp) if (tn + fp) > 0 else 0)
    return np.mean(spec)

test_accuracy = accuracy_score(y_test, preds_test)
test_bal_accuracy = balanced_accuracy_score(y_test, preds_test)
precision, recall, f1, _ = precision_recall_fscore_support(y_test, preds_test, labels=[0, 1, 2],
                                                           average='macro', zero_division=0)
test_specificity = specificity_score(y_test, preds_test, len(classes))
test_mcc = matthews_corrcoef(y_test, preds_test)
test_auc = roc_auc_score(y_test, probs_test, multi_class='ovr')

print("\n===== Logistic Regression: TEST SET performance =====")
print(f"Accuracy: {test_accuracy:.3f} ({test_accuracy*100:.1f}%)")
print(f"Balanced accuracy: {test_bal_accuracy:.3f}")
print(f"Precision (macro): {precision:.3f}")
print(f"Recall (macro): {recall:.3f}")
print(f"F1-Score (macro): {f1:.3f}")
print(f"Specificity (macro): {test_specificity:.3f}")
print(f"MCC: {test_mcc:.3f}")
print(f"ROC AUC (one-vs-rest, macro): {test_auc:.3f}")

# Confusion matrix
print("\nConfusion Matrix (rows: true, columns: predicted; order Healthy, OPMD, OSCC):")
print(confusion_matrix(y_test, preds_test, labels=[0, 1, 2]))

# ========================
# Visualization with OVAL-SHAPED (ELLIPSES) enclosures + 3D plot (training data)
# ========================
plt.figure(figsize=(14, 6))

# Left: Logistic decision clusters with 95% confidence ellipses (NO CENTER)
ax1 = plt.subplot(1, 2, 1)
colors = ['blue', 'orange', 'red']  # Healthy, OPMD, OSCC

for k in range(3):
    mask = (preds == k)
    cluster_points = X_pca[mask]

    if len(cluster_points) < 2:
        continue

    cx = cluster_points[:, 0].mean()
    cy = cluster_points[:, 1].mean()

    plt.scatter(cluster_points[:, 0], cluster_points[:, 1],
                c=colors[k], label=classes[k],
                alpha=0.8, s=80, edgecolor='k')

    cov = np.cov(cluster_points.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)  # eigh: covariance matrix is symmetric
    eigenvalues = np.maximum(eigenvalues, 1e-8)

    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    angle = np.degrees(np.arctan2(*eigenvectors[:, 0][::-1]))

    width = 2 * np.sqrt(5.991 * eigenvalues[0])
    height = 2 * np.sqrt(5.991 * eigenvalues[1])

    ellipse = Ellipse((cx, cy), width, height, angle=angle,
                      color=colors[k], alpha=0.15, linewidth=3, fill=True)
    ax1.add_patch(ellipse)

ax1.set_xlabel('Principal Component 1 (PC1)', fontsize=18)
ax1.set_ylabel('Principal Component 2 (PC2)', fontsize=18)
ax1.set_title('Multiclass Logistic Regression Decision on CD44 + CD59 + CD9\n(95% Confidence Ellipses)', fontsize=18)
ax1.legend(fontsize=18)
ax1.tick_params(axis='both', labelsize=18)
ax1.grid(True, alpha=0.3)
ax1.axis('equal')

# Right: True labels - 3 classes
ax2 = plt.subplot(1, 2, 2)
color_map = {'Healthy': 'blue', 'OPMD': 'orange', 'OSCC': 'red'}
scatter_colors = [color_map.get(lab, 'gray') for lab in labels]

scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1],
                      c=scatter_colors, alpha=0.8, s=80, edgecolor='k')

ax2.set_xlabel('Principal Component 1 (PC1)', fontsize=18)
ax2.set_ylabel('Principal Component 2 (PC2)', fontsize=18)
ax2.set_title('True Labels\n(Blue=Healthy, Orange=OPMD, Red=OSCC)', fontsize=18)
ax2.tick_params(axis='both', labelsize=18)
ax2.grid(True, alpha=0.3)
ax2.axis('equal')

from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', label='Healthy',
           markerfacecolor='blue', markersize=10),
    Line2D([0], [0], marker='o', color='w', label='OPMD',
           markerfacecolor='orange', markersize=10),
    Line2D([0], [0], marker='o', color='w', label='OSCC',
           markerfacecolor='red', markersize=10)
]
ax2.legend(handles=legend_elements, loc='upper right', fontsize=14)

plt.tight_layout()
plt.show()

# ========================
# 3D Scatter Plot of the 3 Biomarkers (colored by Logistic decision, training data)
# ========================
fig3d = plt.figure(figsize=(10, 8))
ax3d = fig3d.add_subplot(111, projection='3d')

for k in range(3):
    mask = (preds == k)
    points_3d = X_scaled[mask]

    ax3d.scatter(points_3d.iloc[:, 0], points_3d.iloc[:, 1], points_3d.iloc[:, 2],
                 c=colors[k], label=classes[k], s=80, alpha=0.8, edgecolor='k')

ax3d.set_xlabel('CD44 (standardized)', fontsize=18)
ax3d.set_ylabel('CD59 (standardized)', fontsize=18)
ax3d.set_zlabel('CD9 (standardized)', fontsize=18)
ax3d.set_title('3D View of CD44 + CD59 + CD9\n(Multiclass Logistic Regression)', fontsize=18)
ax3d.legend(fontsize=18)
ax3d.tick_params(axis='both', labelsize=10)
ax3d.view_init(elev=25, azim=135)
ax3d.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ========================
# Feature Importance Plot using Random Forest (training data)
# ========================
print("\nGenerating Feature Importance Plot...")

rf_model = RandomForestClassifier(n_estimators=1000, random_state=42)
rf_model.fit(X_scaled_np, y_multi)

importances = rf_model.feature_importances_
sorted_idx = np.argsort(importances)[::-1]

colors = ['#20B2AA', '#66CDAA', '#98FB98']

plt.figure(figsize=(8, 5))
plt.barh(range(len(biomarkers)), importances[sorted_idx], align='center', color=colors, alpha=0.9)
plt.yticks(range(len(biomarkers)), [biomarkers[i] for i in sorted_idx])
plt.xlabel('Relative Importance', fontsize=16)
plt.title('Feature Importance of Biomarkers\n(Random Forest Classifier)', fontsize=18)
plt.tick_params(axis='both', labelsize=14)
plt.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.show()

# ========================
# Final Summary
# ========================
print(f"\nMulticlass Logistic Regression Training Accuracy: {train_accuracy:.3f} ({train_accuracy*100:.1f}%)")
print(f"Multiclass Logistic Regression Test Accuracy: {test_accuracy:.3f} ({test_accuracy*100:.1f}%)")

if test_accuracy > 0.85:
    print("Strong multiclass separation – CD44, CD59, CD9 distinguish Healthy, OPMD, and OSCC well!")
elif test_accuracy > 0.70:
    print("Good multiclass separation – reasonable distinction between the three groups.")
else:
    print("Moderate multiclass separation – may need additional markers or different model.")