import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.linalg import svd
import statsmodels.api as sm
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from matplotlib.patches import Ellipse
from mpl_toolkits.mplot3d import Axes3D
import warnings

# Suppress warnings for clean output
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=sm.tools.sm_exceptions.PerfectSeparationWarning)

# ========================
# Load TRAINING data (Training Data.csv)
# ========================
df_train = pd.read_csv('Training Data.csv', 
                       na_values=['', ' ', 'NA', 'null', 'NULL', '#N/A'],
                       skipinitialspace=True)

biomarkers = ['CD44', 'CD59', 'CD9']

for col in biomarkers:
    df_train[col] = pd.to_numeric(df_train[col], errors='coerce')

X_train = df_train[biomarkers].copy()
labels_train = df_train['Group']  # 'Healthy', 'OPMD', 'OSCC'

print("Training dataset loaded. Groups found:", labels_train.unique())

# Mean imputation
print("\nTraining - Before imputation - NaN counts:")
print(X_train.isna().sum())

for col in biomarkers:
    mean_val = X_train[col].mean()
    X_train[col] = X_train[col].fillna(mean_val)

print("\nTraining - After imputation - NaN counts:")
print(X_train.isna().sum())

# Standardization — save mean & std for test
train_mean = X_train.mean()
train_std = X_train.std()
X_train_scaled = (X_train - train_mean) / train_std
X_train_scaled_np = X_train_scaled.to_numpy()

print("\nTraining data prepared. Shape:", X_train_scaled_np.shape)

# ========================
# Load TEST data (Testing Data.csv) with true groups
# ========================
df_test = pd.read_csv('Testing Data.csv', 
                      na_values=['', ' ', 'NA', 'null', 'NULL', '#N/A'],
                      skipinitialspace=True)

for col in biomarkers:
    df_test[col] = pd.to_numeric(df_test[col], errors='coerce')

X_test = df_test[biomarkers].copy()
sample_ids = df_test['Sample_ID']
true_groups_test = df_test['Group']   # True labels for evaluation

print(f"\nLoaded {len(df_test)} test samples from Testing Data.csv")
print("True groups in test set:", true_groups_test.unique())

# Impute & standardize test using TRAINING statistics
X_test = X_test.fillna(train_mean)
X_test_scaled = (X_test - train_mean) / train_std
X_test_scaled_np = X_test_scaled.to_numpy()

# ========================
# PCA for 2D visualization (training only)
# ========================
def pca(X, n_components=2):
    U, S, Vt = svd(X, full_matrices=False)
    return np.dot(X, Vt[:n_components].T)

X_pca_train = pca(X_train_scaled_np, n_components=2)
print("PCA complete (training). 2D shape:", X_pca_train.shape)

# ========================
# Multiclass Logistic Regression (One-vs-Rest) — train on training data
# ========================
print("\nTraining Multiclass Logistic Regression (One-vs-Rest)...")

classes = ['Healthy', 'OPMD', 'OSCC']
class_to_int = {'Healthy': 0, 'OPMD': 1, 'OSCC': 2}
y_multi_train = labels_train.map(class_to_int).to_numpy()

# Add intercept for training
X_train_scaled_const = sm.add_constant(X_train_scaled_np)

# Train one model per class (OvR)
models = {}
probs_all_train = np.zeros((len(y_multi_train), len(classes)))

for i, cls in enumerate(classes):
    y_ovr = (y_multi_train == i).astype(int)
    try:
        model = sm.Logit(y_ovr, X_train_scaled_const)
        result = model.fit(disp=0, maxiter=2000)
        models[cls] = result
        probs_all_train[:, i] = result.predict(X_train_scaled_const)
    except Exception as e:
        print(f"Warning: Fitting failed for {cls} - {str(e)}")
        probs_all_train[:, i] = 0.0

# Normalize probabilities
probs_all_train = np.exp(probs_all_train) / np.sum(np.exp(probs_all_train), axis=1, keepdims=True)
preds_train = np.argmax(probs_all_train, axis=1)

# Training accuracy
train_accuracy = accuracy_score(y_multi_train, preds_train)
print(f"Multiclass Logistic Regression Training Accuracy: {train_accuracy:.3f} ({train_accuracy*100:.1f}%)")

# Detailed multiclass metrics (macro average)
precision, recall, f1, _ = precision_recall_fscore_support(y_multi_train, preds_train, average='macro', zero_division=0)
print(f"Precision (macro): {precision:.3f}")
print(f"Recall (macro): {recall:.3f}")
print(f"F1-Score (macro): {f1:.3f}")

# Confusion matrix (training)
print("\nConfusion Matrix (training - rows: true, columns: predicted):")
print(confusion_matrix(y_multi_train, preds_train))

# ========================
# Predict on TEST samples (with true labels)
# ========================
print("\nPredicting classes for test samples in Testing Data.csv...")

X_test_scaled_const = sm.add_constant(X_test_scaled_np)

probs_all_test = np.zeros((len(X_test_scaled_np), len(classes)))

for i, cls in enumerate(classes):
    if cls in models:
        probs_all_test[:, i] = models[cls].predict(X_test_scaled_const)
    else:
        probs_all_test[:, i] = 0.0

# Normalize probabilities
probs_all_test = np.exp(probs_all_test) / np.sum(np.exp(probs_all_test), axis=1, keepdims=True)
preds_test = np.argmax(probs_all_test, axis=1)

int_to_class = {v: k for k, v in class_to_int.items()}
predicted_classes = [int_to_class.get(p, "Unknown") for p in preds_test]

# Show results
print("\nPredictions vs True labels:")
for sid, pred, true, prob in zip(sample_ids, predicted_classes, true_groups_test, np.max(probs_all_test, axis=1)):
    print(f"  {sid}: Predicted → {pred} (confidence: {prob:.3f}) | True → {true}")

# ========================
# Performance Metrics on TEST set: Accuracy and Specificity only
# ========================
# Use only classes present in test set for robust metrics
unique_test_classes = sorted(true_groups_test.unique())
class_map = {cls: i for i, cls in enumerate(unique_test_classes)}

y_true_num = true_groups_test.map(class_map).values
y_pred_num = pd.Series(predicted_classes).map(class_map).fillna(-1).astype(int).values

# Accuracy
accuracy = accuracy_score(y_true_num, y_pred_num)
print(f"\nAccuracy on test set: {accuracy:.3f} ({accuracy*100:.1f}%)")

# Macro-averaged Specificity
def specificity_score(y_true, y_pred, n_classes):
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    spec = []
    for i in range(n_classes):
        tn = cm.sum() - cm[i, :].sum() - cm[:, i].sum() + cm[i, i]
        fp = cm[:, i].sum() - cm[i, i]
        spec.append(tn / (tn + fp) if (tn + fp) > 0 else 0.0)
    return np.mean(spec)

specificity = specificity_score(y_true_num, y_pred_num, len(unique_test_classes))
print(f"Macro-averaged Specificity on test set: {specificity:.3f} ({specificity*100:.1f}%)")

# ========================
# Bar Graph: Accuracy and Specificity for Logistic Regression on Test Set
# ========================
metrics = ['Accuracy', 'Specificity']
values = [accuracy, specificity]

plt.figure(figsize=(8, 6))
bars = plt.bar(metrics, values, color=['#1f77b4', '#ff7f0e'], 
               alpha=0.85, edgecolor='black', width=0.6)

plt.title('Multiclass Logistic Regression Performance on Test Set\n(Accuracy, Specificity)', 
          fontsize=14, pad=20)
plt.ylabel('Score', fontsize=12)
plt.ylim(0, 1.05)
plt.grid(True, axis='y', alpha=0.3)

# Add value labels on bars
for bar, val in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('logistic_regression_performance_bar.png', dpi=300, bbox_inches='tight')
print("\nBar graph saved as 'logistic_regression_performance_bar.png'")

plt.show()

# ========================
# Visualization with OVAL-SHAPED (ELLIPSES) enclosures + 3D plot (training only)
# ========================
plt.figure(figsize=(14, 6))

# Left: Logistic decision clusters with 95% confidence ellipses
ax1 = plt.subplot(1, 2, 1)
colors = ['blue', 'orange', 'red']

for k, (cls, color) in enumerate(zip(classes, colors)):
    mask = (preds_train == k)
    cluster_points = X_pca_train[mask]
    
    if len(cluster_points) < 2:
        continue
    
    cx = cluster_points[:, 0].mean()
    cy = cluster_points[:, 1].mean()
    
    plt.scatter(cluster_points[:, 0], cluster_points[:, 1],
                c=color, label=f'Class {k} ({cls})', 
                alpha=0.8, s=80, edgecolor='k')
    
    plt.scatter(cx, cy, c='black', marker='X', s=300, linewidth=3,
                label='Center' if k == 0 else "")
    
    cov = np.cov(cluster_points.T)
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    eigenvalues = np.maximum(eigenvalues, 1e-8)
    
    order = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[order]
    eigenvectors = eigenvectors[:, order]
    angle = np.degrees(np.arctan2(*eigenvectors[:, 0][::-1]))
    
    width = 2 * np.sqrt(5.991 * eigenvalues[0])
    height = 2 * np.sqrt(5.991 * eigenvalues[1])
    
    ellipse = Ellipse((cx, cy), width, height, angle=angle,
                      color=color, alpha=0.15, linewidth=3, fill=True)
    ax1.add_patch(ellipse)

plt.xlabel('Principal Component 1 (PC1)')
plt.ylabel('Principal Component 2 (PC2)')
plt.title('Multiclass Logistic Regression Decision on CD44 + CD59 + CD9\n(95% Confidence Ellipses)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.axis('equal')

# Right: True labels
ax2 = plt.subplot(1, 2, 2)
color_map = {'Healthy': 'blue', 'OPMD': 'orange', 'OSCC': 'red'}
scatter_colors = [color_map.get(lab, 'gray') for lab in labels_train]

plt.scatter(X_pca_train[:, 0], X_pca_train[:, 1],
            c=scatter_colors, alpha=0.8, s=80, edgecolor='k')

plt.xlabel('Principal Component 1 (PC1)')
plt.ylabel('Principal Component 2 (PC2)')
plt.title('True Labels\n(Blue=Healthy, Orange=OPMD, Red=OSCC)')
plt.grid(True, alpha=0.3)
plt.axis('equal')

from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], marker='o', color='w', label='Healthy',
           markerfacecolor='blue', markersize=10),
    Line2D([0], [0], marker='o', color='w', label='OPMD',
           markerfacecolor='orange', markersize=10),
    Line2D([0], [0], marker='o', color='w', label='OSCC',
           markerfacecolor='red', markersize=10)
]
plt.legend(handles=legend_elements, loc='upper right')

plt.tight_layout()
plt.show()

# ========================
# 3D Scatter Plot (training only)
# ========================
fig3d = plt.figure(figsize=(10, 8))
ax3d = fig3d.add_subplot(111, projection='3d')

for k, (cls, color) in enumerate(zip(classes, colors)):
    mask = (preds_train == k)
    points_3d = X_train_scaled[mask]
    
    ax3d.scatter(points_3d.iloc[:, 0], points_3d.iloc[:, 1], points_3d.iloc[:, 2],
                 c=color, label=cls, s=80, alpha=0.8, edgecolor='k')

ax3d.set_xlabel('CD44 (standardized)')
ax3d.set_ylabel('CD59 (standardized)')
ax3d.set_zlabel('CD9 (standardized)')
ax3d.set_title('3D View of CD44 + CD59 + CD9\n(Multiclass Logistic Regression)')
ax3d.legend()
ax3d.view_init(elev=25, azim=135)
ax3d.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ========================
# Final Summary (training)
# ========================
print(f"\nMulticlass Logistic Regression Training Accuracy: {train_accuracy:.3f} ({train_accuracy*100:.1f}%)")

if train_accuracy > 0.85:
    print("Strong multiclass separation – CD44, CD59, CD9 distinguish Healthy, OPMD, and OSCC well!")
elif train_accuracy > 0.70:
    print("Good multiclass separation – reasonable distinction between the three groups.")
else:
    print("Moderate multiclass separation – may need additional markers or different model.")