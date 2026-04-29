import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd
from scipy.cluster.vq import kmeans, vq
from collections import Counter
from matplotlib.patches import Ellipse
from mpl_toolkits.mplot3d import Axes3D
from sklearn.metrics import accuracy_score, confusion_matrix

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

# Standardization (zero mean, unit variance) — we save mean & std for test
train_mean = X_train.mean()
train_std = X_train.std()
X_train_scaled = (X_train - train_mean) / train_std
X_train_scaled_np = X_train_scaled.to_numpy()

print("\nTraining data prepared. Shape:", X_train_scaled_np.shape)

# ========================
# Load NEW TEST data (Testing Data.csv) — unknown samples
# ========================
df_test = pd.read_csv('Testing Data.csv', 
                      na_values=['', ' ', 'NA', 'null', 'NULL', '#N/A'],
                      skipinitialspace=True)

for col in biomarkers:
    df_test[col] = pd.to_numeric(df_test[col], errors='coerce')

X_test = df_test[biomarkers].copy()
sample_ids = df_test['Sample_ID']  # keep IDs for output
true_groups_test = df_test['Group']  # True labels for evaluation

print(f"\nLoaded {len(df_test)} test samples from Testing Data.csv with true groups.")

# Impute & standardize test using TRAINING statistics (critical!)
X_test = X_test.fillna(train_mean)
X_test_scaled = (X_test - train_mean) / train_std
X_test_scaled_np = X_test_scaled.to_numpy()

# ========================
# PCA for 2D visualization (on training only)
# ========================
def pca(X, n_components=2):
    U, S, Vt = svd(X, full_matrices=False)
    return np.dot(X, Vt[:n_components].T)

X_pca_train = pca(X_train_scaled_np, n_components=2)
print("PCA complete (training). 2D shape:", X_pca_train.shape)

# ========================
# K-Means Clustering on TRAINING data (K=3)
# ========================
K = 3
centroids, distortion = kmeans(X_train_scaled_np, K)
cluster_labels_train, _ = vq(X_train_scaled_np, centroids)

print(f"\nK-means finished on training data (K={K}). Distortion (inertia): {distortion:.2f}")

# Map each training cluster to the majority true label
cluster_to_class = {}
for k in range(K):
    mask = (cluster_labels_train == k)
    if mask.sum() > 0:
        majority_class = Counter(labels_train[mask]).most_common(1)[0][0]
        cluster_to_class[k] = majority_class
    else:
        cluster_to_class[k] = "Unknown"

print("\nCluster → Majority Class mapping (from training):")
for k, cls in cluster_to_class.items():
    print(f"  Cluster {k} → {cls}")

# ========================
# Predict class for TEST samples (now with ground truth)
# ========================
print("\nPredicting classes for test samples in Testing Data.csv...")

# Assign each test sample to the nearest training centroid
cluster_labels_test, _ = vq(X_test_scaled_np, centroids)

# Map test cluster → predicted class using the training mapping
predicted_classes = []
for cl in cluster_labels_test:
    pred = cluster_to_class.get(cl, "Unmapped")
    predicted_classes.append(pred)

# Show results
print("\nPredictions vs True labels for test samples:")
for sid, pred, true in zip(sample_ids, predicted_classes, true_groups_test):
    print(f"  {sid}: Predicted → {pred} | True → {true}")

# ========================
# Performance Metrics: Accuracy and Specificity only
# ========================
# Convert to numeric for metrics (Healthy=0, OPMD=1, OSCC=2)
class_map = {'Healthy': 0, 'OPMD': 1, 'OSCC': 2}
y_true_num = true_groups_test.map(class_map).values
y_pred_num = pd.Series(predicted_classes).map(class_map).fillna(-1).astype(int).values

# Overall Accuracy
accuracy = accuracy_score(y_true_num, y_pred_num)
print(f"\nAccuracy on test set: {accuracy:.3f} ({accuracy*100:.1f}%)")

# Specificity (one-vs-rest average)
def specificity_score(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    spec = []
    for i in range(len(cm)):
        tn = np.sum(cm) - np.sum(cm[i, :]) - np.sum(cm[:, i]) + cm[i, i]
        fp = np.sum(cm[:, i]) - cm[i, i]
        spec.append(tn / (tn + fp) if (tn + fp) > 0 else 0)
    return np.mean(spec)

specificity = specificity_score(y_true_num, y_pred_num)
print(f"Macro-averaged Specificity on test set: {specificity:.3f} ({specificity*100:.1f}%)")

# ========================
# Bar Graph: Accuracy and Specificity for K-means on test set
# ========================
metrics = ['Accuracy', 'Specificity']
values = [accuracy, specificity]

plt.figure(figsize=(8, 6))
bars = plt.bar(metrics, values, color=['#1f77b4', '#ff7f0e'], alpha=0.85, edgecolor='black')

plt.title('K-means Clustering Performance on Test Set\n(Accuracy, Specificity)', fontsize=14, pad=20)
plt.ylabel('Score', fontsize=12)
plt.ylim(0, 1.05)
plt.grid(True, axis='y', alpha=0.3)

# Add value labels on bars
for bar, val in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

plt.tight_layout()
plt.savefig('kmeans_performance_bar.png', dpi=300, bbox_inches='tight')
print("\nBar graph saved as 'kmeans_performance_bar.png'")

plt.show()

# ========================
# Visualization with OVAL-SHAPED (ELLIPSES) enclosures + 3D plot (training only)
# ========================
plt.figure(figsize=(14, 6))

# Left: K-Means clusters with 95% confidence ellipses
ax1 = plt.subplot(1, 2, 1)
colors = ['blue', 'orange', 'red']  # Healthy, OPMD, OSCC

for k in range(K):
    cluster_points = X_pca_train[cluster_labels_train == k]
    if len(cluster_points) < 2:
        continue
    
    cx = cluster_points[:, 0].mean()
    cy = cluster_points[:, 1].mean()
    
    plt.scatter(cluster_points[:, 0], cluster_points[:, 1],
                c=colors[k], label=f'Cluster {k}', alpha=0.8, s=80, edgecolor='k')
    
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
                      color=colors[k], alpha=0.15, linewidth=3, fill=True)
    ax1.add_patch(ellipse)

plt.xlabel('Principal Component 1 (PC1)')
plt.ylabel('Principal Component 2 (PC2)')
plt.title('K-Means Clusters (K=3) on CD44 + CD59 + CD9\n(95% Confidence Ellipses)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.axis('equal')

# Right: True labels – now with 3 classes
ax2 = plt.subplot(1, 2, 2)
color_map = {'Healthy': 'blue', 'OPMD': 'orange', 'OSCC': 'red'}
scatter_colors = [color_map.get(lab, 'gray') for lab in labels_train]

scatter = plt.scatter(X_pca_train[:, 0], X_pca_train[:, 1],
                      c=scatter_colors, alpha=0.8, s=80, edgecolor='k')

plt.xlabel('Principal Component 1 (PC1)')
plt.ylabel('Principal Component 2 (PC2)')
plt.title('True Labels\n(Blue=Healthy, Orange=OPMD, Red=OSCC)')
plt.grid(True, alpha=0.3)
plt.axis('equal')

# Custom legend for true labels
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
# NEW: 3D Scatter Plot of the 3 Biomarkers (colored by K-means clusters) — training only
# ========================
fig3d = plt.figure(figsize=(10, 8))
ax3d = fig3d.add_subplot(111, projection='3d')

for k in range(K):
    mask = (cluster_labels_train == k)
    points_3d = X_train_scaled[mask]  # FIXED: use X_train_scaled instead of X_scaled
    
    ax3d.scatter(points_3d.iloc[:, 0], points_3d.iloc[:, 1], points_3d.iloc[:, 2],
                 c=colors[k], label=f'Cluster {k}', s=80, alpha=0.8, edgecolor='k')

ax3d.set_xlabel('CD44 (standardized)')
ax3d.set_ylabel('CD59 (standardized)')
ax3d.set_zlabel('CD9 (standardized)')
ax3d.set_title('3D View of CD44 + CD59 + CD9\n(K-Means Clusters - K=3)')
ax3d.legend()
ax3d.view_init(elev=25, azim=135)
ax3d.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ========================
# Cluster Purity Evaluation (training only)
# ========================
def calculate_purity(cluster_labels, true_labels):
    total = len(true_labels)
    correct = 0
    for k in range(K):
        mask = (cluster_labels == k)
        if mask.sum() == 0:
            continue
        majority_count = Counter(true_labels[mask]).most_common(1)[0][1]
        correct += majority_count
    return correct / total

purity = calculate_purity(cluster_labels_train, labels_train)
print(f"\nCluster Purity (training): {purity:.3f} ({purity*100:.1f}%)")

if purity > 0.85:
    print("Strong separation – CD44, CD59, CD9 distinguish Healthy, OPMD, and OSCC well!")
elif purity > 0.70:
    print("Good separation – reasonable distinction between the three groups.")
else:
    print("Moderate separation – may need additional markers or different clustering approach.")

# ========================
# Elbow Method Plot (to check optimal K) — training only
# ========================
distortions = []
ks = range(1, 10)
for k in ks:
    cent, dist = kmeans(X_train_scaled_np, k)
    distortions.append(dist)

plt.figure(figsize=(6, 4))
plt.plot(ks, distortions, 'bo-')
plt.xlabel('Number of Clusters (K)')
plt.ylabel('Distortion (Inertia)')
plt.title('Elbow Method – Optimal K for CD44 + CD59 + CD9')
plt.grid(True, alpha=0.3)
plt.show()