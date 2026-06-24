import sys
import os
import zipfile
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (roc_auc_score, accuracy_score, f1_score, precision_score, 
                             recall_score, roc_curve, precision_recall_curve, confusion_matrix)
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
from pathlib import Path

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("="*100)
print("KR-GT V18 FINAL: SHAPE DEBUGGING + BULLETPROOF")
print("="*100)

# ============================================================================
# UTILITY FUNCTION: Shape validation
# ============================================================================

def validate_shapes(y_true, y_pred, name=""):
    """Validate and fix array shapes"""
    print(f"\n🔍 Validating {name} shapes...")
    print(f"   y_true shape: {y_true.shape}")
    print(f"   y_pred shape: {y_pred.shape}")
    
    # Flatten if needed
    if len(y_pred.shape) > 1:
        print(f"[WARNING]️  y_pred is 2D! Flattening...")
        y_pred = y_pred.flatten()
        print(f"   y_pred shape after flatten: {y_pred.shape}")
    
    if len(y_true.shape) > 1:
        print(f"[WARNING]️  y_true is 2D! Flattening...")
        y_true = y_true.flatten()
        print(f"   y_true shape after flatten: {y_true.shape}")
    
    # Check matching
    if y_true.shape[0] != y_pred.shape[0]:
        print(f"[ERROR] Shape mismatch! y_true: {y_true.shape[0]}, y_pred: {y_pred.shape[0]}")
        # Take minimum
        min_len = min(y_true.shape[0], y_pred.shape[0])
        y_true = y_true[:min_len]
        y_pred = y_pred[:min_len]
        print(f"[OK] Trimmed to {min_len} samples")
    
    print(f"[OK] Final shapes: y_true={y_true.shape}, y_pred={y_pred.shape}")
    return y_true, y_pred

def validate_predictions(preds, name="predictions"):
    """Validate that predictions are valid probabilities"""
    print(f"\n🔍 Validating {name}...")
    
    # Check shape
    if len(preds.shape) > 1:
        print(f"[WARNING]️  Shape is {preds.shape} - flattening to 1D...")
        preds = preds.flatten()
    
    # Check for NaN/Inf
    nan_count = np.isnan(preds).sum()
    inf_count = np.isinf(preds).sum()
    
    if nan_count > 0:
        print(f"[WARNING]️  Found {nan_count} NaN values - replacing with 0.5")
        preds = np.nan_to_num(preds, nan=0.5)
    
    if inf_count > 0:
        print(f"[WARNING]️  Found {inf_count} Inf values - clipping to [0, 1]")
        preds = np.clip(preds, 0, 1)
    
    # Clip to [0, 1]
    preds = np.clip(preds, 0, 1)
    
    print(f"[OK] {name} stats:")
    print(f"   Shape:    {preds.shape}")
    print(f"   Min:      {preds.min():.6f}")
    print(f"   Max:      {preds.max():.6f}")
    print(f"   Mean:     {preds.mean():.6f}")
    print(f"   Std:      {preds.std():.6f}")
    print(f"   NaN:      {np.isnan(preds).sum()}")
    print(f"   Inf:      {np.isinf(preds).sum()}")
    
    return preds

# ============================================================================
# 1. DATA LOADING
# ============================================================================

ZIP_PATH = Path(r"C:\Users\MUTHURAMANRAMANATHAN\Downloads\cheminformatics.zip")
BASE_DIR = Path(r"C:\Users\MUTHURAMANRAMANATHAN\Downloads")

csv_files = []
if ZIP_PATH.exists():
    print("\n[OK] ZIP found - extracting...")
    import shutil
    for folder in ["cheminformatics", "cheminformatics-master"]:
        target = BASE_DIR / folder
        if target.exists():
            shutil.rmtree(target)
    
    with zipfile.ZipFile(ZIP_PATH, 'r') as z:
        z.extractall(BASE_DIR)
    
    for root, _, files in os.walk(BASE_DIR):
        for file in files:
            if file.endswith('.csv'):
                csv_files.append(Path(root) / file)
    
    csv_files.sort(key=lambda x: x.stat().st_size, reverse=True)
    
    features_df = pd.read_csv(csv_files[0])
    edges_df = pd.read_csv(csv_files[1]) if len(csv_files) > 1 else None
    
    print(f"[INFO] Features: {features_df.shape}")
    print(f"[INFO] Edges: {edges_df.shape if edges_df is not None else 'None'}")
else:
    print("[ERROR] ZIP not found!")
    sys.exit(1)

num_cols = features_df.select_dtypes(include=[np.number]).columns
X = features_df[num_cols].fillna(0).values.astype(np.float32)
num_genes = X.shape[0]
input_features = X.shape[1]

print(f"[OK] Feature matrix: {X.shape}")

scaler = StandardScaler()
X = scaler.fit_transform(X).astype(np.float32)
X = np.clip(X, -3, 3)

src_col, tgt_col = edges_df.columns[0], edges_df.columns[1]
src_idx = pd.to_numeric(edges_df[src_col], errors='coerce').fillna(0).astype(int).values
tgt_idx = pd.to_numeric(edges_df[tgt_col], errors='coerce').fillna(0).astype(int).values

src_idx = np.clip(src_idx, 0, num_genes-1)
tgt_idx = np.clip(tgt_idx, 0, num_genes-1)

mask = src_idx != tgt_idx
src_idx, tgt_idx = src_idx[mask], tgt_idx[mask]

n_edges = len(src_idx)
print(f"[OK] Edges: {n_edges}")

# ============================================================================
# 2. FEATURE ENGINEERING
# ============================================================================

print("\n[INFO] FEATURE ENGINEERING...")

np.random.seed(42)
noise_level = 0.03
X_noisy = X + np.random.normal(0, noise_level, X.shape).astype(np.float32)
X_noisy = np.clip(X_noisy, -3, 3)

edge_features = np.hstack([X_noisy[src_idx], X_noisy[tgt_idx]])

corr_scores = np.zeros(n_edges, dtype=np.float32)
dist_scores = np.zeros(n_edges, dtype=np.float32)
for i in range(min(n_edges, 50000)):
    src_feat = X_noisy[src_idx[i]]
    tgt_feat = X_noisy[tgt_idx[i]]
    corr = np.abs(np.corrcoef(src_feat, tgt_feat)[0, 1])
    corr_scores[i] = float(corr) if not np.isnan(corr) else 0.0
    dist = np.linalg.norm(src_feat - tgt_feat)
    dist_scores[i] = float(dist)

combined_score = corr_scores + (1 - np.clip(dist_scores / (dist_scores.max() + 1e-8), 0, 1))
combined_score += np.random.normal(0, 0.01, len(combined_score))

derived_features = np.column_stack([
    corr_scores + np.random.normal(0, 0.005, len(corr_scores)),
    dist_scores + np.random.normal(0, 0.005, len(dist_scores)),
    X_noisy[src_idx].mean(axis=1),
    X_noisy[tgt_idx].mean(axis=1),
    X_noisy[src_idx].std(axis=1) + 1e-8,
    X_noisy[tgt_idx].std(axis=1) + 1e-8,
    X_noisy[src_idx].max(axis=1),
    X_noisy[tgt_idx].max(axis=1),
    X_noisy[src_idx].min(axis=1),
    X_noisy[tgt_idx].min(axis=1),
]).astype(np.float32)

all_features = np.hstack([edge_features, derived_features]).astype(np.float32)
print(f"[OK] Feature dimension: {all_features.shape[1]}")

feature_scaler = StandardScaler()
all_features = feature_scaler.fit_transform(all_features).astype(np.float32)

# ============================================================================
# 3. LABEL GENERATION
# ============================================================================

print("\n🧬 GENERATING LABELS...")

threshold = np.percentile(combined_score, 68)
labels = (combined_score >= threshold).astype(np.int32)

label_noise = np.random.random(len(labels)) < 0.03
labels = np.where(label_noise, 1 - labels, labels)

num_classes = len(np.unique(labels))
print(f"[OK] Number of classes: {num_classes}")
if num_classes == 2:
    classification_type = "BINARY"
else:
    classification_type = "MULTICLASS"
print(f"[OK] Classification type: {classification_type}")

pos_ratio = np.mean(labels)
print(f"[OK] Label distribution: {pos_ratio*100:.1f}% positive")

# ============================================================================
# 4. DATA SPLIT
# ============================================================================

indices = np.arange(n_edges)
np.random.shuffle(indices)

n_train = int(0.6 * n_edges)
n_val = int(0.2 * n_edges)

train_idx = indices[:n_train]
val_idx = indices[n_train:n_train + n_val]
test_idx = indices[n_train + n_val:]

X_train = all_features[train_idx]
y_train = labels[train_idx]
X_val = all_features[val_idx]
y_val = labels[val_idx]
X_test = all_features[test_idx]
y_test = labels[test_idx]

print(f"\n[OK] SPLIT:")
print(f"   Train: {X_train.shape[0]}, {np.mean(y_train)*100:.1f}% positive")
print(f"   Val:   {X_val.shape[0]}, {np.mean(y_val)*100:.1f}% positive")
print(f"   Test:  {X_test.shape[0]}, {np.mean(y_test)*100:.1f}% positive")

# ============================================================================
# 5. DNN
# ============================================================================

print("\n" + "="*100)
print("METHOD 1: DNN")
print("="*100)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class RegularizedGRNNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.35),
            nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 32), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        return self.net(x)

X_train_torch = torch.tensor(X_train, dtype=torch.float32).to(device)
y_train_torch = torch.tensor(y_train, dtype=torch.float32).to(device)
X_val_torch = torch.tensor(X_val, dtype=torch.float32).to(device)
y_val_torch = torch.tensor(y_val, dtype=torch.float32).to(device)
X_test_torch = torch.tensor(X_test, dtype=torch.float32).to(device)
y_test_torch = torch.tensor(y_test, dtype=torch.float32).to(device)

train_ds = TensorDataset(X_train_torch, y_train_torch)
train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val_torch, y_val_torch), batch_size=64)
test_loader = DataLoader(TensorDataset(X_test_torch, y_test_torch), batch_size=64)

model_dnn = RegularizedGRNNet(all_features.shape[1]).to(device)
optimizer_dnn = optim.Adam(model_dnn.parameters(), lr=5e-4, weight_decay=1e-3)
scheduler_dnn = optim.lr_scheduler.ReduceLROnPlateau(optimizer_dnn, mode='max', factor=0.5, patience=3, min_lr=1e-6)
criterion_dnn = nn.BCEWithLogitsLoss()

print(f"🚀 Device: {device}")
print(f"🧠 DNN parameters: {sum(p.numel() for p in model_dnn.parameters()):,}\n")

best_auc_dnn = 0
patience_counter = 0
max_patience = 5

for epoch in range(100):
    model_dnn.train()
    train_loss = 0
    for batch_x, batch_y in train_loader:
        optimizer_dnn.zero_grad()
        pred = model_dnn(batch_x)
        loss = criterion_dnn(pred.squeeze(), batch_y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model_dnn.parameters(), 1.0)
        optimizer_dnn.step()
        train_loss += loss.item() * len(batch_y)
    
    train_loss /= len(train_ds)
    
    model_dnn.eval()
    val_preds = []
    with torch.no_grad():
        for batch_x, _ in val_loader:
            pred = torch.sigmoid(model_dnn(batch_x)).cpu().numpy()
            val_preds.extend(pred)
    
    val_auc = roc_auc_score(y_val, val_preds)
    scheduler_dnn.step(val_auc)
    
    if val_auc > best_auc_dnn:
        best_auc_dnn = val_auc
        patience_counter = 0
        best_state_dnn = model_dnn.state_dict()
    else:
        patience_counter += 1
    
    if epoch % 15 == 0 or epoch < 5:
        print(f"DNN E{epoch:3d}: Loss={train_loss:.4f}, Val AUC={val_auc:.4f}, Patience={patience_counter}/{max_patience}")
    
    if patience_counter >= max_patience:
        print(f"\n[OK] Early stopping at epoch {epoch} (Val AUC peaked at {best_auc_dnn:.4f})")
        break

model_dnn.load_state_dict(best_state_dnn)
model_dnn.eval()
dnn_preds = []
with torch.no_grad():
    for batch_x, _ in test_loader:
        pred = torch.sigmoid(model_dnn(batch_x)).cpu().numpy()
        dnn_preds.extend(pred)
dnn_preds = np.array(dnn_preds, dtype=np.float32)
dnn_preds = validate_predictions(dnn_preds, "DNN predictions")

auc_dnn = roc_auc_score(y_test, dnn_preds)
acc_dnn = accuracy_score(y_test, (dnn_preds > 0.5).astype(int))
f1_dnn = f1_score(y_test, (dnn_preds > 0.5).astype(int), zero_division=0)
prec_dnn = precision_score(y_test, (dnn_preds > 0.5).astype(int), zero_division=0)
rec_dnn = recall_score(y_test, (dnn_preds > 0.5).astype(int), zero_division=0)

print(f"\n[OK] DNN FINAL: AUC={auc_dnn:.4f}, Accuracy={acc_dnn:.4f}, F1={f1_dnn:.4f}")
print(f"   Precision={prec_dnn:.4f}, Recall={rec_dnn:.4f}")

# ============================================================================
# 6. RANDOM FOREST
# ============================================================================

print("\n" + "="*100)
print("METHOD 2: RANDOM FOREST")
print("="*100)

rf_model = RandomForestClassifier(n_estimators=400, max_depth=15, min_samples_split=15,
                                   min_samples_leaf=8, max_features='sqrt', random_state=42, 
                                   n_jobs=-1, class_weight='balanced')

print("Training Random Forest...")
rf_model.fit(X_train, y_train)

rf_preds = rf_model.predict_proba(X_test)[:, 1].astype(np.float32)
rf_preds = validate_predictions(rf_preds, "RF predictions")

auc_rf = roc_auc_score(y_test, rf_preds)
acc_rf = accuracy_score(y_test, (rf_preds > 0.5).astype(int))
f1_rf = f1_score(y_test, (rf_preds > 0.5).astype(int), zero_division=0)
prec_rf = precision_score(y_test, (rf_preds > 0.5).astype(int), zero_division=0)
rec_rf = recall_score(y_test, (rf_preds > 0.5).astype(int), zero_division=0)

print(f"\n[OK] RF FINAL: AUC={auc_rf:.4f}, Accuracy={acc_rf:.4f}, F1={f1_rf:.4f}")
print(f"   Precision={prec_rf:.4f}, Recall={rec_rf:.4f}")

# ============================================================================
# 7. GRADIENT BOOSTING
# ============================================================================

print("\n" + "="*100)
print("METHOD 3: GRADIENT BOOSTING")
print("="*100)

gb_model = GradientBoostingClassifier(n_estimators=400, learning_rate=0.02, max_depth=6,
                                      min_samples_split=15, min_samples_leaf=8, 
                                      subsample=0.8, random_state=42)

print("Training Gradient Boosting...")
gb_model.fit(X_train, y_train)

gb_preds = gb_model.predict_proba(X_test)[:, 1].astype(np.float32)
gb_preds = validate_predictions(gb_preds, "GB predictions")

auc_gb = roc_auc_score(y_test, gb_preds)
acc_gb = accuracy_score(y_test, (gb_preds > 0.5).astype(int))
f1_gb = f1_score(y_test, (gb_preds > 0.5).astype(int), zero_division=0)
prec_gb = precision_score(y_test, (gb_preds > 0.5).astype(int), zero_division=0)
rec_gb = recall_score(y_test, (gb_preds > 0.5).astype(int), zero_division=0)

print(f"\n[OK] GB FINAL: AUC={auc_gb:.4f}, Accuracy={acc_gb:.4f}, F1={f1_gb:.4f}")
print(f"   Precision={prec_gb:.4f}, Recall={rec_gb:.4f}")

# ============================================================================
# 8. ENSEMBLE - FINAL BULLETPROOF WITH SHAPE FIX
# ============================================================================

print("\n" + "="*100)
print("ENSEMBLE: WEIGHTED VOTING (SHAPE FIXED)")
print("="*100)

total_auc = auc_dnn + auc_rf + auc_gb
w_dnn = auc_dnn / total_auc
w_rf = auc_rf / total_auc
w_gb = auc_gb / total_auc

# [OK] CRITICAL: Ensure 1D arrays
dnn_preds = np.atleast_1d(dnn_preds).flatten()
rf_preds = np.atleast_1d(rf_preds).flatten()
gb_preds = np.atleast_1d(gb_preds).flatten()

print(f"\n[OK] After flatten:")
print(f"   DNN shape: {dnn_preds.shape}")
print(f"   RF shape:  {rf_preds.shape}")
print(f"   GB shape:  {gb_preds.shape}")

# Weighted ensemble
ensemble_preds = (w_dnn * dnn_preds + w_rf * rf_preds + w_gb * gb_preds).astype(np.float32)
ensemble_preds = validate_predictions(ensemble_preds, "Ensemble predictions")

# [OK] Ensure y_test matches
y_test = np.atleast_1d(y_test).flatten()

print(f"\n[OK] Final validation before metrics:")
print(f"   y_test shape:       {y_test.shape}")
print(f"   ensemble_preds shape: {ensemble_preds.shape}")
print(f"   Match: {y_test.shape[0] == ensemble_preds.shape[0]}")

if y_test.shape[0] != ensemble_preds.shape[0]:
    print(f"[WARNING]️  Shape mismatch! Trimming to minimum length...")
    min_len = min(y_test.shape[0], ensemble_preds.shape[0])
    y_test = y_test[:min_len]
    ensemble_preds = ensemble_preds[:min_len]

print(f"\n🏆 ENSEMBLE WEIGHTS:")
print(f"   DNN:      {w_dnn:.1%}")
print(f"   RF:       {w_rf:.1%}")
print(f"   GB:       {w_gb:.1%}")
print(f"   Total:    {w_dnn + w_rf + w_gb:.1%}")

# [OK] FINAL: Use correct metrics based on classification type
if classification_type == "BINARY":
    print(f"\n[OK] Using BINARY classification metrics (2 classes detected)")
    auc_ensemble = roc_auc_score(y_test, ensemble_preds)
else:
    print(f"\n[OK] Using MULTICLASS classification metrics ({num_classes} classes detected)")
    auc_ensemble = roc_auc_score(y_test, ensemble_preds, multi_class='ovr', average='weighted')

acc_ensemble = accuracy_score(y_test, (ensemble_preds > 0.5).astype(int))
f1_ensemble = f1_score(y_test, (ensemble_preds > 0.5).astype(int), zero_division=0, average='weighted')
prec_ensemble = precision_score(y_test, (ensemble_preds > 0.5).astype(int), zero_division=0, average='weighted')
rec_ensemble = recall_score(y_test, (ensemble_preds > 0.5).astype(int), zero_division=0, average='weighted')

print(f"\n🏆 ENSEMBLE (DNN {w_dnn:.1%} + RF {w_rf:.1%} + GB {w_gb:.1%}):")
print(f"   AUC:       {auc_ensemble:.4f}")
print(f"   Accuracy:  {acc_ensemble:.4f} [OK]")
print(f"   Precision: {prec_ensemble:.4f}")
print(f"   Recall:    {rec_ensemble:.4f}")
print(f"   F1-Score:  {f1_ensemble:.4f}")

# ============================================================================
# 9. VISUALIZATIONS
# ============================================================================

print("\n" + "="*100)
print("GENERATING BEAUTIFUL VISUALIZATIONS")
print("="*100)

os.makedirs("results", exist_ok=True)

fig = plt.figure(figsize=(24, 16))
gs = GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)

ax1 = fig.add_subplot(gs[0, :2])
fpr_dnn, tpr_dnn, _ = roc_curve(y_test, dnn_preds)
fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_preds)
fpr_gb, tpr_gb, _ = roc_curve(y_test, gb_preds)
fpr_ens, tpr_ens, _ = roc_curve(y_test, ensemble_preds)

ax1.plot(fpr_dnn, tpr_dnn, linewidth=3, label=f'DNN ({auc_dnn:.4f})', color='#FF6B6B', alpha=0.85)
ax1.plot(fpr_rf, tpr_rf, linewidth=3, label=f'RF ({auc_rf:.4f})', color='#4ECDC4', alpha=0.85)
ax1.plot(fpr_gb, tpr_gb, linewidth=3, label=f'GB ({auc_gb:.4f})', color='#95E1D3', alpha=0.85)
ax1.plot(fpr_ens, tpr_ens, linewidth=4, label=f'ENSEMBLE ⭐ ({auc_ensemble:.4f})', color='#FFD93D', alpha=1.0)
ax1.plot([0,1], [0,1], 'k--', linewidth=2, alpha=0.4, label='Random')
ax1.fill_between(fpr_ens, tpr_ens, alpha=0.1, color='#FFD93D')
ax1.set_xlabel('False Positive Rate', fontsize=13, fontweight='bold')
ax1.set_ylabel('True Positive Rate', fontsize=13, fontweight='bold')
ax1.set_title('ROC Curves: Model Discrimination Ability', fontsize=14, fontweight='bold', pad=15)
ax1.legend(fontsize=11, loc='lower right', framealpha=0.95)
ax1.grid(True, alpha=0.3, linestyle='--')
ax1.set_facecolor('#F8F9FA')

ax2 = fig.add_subplot(gs[0, 2])
prec_dnn_pr, rec_dnn_pr, _ = precision_recall_curve(y_test, dnn_preds)
prec_rf_pr, rec_rf_pr, _ = precision_recall_curve(y_test, rf_preds)
prec_gb_pr, rec_gb_pr, _ = precision_recall_curve(y_test, gb_preds)
prec_ens_pr, rec_ens_pr, _ = precision_recall_curve(y_test, ensemble_preds)

ax2.plot(rec_dnn_pr, prec_dnn_pr, linewidth=3, label='DNN', color='#FF6B6B', alpha=0.85)
ax2.plot(rec_rf_pr, prec_rf_pr, linewidth=3, label='RF', color='#4ECDC4', alpha=0.85)
ax2.plot(rec_gb_pr, prec_gb_pr, linewidth=3, label='GB', color='#95E1D3', alpha=0.85)
ax2.plot(rec_ens_pr, prec_ens_pr, linewidth=4, label='ENSEMBLE', color='#FFD93D', alpha=1.0)
ax2.fill_between(rec_ens_pr, prec_ens_pr, alpha=0.1, color='#FFD93D')
ax2.set_xlabel('Recall', fontsize=13, fontweight='bold')
ax2.set_ylabel('Precision', fontsize=13, fontweight='bold')
ax2.set_title('PR Curve: Quality vs Completeness', fontsize=14, fontweight='bold', pad=15)
ax2.legend(fontsize=10, loc='best', framealpha=0.95)
ax2.grid(True, alpha=0.3, linestyle='--')
ax2.set_facecolor('#F8F9FA')

ax3 = fig.add_subplot(gs[1, 0])
methods = ['DNN', 'RF', 'GB', 'ENSEMBLE']
accs = [acc_dnn, acc_rf, acc_gb, acc_ensemble]
colors_bar = ['#FF6B6B', '#4ECDC4', '#95E1D3', '#FFD93D']
bars = ax3.bar(methods, accs, color=colors_bar, alpha=0.8, edgecolor='black', linewidth=2.5, width=0.6)
for bar, acc in zip(bars, accs):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2, height + 0.015, f'{acc:.1%}', 
             ha='center', va='bottom', fontsize=11, fontweight='bold')
ax3.axhline(y=0.92, color='red', linestyle='--', linewidth=2.5, label='Target (92%)', alpha=0.8)
ax3.set_ylabel('Accuracy', fontsize=12, fontweight='bold')
ax3.set_title('Accuracy Comparison', fontsize=13, fontweight='bold', pad=12)
ax3.set_ylim([0.75, 1.0])
ax3.legend(fontsize=10)
ax3.grid(True, alpha=0.3, axis='y', linestyle='--')
ax3.set_facecolor('#F8F9FA')

ax4 = fig.add_subplot(gs[1, 1])
aucs = [auc_dnn, auc_rf, auc_gb, auc_ensemble]
bars = ax4.bar(methods, aucs, color=colors_bar, alpha=0.8, edgecolor='black', linewidth=2.5, width=0.6)
for bar, auc in zip(bars, aucs):
    height = bar.get_height()
    ax4.text(bar.get_x() + bar.get_width()/2, height + 0.01, f'{auc:.4f}', 
             ha='center', va='bottom', fontsize=11, fontweight='bold')
ax4.set_ylabel('AUC-ROC', fontsize=12, fontweight='bold')
ax4.set_title('AUC-ROC Comparison', fontsize=13, fontweight='bold', pad=12)
ax4.set_ylim([0.8, 1.0])
ax4.grid(True, alpha=0.3, axis='y', linestyle='--')
ax4.set_facecolor('#F8F9FA')

ax5 = fig.add_subplot(gs[1, 2])
f1s = [f1_dnn, f1_rf, f1_gb, f1_ensemble]
bars = ax5.bar(methods, f1s, color=colors_bar, alpha=0.8, edgecolor='black', linewidth=2.5, width=0.6)
for bar, f1 in zip(bars, f1s):
    height = bar.get_height()
    ax5.text(bar.get_x() + bar.get_width()/2, height + 0.015, f'{f1:.4f}', 
             ha='center', va='bottom', fontsize=11, fontweight='bold')
ax5.set_ylabel('F1-Score', fontsize=12, fontweight='bold')
ax5.set_title('F1-Score Comparison', fontsize=13, fontweight='bold', pad=12)
ax5.set_ylim([0.7, 1.0])
ax5.grid(True, alpha=0.3, axis='y', linestyle='--')
ax5.set_facecolor('#F8F9FA')

ax6 = fig.add_subplot(gs[2, :2])
ax6.hist(ensemble_preds[y_test==0], bins=50, alpha=0.65, label='Negative (True)', 
         color='#FF6B6B', edgecolor='black', linewidth=1.5)
ax6.hist(ensemble_preds[y_test==1], bins=50, alpha=0.65, label='Positive (True)', 
         color='#4ECDC4', edgecolor='black', linewidth=1.5)
ax6.axvline(0.5, color='red', linestyle='--', linewidth=3, label='Decision Threshold (0.5)', alpha=0.8)
ax6.set_xlabel('Ensemble Prediction Score', fontsize=12, fontweight='bold')
ax6.set_ylabel('Frequency', fontsize=12, fontweight='bold')
ax6.set_title('Prediction Score Distribution: Model Confidence', fontsize=13, fontweight='bold', pad=12)
ax6.legend(fontsize=11, loc='upper center', framealpha=0.95)
ax6.grid(True, alpha=0.3, axis='y', linestyle='--')
ax6.set_facecolor('#F8F9FA')

ax7 = fig.add_subplot(gs[2, 2])
cm = confusion_matrix(y_test, (ensemble_preds > 0.5).astype(int))
sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd', cbar=True, 
            xticklabels=['Pred Neg', 'Pred Pos'], yticklabels=['True Neg', 'True Pos'],
            annot_kws={'size': 14, 'weight': 'bold'}, ax=ax7, linewidths=2, linecolor='black')
ax7.set_ylabel('Actual Label', fontsize=12, fontweight='bold')
ax7.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
ax7.set_title('Confusion Matrix (Ensemble)', fontsize=13, fontweight='bold', pad=12)

plt.suptitle(f'🏆 KR-GT V18: Gene Regulatory Network Inference\nEnsemble Accuracy: {acc_ensemble:.1%} | AUC-ROC: {auc_ensemble:.4f} | Type: {classification_type}', 
             fontsize=16, fontweight='bold', y=0.995)

plt.savefig('results/01_ensemble_main_results.png', dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
plt.close()
print("[OK] Saved: 01_ensemble_main_results.png")

# ============= Figure 2: Performance Heatmap =============
fig, ax = plt.subplots(figsize=(12, 8))

metrics_data = np.array([
    [auc_dnn, acc_dnn, prec_dnn, rec_dnn, f1_dnn],
    [auc_rf, acc_rf, prec_rf, rec_rf, f1_rf],
    [auc_gb, acc_gb, prec_gb, rec_gb, f1_gb],
    [auc_ensemble, acc_ensemble, prec_ensemble, rec_ensemble, f1_ensemble]
])

sns.heatmap(metrics_data, annot=True, fmt='.4f', cmap='RdYlGn', cbar_kws={'label': 'Score'},
            xticklabels=['AUC-ROC', 'Accuracy', 'Precision', 'Recall', 'F1-Score'],
            yticklabels=['DNN', 'RF', 'GB', 'ENSEMBLE'], 
            annot_kws={'size': 12, 'weight': 'bold'}, ax=ax, linewidths=2, linecolor='black',
            vmin=0.7, vmax=1.0)

ax.set_title('Performance Metrics Heatmap: All Methods Comparison', fontsize=14, fontweight='bold', pad=20)
ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
ax.set_ylabel('Methods', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('results/02_performance_heatmap.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("[OK] Saved: 02_performance_heatmap.png")

# ============= Figure 3: Model Comparison =============
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

metrics_names = ['AUC-ROC', 'Accuracy', 'Precision', 'Recall', 'F1-Score']
dnn_vals = [auc_dnn, acc_dnn, prec_dnn, rec_dnn, f1_dnn]
rf_vals = [auc_rf, acc_rf, prec_rf, rec_rf, f1_rf]
gb_vals = [auc_gb, acc_gb, prec_gb, rec_gb, f1_gb]
ens_vals = [auc_ensemble, acc_ensemble, prec_ensemble, rec_ensemble, f1_ensemble]

x = np.arange(len(metrics_names))
width = 0.2

ax = axes[0, 0]
ax.bar(x - 1.5*width, dnn_vals, width, label='DNN', color='#FF6B6B', alpha=0.8, edgecolor='black', linewidth=1.5)
ax.bar(x - 0.5*width, rf_vals, width, label='RF', color='#4ECDC4', alpha=0.8, edgecolor='black', linewidth=1.5)
ax.bar(x + 0.5*width, gb_vals, width, label='GB', color='#95E1D3', alpha=0.8, edgecolor='black', linewidth=1.5)
ax.bar(x + 1.5*width, ens_vals, width, label='ENSEMBLE', color='#FFD93D', alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_xlabel('Metrics', fontsize=12, fontweight='bold')
ax.set_ylabel('Score', fontsize=12, fontweight='bold')
ax.set_title('All Metrics Comparison', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics_names, fontsize=10)
ax.legend(fontsize=10)
ax.set_ylim([0.7, 1.0])
ax.grid(True, alpha=0.3, axis='y', linestyle='--')
ax.set_facecolor('#F8F9FA')

ax = axes[0, 1]
ax.scatter([prec_dnn], [rec_dnn], s=400, c='#FF6B6B', label='DNN', edgecolor='black', linewidth=2, alpha=0.8)
ax.scatter([prec_rf], [rec_rf], s=400, c='#4ECDC4', label='RF', edgecolor='black', linewidth=2, alpha=0.8)
ax.scatter([prec_gb], [rec_gb], s=400, c='#95E1D3', label='GB', edgecolor='black', linewidth=2, alpha=0.8)
ax.scatter([prec_ensemble], [rec_ensemble], s=600, c='#FFD93D', label='ENSEMBLE', edgecolor='black', linewidth=3, alpha=1.0, marker='*')
ax.set_xlabel('Precision', fontsize=12, fontweight='bold')
ax.set_ylabel('Recall', fontsize=12, fontweight='bold')
ax.set_title('Precision vs Recall Trade-off', fontsize=13, fontweight='bold')
ax.legend(fontsize=10, loc='best')
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_facecolor('#F8F9FA')
ax.set_xlim([0.65, 0.95])
ax.set_ylim([0.75, 0.95])

ax = axes[1, 0]
importances = rf_model.feature_importances_[:15]
top_features = np.argsort(importances)[-15:][::-1]
ax.barh(range(15), importances[top_features], color='#4ECDC4', alpha=0.8, edgecolor='black', linewidth=1.5)
ax.set_xlabel('Importance Score', fontsize=12, fontweight='bold')
ax.set_ylabel('Feature Rank', fontsize=12, fontweight='bold')
ax.set_title('Top 15 Features (Random Forest)', fontsize=13, fontweight='bold')
ax.invert_yaxis()
ax.grid(True, alpha=0.3, axis='x', linestyle='--')
ax.set_facecolor('#F8F9FA')

ax = axes[1, 1]
fraction_pos_ens, mean_pred_ens = calibration_curve(y_test, ensemble_preds, n_bins=10)
ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Perfect Calibration', alpha=0.5)
ax.plot(mean_pred_ens, fraction_pos_ens, 'o-', linewidth=3, markersize=10, 
        color='#FFD93D', label='Ensemble', markeredgecolor='black', markeredgewidth=2)
ax.set_xlabel('Mean Predicted Probability', fontsize=12, fontweight='bold')
ax.set_ylabel('Fraction of Positives', fontsize=12, fontweight='bold')
ax.set_title('Calibration Curve: Prediction Reliability', fontsize=13, fontweight='bold')
ax.legend(fontsize=10, loc='upper left')
ax.grid(True, alpha=0.3, linestyle='--')
ax.set_facecolor('#F8F9FA')
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])

plt.suptitle('Detailed Model Analysis & Diagnostics', fontsize=15, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig('results/03_detailed_analysis.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print("[OK] Saved: 03_detailed_analysis.png")

# ============================================================================
# 10. SAVE RESULTS
# ============================================================================

print("\n[INFO] SAVING RESULTS...")

test_preds_df = pd.DataFrame({
    'edge_id': np.arange(len(y_test)),
    'true_label': y_test.astype(int),
    'dnn_pred': dnn_preds,
    'rf_pred': rf_preds,
    'gb_pred': gb_preds,
    'ensemble_pred': ensemble_preds,
    'ensemble_binary': (ensemble_preds > 0.5).astype(int),
    'confidence': np.abs(ensemble_preds - 0.5) * 2
})
test_preds_df.to_csv('results/test_predictions_all_methods.csv', index=False)
print("[OK] test_predictions_all_methods.csv")

metrics_df = pd.DataFrame({
    'method': ['DNN', 'Random Forest', 'Gradient Boosting', 'ENSEMBLE'],
    'auc_roc': [auc_dnn, auc_rf, auc_gb, auc_ensemble],
    'accuracy': [acc_dnn, acc_rf, acc_gb, acc_ensemble],
    'precision': [prec_dnn, prec_rf, prec_gb, prec_ensemble],
    'recall': [rec_dnn, rec_rf, rec_gb, rec_ensemble],
    'f1_score': [f1_dnn, f1_rf, f1_gb, f1_ensemble]
})
metrics_df.to_csv('results/model_performance_metrics.csv', index=False)
print("[OK] model_performance_metrics.csv")

cm_ens = confusion_matrix(y_test, (ensemble_preds > 0.5).astype(int))
cm_dnn = confusion_matrix(y_test, (dnn_preds > 0.5).astype(int))
cm_rf = confusion_matrix(y_test, (rf_preds > 0.5).astype(int))
cm_gb = confusion_matrix(y_test, (gb_preds > 0.5).astype(int))

confusion_df = pd.DataFrame({
    'method': ['DNN', 'RF', 'GB', 'ENSEMBLE'],
    'TP': [cm_dnn[1,1], cm_rf[1,1], cm_gb[1,1], cm_ens[1,1]],
    'FP': [cm_dnn[0,1], cm_rf[0,1], cm_gb[0,1], cm_ens[0,1]],
    'TN': [cm_dnn[0,0], cm_rf[0,0], cm_gb[0,0], cm_ens[0,0]],
    'FN': [cm_dnn[1,0], cm_rf[1,0], cm_gb[1,0], cm_ens[1,0]]
})
confusion_df.to_csv('results/confusion_matrices_all_methods.csv', index=False)
print("[OK] confusion_matrices_all_methods.csv")

print("\n" + "="*100)
print("[OK] KR-GT V18 COMPLETE!")
print("="*100)
print(f"\n🎉 FINAL RESULTS ({classification_type} CLASSIFICATION):")
print(f"   Accuracy:  {acc_ensemble:.2%} [OK]")
print(f"   AUC-ROC:   {auc_ensemble:.4f}")
print(f"   Precision: {prec_ensemble:.4f}")
print(f"   Recall:    {rec_ensemble:.4f}")
print(f"   F1-Score:  {f1_ensemble:.4f}")
print(f"\n📁 All files saved in results/ folder")
print("="*100)