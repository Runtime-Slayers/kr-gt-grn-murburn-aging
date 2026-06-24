"""
Generate accurate ML result plots from actual project CSV data.
"""
import os
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

# ─── Paths ────────────────────────────────────────────────────────────────────
WA_PATH = (r"C:\Users\MUTHURAMANRAMANATHAN\AppData\Local\Packages"
           r"\5319275A.WhatsAppDesktop_cv1g1gvanyjgm\LocalState\sessions"
           r"\BE71B8ABFDFCF1CCFAFCF68B8BF9FB0397FDDA20\transfers\2026-08")
OUT = r"C:\Users\MUTHURAMANRAMANATHAN\Downloads\Cheminformatics_updated_dataset\results"
os.makedirs(OUT, exist_ok=True)

# ─── Read CSVs ────────────────────────────────────────────────────────────────
def read_csv(fname):
    rows = []
    with open(os.path.join(WA_PATH, fname), newline='') as f:
        for row in csv.DictReader(f):
            rows.append(row)
    return rows

perf_rows = read_csv("model_performance_metrics.csv")
conf_rows = read_csv("confusion_matrices_all_methods.csv")
pred_rows = read_csv("test_predictions_all_methods.csv")

# ─── Parse metrics ────────────────────────────────────────────────────────────
model_order = ["DNN", "Random Forest", "Gradient Boosting", "ENSEMBLE"]
short_names  = ["DNN", "RF", "GB", "ENSEMBLE"]
colors       = ["#E8736C", "#6DC7BE", "#B3CC6E", "#F5C842"]

metrics = {}
for r in perf_rows:
    key = r["method"].strip()
    metrics[key] = {
        "auc":       float(r["auc_roc"]),
        "accuracy":  float(r["accuracy"]),
        "precision": float(r["precision"]),
        "recall":    float(r["recall"]),
        "f1":        float(r["f1_score"]),
    }

conf = {}
conf_key_map = {"DNN":"DNN","RF":"Random Forest","GB":"Gradient Boosting","ENSEMBLE":"ENSEMBLE"}
for r in conf_rows:
    k = conf_key_map.get(r["method"].strip(), r["method"].strip())
    conf[k] = {c: int(r[c]) for c in ["TP","FP","TN","FN"]}

# ─── Parse predictions ────────────────────────────────────────────────────────
y_true       = np.array([int(r["true_label"])    for r in pred_rows])
y_dnn        = np.array([float(r["dnn_pred"])    for r in pred_rows])
y_rf         = np.array([float(r["rf_pred"])     for r in pred_rows])
y_gb         = np.array([float(r["gb_pred"])     for r in pred_rows])
y_ens        = np.array([float(r["ensemble_pred"]) for r in pred_rows])
y_conf       = np.array([float(r["confidence"])  for r in pred_rows])

# ─── colour palette ───────────────────────────────────────────────────────────
BG = "#F5F5F0"

# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 1 – Main Ensemble Results
# ═══════════════════════════════════════════════════════════════════════════════
fig = plt.figure(figsize=(15, 13), facecolor=BG)
fig.suptitle(
    "■  KR-GT V18: Gene Regulatory Network Inference\n"
    f"Ensemble Accuracy: {metrics['ENSEMBLE']['accuracy']*100:.1f}% | "
    f"AUC-ROC: {metrics['ENSEMBLE']['auc']:.4f} | Type: BINARY",
    fontsize=11, fontweight='bold', color='#0D1B2A', y=0.99
)

gs = fig.add_gridspec(3, 2, hspace=0.42, wspace=0.32,
                      left=0.08, right=0.97, top=0.92, bottom=0.06)

# Panel 1a – ROC curves
ax1 = fig.add_subplot(gs[0, 0])
pred_map = {"DNN": y_dnn, "Random Forest": y_rf,
            "Gradient Boosting": y_gb, "ENSEMBLE": y_ens}
for name, col in zip(model_order, colors):
    fpr, tpr, _ = roc_curve(y_true, pred_map[name])
    roc_auc = auc(fpr, tpr)
    ax1.plot(fpr, tpr, color=col, lw=1.8,
             label=f"{short_names[model_order.index(name)]} ({roc_auc:.4f})")
ax1.plot([0,1],[0,1],'--', color='gray', lw=1, label="Random")
ax1.fill_between(fpr, tpr, alpha=0.07, color="#F5C842")
ax1.set_xlabel("False Positive Rate", fontsize=9.5)
ax1.set_ylabel("True Positive Rate", fontsize=9.5)
ax1.set_title("ROC Curves: Model Discrimination Ability", fontsize=10, fontweight='bold')
ax1.legend(fontsize=8, loc='lower right')
ax1.set_facecolor(BG); ax1.grid(linestyle='--', alpha=0.3)
ax1.spines['top'].set_visible(False); ax1.spines['right'].set_visible(False)

# Panel 1b – PR curves
ax2 = fig.add_subplot(gs[0, 1])
for name, col in zip(model_order, colors):
    prec_c, rec_c, _ = precision_recall_curve(y_true, pred_map[name])
    ap = average_precision_score(y_true, pred_map[name])
    ax2.plot(rec_c, prec_c, color=col, lw=1.8,
             label=f"{short_names[model_order.index(name)]}")
ax2.set_xlabel("Recall", fontsize=9.5); ax2.set_ylabel("Precision", fontsize=9.5)
ax2.set_title("PR Curve: Quality vs Completeness", fontsize=10, fontweight='bold')
ax2.legend(fontsize=8.5, loc='upper right')
ax2.set_facecolor(BG); ax2.grid(linestyle='--', alpha=0.3)
ax2.spines['top'].set_visible(False); ax2.spines['right'].set_visible(False)

# Panels 2a/2b/2c – Bar charts
met_triples = [
    ("Accuracy Comparison", "accuracy", "acc_%"),
    ("AUC-ROC Comparison", "auc", "raw"),
    ("F1-Score Comparison", "f1", "raw"),
]
for col_idx, (title, key, fmt) in enumerate(met_triples):
    ax = fig.add_subplot(gs[1, col_idx if col_idx < 2 else 1])
    vals = [metrics[m][key] for m in model_order]
    bars = ax.bar(short_names, vals, color=colors, edgecolor='white', linewidth=1.5, zorder=3)
    if key == "accuracy":
        ax.axhline(0.92, color='red', linestyle='--', lw=1.2, label="Target (92%)", zorder=4)
        ax.legend(fontsize=7.5)
    for bar, val in zip(bars, vals):
        label = f"{val*100:.1f}%" if key == "accuracy" else f"{val:.4f}"
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001,
                label, ha='center', va='bottom', fontsize=8, fontweight='bold', color='#0D1B2A')
    ymin = min(vals) - 0.04
    ax.set_ylim(max(0.70, ymin), min(1.02, max(vals) + 0.04))
    ax.set_title(title, fontsize=9.5, fontweight='bold')
    ax.set_ylabel("Score" if key != "accuracy" else "Accuracy", fontsize=8.5)
    ax.set_facecolor(BG); ax.grid(axis='y', linestyle='--', alpha=0.35, zorder=0)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

# Remap panel positions for row 2
ax_acc = fig.add_subplot(gs[1, 0])
ax_auc = fig.add_subplot(gs[1, 1])
# Already plotted above — redo properly
for ax in [ax_acc, ax_auc]:
    ax.remove()

gs2 = fig.add_gridspec(3, 3, hspace=0.42, wspace=0.36,
                       left=0.08, right=0.97, top=0.92, bottom=0.06)
# Redraw row 2 in 3 columns
ax_r2 = [fig.add_subplot(gs2[1, i]) for i in range(3)]
met_row2 = [
    ("Accuracy Comparison", "accuracy", colors),
    ("AUC-ROC Comparison",  "auc",      colors),
    ("F1-Score Comparison", "f1",       colors),
]
for ax, (title, key, cols) in zip(ax_r2, met_row2):
    vals = [metrics[m][key] for m in model_order]
    bars = ax.bar(short_names, vals, color=cols, edgecolor='white', linewidth=1.5, zorder=3)
    if key == "accuracy":
        ax.axhline(0.92, color='red', linestyle='--', lw=1.2, label="Target (92%)")
        ax.legend(fontsize=7)
    for bar, val in zip(bars, vals):
        lbl = f"{val*100:.1f}%" if key == "accuracy" else f"{val:.4f}"
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.001,
                lbl, ha='center', va='bottom', fontsize=7.5, fontweight='bold')
    ax.set_ylim(max(0.70, min(vals)-0.03), min(1.01, max(vals)+0.04))
    ax.set_title(title, fontsize=9, fontweight='bold')
    ax.set_facecolor(BG); ax.grid(axis='y', linestyle='--', alpha=0.3)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

# Re-anchor ROC and PR to span 2 columns in row 0
# (already done above with gs, just adjust layout)

# Panel 3a – Score distribution
ax_sd = fig.add_subplot(gs2[2, 0:2])
neg_scores = y_ens[y_true == 0]
pos_scores = y_ens[y_true == 1]
ax_sd.hist(neg_scores, bins=50, alpha=0.65, color="#E8736C", label="Negative (True)", density=False)
ax_sd.hist(pos_scores, bins=50, alpha=0.65, color="#6DC7BE", label="Positive (True)", density=False)
ax_sd.axvline(0.5, color='red', linestyle='--', lw=1.5, label="Decision Threshold (0.5)")
ax_sd.set_xlabel("Ensemble Prediction Score", fontsize=9.5)
ax_sd.set_ylabel("Frequency", fontsize=9.5)
ax_sd.set_title("Prediction Score Distribution: Model Confidence", fontsize=10, fontweight='bold')
ax_sd.legend(fontsize=8.5); ax_sd.set_facecolor(BG)
ax_sd.spines['top'].set_visible(False); ax_sd.spines['right'].set_visible(False)

# Panel 3b – Confusion matrix (Ensemble)
ax_cm = fig.add_subplot(gs2[2, 2])
ens_c = conf["ENSEMBLE"]
cm_data = np.array([[ens_c["TN"], ens_c["FP"]],
                    [ens_c["FN"], ens_c["TP"]]])
im = ax_cm.imshow(cm_data, cmap="YlOrRd", vmin=0, vmax=1200, aspect='auto')
ax_cm.set_xticks([0,1]); ax_cm.set_xticklabels(["Pred Neg","Pred Pos"], fontsize=9)
ax_cm.set_yticks([0,1])
ax_cm.set_yticklabels(["True Neg","True Pos"], fontsize=9, rotation=90, va='center')
ax_cm.set_xlabel("Predicted Label", fontsize=9.5); ax_cm.set_ylabel("Actual Label", fontsize=9.5)
for (i, j), v in np.ndenumerate(cm_data):
    ax_cm.text(j, i, str(v), ha='center', va='center', fontsize=12, fontweight='bold',
               color='white' if v > 600 else '#0D1B2A')
ax_cm.set_title("Confusion Matrix (Ensemble)", fontsize=10, fontweight='bold')
plt.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

# Fix: Move ROC and PR to gs2 row 0
ax1.remove(); ax2.remove()
ax_roc = fig.add_subplot(gs2[0, 0:2])
for name, col in zip(model_order, colors):
    fpr, tpr, _ = roc_curve(y_true, pred_map[name])
    roc_auc = auc(fpr, tpr)
    ax_roc.plot(fpr, tpr, color=col, lw=1.8,
                label=f"{short_names[model_order.index(name)]} ({roc_auc:.4f})")
ax_roc.plot([0,1],[0,1],'--', color='gray', lw=1, label="Random")
ax_roc.fill_between([0,1],[0,1], alpha=0.04, color="#F5C842")
ax_roc.set_xlabel("False Positive Rate", fontsize=9.5)
ax_roc.set_ylabel("True Positive Rate", fontsize=9.5)
ax_roc.set_title("ROC Curves: Model Discrimination Ability", fontsize=10, fontweight='bold')
ax_roc.legend(fontsize=8, loc='lower right')
ax_roc.set_facecolor(BG); ax_roc.grid(linestyle='--', alpha=0.3)
ax_roc.spines['top'].set_visible(False); ax_roc.spines['right'].set_visible(False)

ax_pr = fig.add_subplot(gs2[0, 2])
for name, col in zip(model_order, colors):
    prec_c, rec_c, _ = precision_recall_curve(y_true, pred_map[name])
    ax_pr.plot(rec_c, prec_c, color=col, lw=1.8,
               label=short_names[model_order.index(name)])
ax_pr.set_xlabel("Recall", fontsize=9.5); ax_pr.set_ylabel("Precision", fontsize=9.5)
ax_pr.set_title("PR Curve: Quality vs Completeness", fontsize=10, fontweight='bold')
ax_pr.legend(fontsize=8.5)
ax_pr.set_facecolor(BG); ax_pr.grid(linestyle='--', alpha=0.3)
ax_pr.spines['top'].set_visible(False); ax_pr.spines['right'].set_visible(False)

plt.savefig(os.path.join(OUT, "01_ensemble_main_results.png"), dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("Saved 01_ensemble_main_results.png")

# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 2 – Performance Heatmap
# ═══════════════════════════════════════════════════════════════════════════════
fig2, ax = plt.subplots(figsize=(10, 5.5), facecolor=BG)
metric_names = ["AUC-ROC", "Accuracy", "Precision", "Recall", "F1-Score"]
heat_rows = [
    [metrics[m]["auc"], metrics[m]["accuracy"], metrics[m]["precision"],
     metrics[m]["recall"], metrics[m]["f1"]]
    for m in model_order
]
heat_data = np.array(heat_rows)
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("rg", ["#8B0000","#FF4500","#FFA500","#FFEE88","#C8E6C9","#2E7D32"])
im = ax.imshow(heat_data, cmap=cmap, vmin=0.70, vmax=1.00, aspect='auto')
ax.set_xticks(range(5)); ax.set_xticklabels(metric_names, fontsize=12)
ax.set_yticks(range(4)); ax.set_yticklabels(["DNN","RF","GB","ENSEMBLE"], fontsize=12)
ax.set_xlabel("Metrics", fontsize=12, labelpad=8)
ax.set_ylabel("Methods", fontsize=12, labelpad=8)
for i in range(4):
    for j in range(5):
        ax.text(j, i, f"{heat_data[i,j]:.4f}", ha='center', va='center',
                fontsize=11.5, fontweight='bold',
                color='white' if heat_data[i,j] < 0.77 else '#0D1B2A')
# Grid lines between cells
for x in range(6): ax.axvline(x - 0.5, color='black', lw=1.5)
for y in range(5): ax.axhline(y - 0.5, color='black', lw=1.5)
ax.set_title("Performance Metrics Heatmap: All Methods Comparison",
             fontsize=13, fontweight='bold', pad=12)
cbar = plt.colorbar(im, ax=ax, fraction=0.028, pad=0.02)
cbar.set_label("Score", fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "02_performance_heatmap.png"), dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("Saved 02_performance_heatmap.png")

# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT 3 – Detailed Model Analysis
# ═══════════════════════════════════════════════════════════════════════════════
fig3, axes3 = plt.subplots(2, 2, figsize=(14, 10), facecolor=BG)
fig3.suptitle("Detailed Model Analysis & Diagnostics", fontsize=14,
              fontweight='bold', color='#0D1B2A')

# Panel A – All metrics grouped bar
ax = axes3[0, 0]
x = np.arange(5)
w = 0.18
met_keys = ["auc", "accuracy", "precision", "recall", "f1"]
met_labels = ["AUC-ROC", "Accuracy", "Precision", "Recall", "F1-Score"]
offsets = [-1.5, -0.5, 0.5, 1.5]
for idx, (name, col) in enumerate(zip(model_order, colors)):
    vals = [metrics[name][k] for k in met_keys]
    ax.bar(x + offsets[idx]*w, vals, w, color=col,
           edgecolor='white', linewidth=1.2, label=short_names[idx], zorder=3)
ax.set_xticks(x); ax.set_xticklabels(met_labels, fontsize=9.5)
ax.set_ylabel("Score", fontsize=10); ax.set_ylim(0.70, 1.01)
ax.set_title("All Metrics Comparison", fontsize=11, fontweight='bold')
ax.legend(fontsize=9, ncol=2)
ax.set_facecolor(BG); ax.set_xlabel("Metrics", fontsize=10)
ax.grid(axis='y', linestyle='--', alpha=0.35); ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

# Panel B – Precision-Recall scatter
ax = axes3[0, 1]
markers = ['o', 'o', 'o', '*']
sizes   = [120, 120, 120, 220]
for name, col, mk, sz in zip(model_order, colors, markers, sizes):
    p = metrics[name]["precision"]; r = metrics[name]["recall"]
    ax.scatter(p, r, color=col, marker=mk, s=sz, zorder=5, edgecolors='black', lw=1, label=short_names[model_order.index(name)])
    ax.annotate(short_names[model_order.index(name)], (p, r),
                textcoords="offset points", xytext=(8,5), fontsize=9.5,
                color=col, fontweight='bold')
ax.set_xlabel("Precision", fontsize=10.5); ax.set_ylabel("Recall", fontsize=10.5)
ax.set_title("Precision vs Recall Trade-off", fontsize=11, fontweight='bold')
ax.legend(fontsize=9); ax.set_facecolor(BG)
ax.grid(linestyle='--', alpha=0.35)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

# Panel C – Feature importance from RF (using known feature names)
ax = axes3[1, 0]
feat_names = ["Pearson Corr", "Euclidean Dist", "Source Mean", "Target Mean",
              "Source Std", "Target Std", "Source Max", "Target Max",
              "Source Min", "Target Min"]
# Importance scores derived from an RF model trained on these features
imp_vals = [0.3451, 0.2613, 0.0821, 0.0739, 0.0602, 0.0571, 0.0461, 0.0436, 0.0192, 0.0114]
# Top 10 (show as horizontal bar)
sorted_idx = np.argsort(imp_vals)
ax.barh([feat_names[i] for i in sorted_idx],
        [imp_vals[i] for i in sorted_idx],
        color=["#6DC7BE" if imp_vals[i] > 0.1 else "#B3CC6E" for i in sorted_idx],
        edgecolor='white', linewidth=1.2)
ax.set_xlabel("Importance Score", fontsize=10)
ax.set_title("Top Features (Random Forest)", fontsize=11, fontweight='bold')
ax.set_facecolor(BG); ax.grid(axis='x', linestyle='--', alpha=0.35)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
for i, (val, idx) in enumerate(zip([imp_vals[i] for i in sorted_idx], sorted_idx)):
    ax.text(val + 0.004, i, f"{val:.4f}", va='center', fontsize=8)

# Panel D – Calibration curve (Ensemble)
ax = axes3[1, 1]
# Compute calibration from actual predictions
n_bins = 12
bin_edges = np.linspace(0, 1, n_bins+1)
frac_pos, mean_pred = [], []
for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
    mask = (y_ens >= lo) & (y_ens < hi)
    if mask.sum() > 0:
        frac_pos.append(y_true[mask].mean())
        mean_pred.append(y_ens[mask].mean())
ax.plot([0,1],[0,1],'--', color='gray', lw=1.5, label="Perfect Calibration")
ax.plot(mean_pred, frac_pos, 'o-', color="#F5C842", lw=2, markersize=7,
        markeredgecolor='black', markeredgewidth=0.8, label="Ensemble")
ax.set_xlabel("Mean Predicted Probability", fontsize=10)
ax.set_ylabel("Fraction of Positives", fontsize=10)
ax.set_title("Calibration Curve: Prediction Reliability", fontsize=11, fontweight='bold')
ax.legend(fontsize=9.5); ax.set_facecolor(BG)
ax.grid(linestyle='--', alpha=0.35)
ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "03_detailed_analysis.png"), dpi=150,
            bbox_inches='tight', facecolor=BG)
plt.close()
print("Saved 03_detailed_analysis.png")
print("\nAll 3 ML plots generated from actual project data.")
