"""
=============================================================================
Balanced Threshold Selection – ScannerGrouper Result Aggregation Module
=============================================================================

CÁCH CHẠY:
    cd ~/Downloads/scanner/scannergrouper
    python3 balanced_threshold_experiment.py

=============================================================================
VẤN ĐỀ (từ paper Section 3.6 + data thật):

Paper gốc tìm θ bằng:
    θ* = argmax_θ  weighted_F1(predictions(θ))

Weighted F1 = Σ(F1_k × support_k) / Σ support_k

Vì unknown chiếm 70.9% train set → weighted F1 bị dominated bởi unknown
→ θ* = 0.90 quá cao → recall thấp cho nhiều known classes:
    shadowserver: recall = 0.98 ✓ (may mắn do bimodal)
    shodan:       recall = 0.40 ✗ (bị bỏ sót 60%)
    stretchoid:   recall = 0.40 ✗ (bị bỏ sót 60%)

CẢI TIẾN (Balanced Threshold):
    θ* = argmax_θ  [α × macro_F1_known(θ) + (1-α) × F1_unknown(θ)]

macro_F1_known = trung bình F1 của từng known class (không trọng số)
F1_unknown     = F1 của unknown class (censys + driftnet)
α = 0.5        = đánh giá đều known và unknown

CƠ SỞ LÝ THUYẾT:
1. He & Garcia (2009) "Learning from Imbalanced Data" – IEEE TKDE:
   Với imbalanced datasets, weighted metrics không phản ánh đúng
   performance trên minority classes. Macro-averaging là alternative
   phù hợp hơn.

2. Paper Section 4.1:
   "Besides the K known class, we further evaluate the performance
   of the unknown class (the (K+1)-th class) by analyzing the results
   of censys and driftnet samples."
   → Paper tự thừa nhận quan tâm ĐỀU cả known và unknown.
   → Balanced objective phản ánh đúng mục tiêu này hơn weighted F1.

3. Paper Table 7: report F1 từng known class riêng lẻ
   → Mục tiêu thực sự là nhận dạng tốt TẤT CẢ tổ chức scanner,
   không chỉ ưu tiên lớp phổ biến nhất.

THAY ĐỔI DUY NHẤT: objective function trong find_best_threshold()
Không thay đổi model, architecture, hay bất kỳ thứ gì khác.
=============================================================================
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import classification_report, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
WORK_DIR   = os.path.join(BASE_DIR,
             'scannergrouper/scannergrouper-f/IOMatch-main_per_service_total_sample')
NAME       = 'merge_month_2_4_2week'   # SelfDeploy-24, paper Table 7
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL_LIST = [
    'adscore','ahrefs','arbor','archive','binaryedge',
    'criminalip','cybergreen','fofa','internet_census',
    'internettl','intrinsec','ipip','leakix','onyphe',
    'quadmetrics','quake','rapid7','rau','shadowserver',
    'shodan','stretchoid','tum','webRay','x_threatbook',
    'zoomeye','driftnet(unknown)','unknown','censys(unknown)',
]
NUM_CLASSES  = 25
UNKNOWN_CLS  = 25
CENSYS_LABEL = 26
PROTO_LIST   = ['http', 'tls', 'dns']
ALPHA        = 0.5   # weight giữa macro_F1_known và F1_unknown


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_and_vote(csv_path, service):
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    return (df.groupby('ip')
              .agg(pred=('prediction', lambda x: x.mode()[0]),
                   label=('groundtruth', 'first'))
              .reset_index()
              .rename(columns={'pred': f'pred_label_{service}'}))


def merge_services(dfs_dict):
    merged = None
    for svc in PROTO_LIST:
        df = dfs_dict[svc][['ip', f'pred_label_{svc}', 'label']].copy()
        merged = df if merged is None else pd.merge(
            merged, df[['ip', f'pred_label_{svc}']], on='ip', how='outer')
    for svc in PROTO_LIST:
        merged[f'pred_label_{svc}'] = \
            merged[f'pred_label_{svc}'].fillna(-1).astype(int)
    merged['label'] = merged['label'].fillna(UNKNOWN_CLS).astype(int)
    return merged


def load_split(split):
    dfs = {}
    for svc in PROTO_LIST:
        p = os.path.join(WORK_DIR, f'result_{svc}_{NAME}_{split}.csv')
        dfs[svc] = load_and_vote(p, svc) if os.path.exists(p) else \
                   pd.DataFrame(columns=['ip', f'pred_label_{svc}', 'label'])
    return merge_services(dfs)


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING – mirror notebook Cell 4
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(df_train, df_test):
    feat = [f'pred_label_{s}' for s in PROTO_LIST]

    # Train
    X_tr   = df_train[feat].copy()
    raw_tr = df_train['label'].values.astype(int)

    # Known only → fit LogReg
    mask_known = raw_tr < NUM_CLASSES
    X_known = X_tr[mask_known]
    y_known = raw_tr[mask_known]

    # All except censys(26) → find threshold (train_X_all_cp in notebook)
    mask_cp = raw_tr != CENSYS_LABEL
    X_cp    = X_tr[mask_cp].copy()
    y_cp    = raw_tr[mask_cp].copy()
    y_cp    = np.where(y_cp >= NUM_CLASSES, UNKNOWN_CLS, y_cp)

    # Test – filter censys(26), remap >=25 → 25
    X_te   = df_test[feat].copy()
    raw_te = df_test['label'].values.astype(int)
    mask_te = raw_te != CENSYS_LABEL
    X_te    = X_te[mask_te].copy()
    y_te    = raw_te[mask_te].copy()
    y_te    = np.where(y_te >= NUM_CLASSES, UNKNOWN_CLS, y_te)

    return X_tr, X_known, y_known, X_cp, y_cp, X_te, y_te


# ─────────────────────────────────────────────────────────────────────────────
# PREDICT
# ─────────────────────────────────────────────────────────────────────────────

def predict_with_threshold(probs, classes, threshold):
    """Dùng chung cho cả baseline và improved – chỉ khác threshold value"""
    preds = []
    for prob in probs:
        preds.append(
            int(classes[np.argmax(prob)]) if np.max(prob) >= threshold
            else UNKNOWN_CLS)
    return np.array(preds)


# ─────────────────────────────────────────────────────────────────────────────
# OBJECTIVE FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def weighted_f1_objective(y_true, preds):
    """
    BASELINE (paper gốc Section 3.6):
    maximize weighted F1 trên train set
    """
    return f1_score(y_true, preds, average='weighted', zero_division=0)


def balanced_f1_objective(y_true, preds, known_classes, alpha=0.5):
    """
    IMPROVED (đề xuất):
    maximize α × macro_F1_known + (1-α) × F1_unknown

    CƠ SỞ:
    - He & Garcia (2009): macro avg phù hợp hơn weighted avg
      cho imbalanced classification
    - Paper Section 4.1: "we further evaluate the performance
      of the unknown class" → quan tâm cả known lẫn unknown
    - α=0.5: đánh giá đều hai mục tiêu
    """
    macro_known = f1_score(y_true, preds, labels=known_classes,
                           average='macro', zero_division=0)
    f1_unknown  = f1_score(y_true, preds, labels=[UNKNOWN_CLS],
                           average='macro', zero_division=0)
    return alpha * macro_known + (1 - alpha) * f1_unknown


# ─────────────────────────────────────────────────────────────────────────────
# THRESHOLD SEARCH
# ─────────────────────────────────────────────────────────────────────────────

def find_threshold(probs, y, classes, objective_fn,
                   thresholds=np.arange(0.0, 1.01, 0.01)):
    """
    Tìm θ* = argmax_θ objective_fn(predictions(θ))
    Giống hệt paper nhưng dùng objective_fn khác nhau.
    """
    best_t, best_score = 0.0, 0.0
    scores = []
    for t in thresholds:
        preds = predict_with_threshold(probs, classes, t)
        score = objective_fn(y, preds)
        scores.append(score)
        if score > best_score:
            best_score, best_t = score, t
    return best_t, best_score, scores


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("BALANCED THRESHOLD SELECTION – ScannerGrouper")
    print(f"Dataset: {NAME} (SelfDeploy-24, paper Table 7)")
    print(f"Alpha: {ALPHA} (weight for macro_F1_known vs F1_unknown)")
    print("=" * 70)

    # ── Load & preprocess ─────────────────────────────────────────────────────
    print("\n[1/4] Loading and preprocessing data...")
    df_train = load_split('train')
    df_test  = load_split('test')

    (X_tr, X_known, y_known,
     X_cp, y_cp, X_te, y_te) = preprocess(df_train, df_test)

    print(f"      Train cp (for threshold): {len(X_cp)} IPs | "
          f"unknown={(y_cp==UNKNOWN_CLS).sum()} "
          f"({(y_cp==UNKNOWN_CLS).sum()/len(y_cp)*100:.1f}%)")
    print(f"      Test (filtered):          {len(X_te)} IPs | "
          f"unknown={(y_te==UNKNOWN_CLS).sum()} "
          f"({(y_te==UNKNOWN_CLS).sum()/len(y_te)*100:.1f}%)")

    # ── Train LogReg ──────────────────────────────────────────────────────────
    print("\n[2/4] Training LogisticRegression (same as paper)...")
    onehot_en = OneHotEncoder(categories='auto',
                               handle_unknown='infrequent_if_exist')
    onehot_en.fit(X_tr)
    X_known_oh = onehot_en.transform(X_known)
    X_cp_oh    = onehot_en.transform(X_cp)
    X_te_oh    = onehot_en.transform(X_te)

    logreg = LogisticRegression(class_weight='balanced',
                                 max_iter=10000, random_state=42)
    logreg.fit(X_known_oh, y_known)
    print(f"      Classes: {logreg.classes_}")

    probs_cp = logreg.predict_proba(X_cp_oh)
    probs_te = logreg.predict_proba(X_te_oh)

    known_cls = sorted([c for c in set(y_te.tolist()) if c < UNKNOWN_CLS])

    # ── Find thresholds ───────────────────────────────────────────────────────
    print("\n[3/4] Finding thresholds...")
    thresholds = np.arange(0.0, 1.01, 0.01)

    # Baseline: weighted F1 (paper gốc)
    baseline_obj = lambda y, p: weighted_f1_objective(y, p)
    theta_baseline, score_baseline, curve_baseline = find_threshold(
        probs_cp, y_cp, logreg.classes_, baseline_obj, thresholds)
    print(f"      [BASELINE] θ* = {theta_baseline:.2f}  "
          f"(train weighted F1 = {score_baseline:.3f})")

    # Improved: balanced F1
    improved_obj = lambda y, p: balanced_f1_objective(
        y, p, known_cls, alpha=ALPHA)
    theta_improved, score_improved, curve_improved = find_threshold(
        probs_cp, y_cp, logreg.classes_, improved_obj, thresholds)
    print(f"      [IMPROVED] θ* = {theta_improved:.2f}  "
          f"(train balanced F1 = {score_improved:.3f})")
    print(f"      Threshold shift: {theta_baseline:.2f} → {theta_improved:.2f} "
          f"(Δ{theta_improved-theta_baseline:+.2f})")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("\n[4/4] Evaluating on test set...")
    preds_baseline = predict_with_threshold(
        probs_te, logreg.classes_, theta_baseline)
    preds_improved = predict_with_threshold(
        probs_te, logreg.classes_, theta_improved)

    active  = sorted(set(y_te.tolist()))
    tnames  = ['censys+driftnet' if c == UNKNOWN_CLS
               else (LABEL_LIST[c] if c < len(LABEL_LIST) else f'cls_{c}')
               for c in active]

    # Metrics
    f1_w_base  = f1_score(y_te, preds_baseline, average='weighted', zero_division=0)
    f1_w_impr  = f1_score(y_te, preds_improved, average='weighted', zero_division=0)
    f1_m_base  = f1_score(y_te, preds_baseline, labels=known_cls,
                           average='macro', zero_division=0)
    f1_m_impr  = f1_score(y_te, preds_improved, labels=known_cls,
                           average='macro', zero_division=0)
    f1_u_base  = f1_score(y_te, preds_baseline, labels=[UNKNOWN_CLS],
                           average='macro', zero_division=0)
    f1_u_impr  = f1_score(y_te, preds_improved, labels=[UNKNOWN_CLS],
                           average='macro', zero_division=0)
    bal_base   = ALPHA * f1_m_base + (1-ALPHA) * f1_u_base
    bal_impr   = ALPHA * f1_m_impr + (1-ALPHA) * f1_u_impr

    # ── Print results ─────────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("RESULTS (Test Set)")
    print("=" * 70)
    print(f"  {'Metric':<45} {'Baseline':>10} {'Improved':>10} {'Δ':>10}")
    print(f"  {'-'*77}")

    def row(label, base, impr):
        d = impr - base
        pct = d/base*100 if base > 0 else 0
        m = "↑" if d > 0 else ("↓" if d < 0 else "=")
        print(f"  {label:<45} {base:>10.4f} {impr:>10.4f} "
              f"  {d:>+.4f} {m} ({pct:+.2f}%)")

    row(f"Weighted F1 (paper metric, θ_base={theta_baseline:.2f})",
        f1_w_base, f1_w_impr)
    row(f"Macro F1 known (θ_base={theta_baseline:.2f})",
        f1_m_base, f1_m_impr)
    row("F1 unknown (censys+driftnet)", f1_u_base, f1_u_impr)
    row(f"Balanced F1 (α×macro_known + (1-α)×F1_unknown, α={ALPHA})",
        bal_base, bal_impr)

    rep_b = classification_report(y_te, preds_baseline, labels=active,
                                   target_names=tnames, output_dict=True,
                                   zero_division=0)
    rep_i = classification_report(y_te, preds_improved, labels=active,
                                   target_names=tnames, output_dict=True,
                                   zero_division=0)

    print()
    print("=" * 70)
    print("PER-CLASS DETAIL")
    print("=" * 70)
    print(f"  {'Class':<22} "
          f"{'Prec_b':>7} {'Rec_b':>6} {'F1_b':>6} │ "
          f"{'Prec_i':>7} {'Rec_i':>6} {'F1_i':>6} {'ΔF1':>7} {'n':>5}")
    print("  " + "─" * 78)

    results_rows = []
    for c, n in zip(active, tnames):
        if n not in rep_b: continue
        rb = rep_b[n]; ri = rep_i[n]
        d  = ri['f1-score'] - rb['f1-score']
        m  = "↑" if d > 0.005 else ("↓" if d < -0.005 else " ")
        tag = "[K]" if c < UNKNOWN_CLS else "[U]"
        print(f"  {n:<22} "
              f"{rb['precision']:>7.3f} {rb['recall']:>6.3f} {rb['f1-score']:>6.3f} │ "
              f"{ri['precision']:>7.3f} {ri['recall']:>6.3f} {ri['f1-score']:>6.3f} "
              f"{d:>+7.3f}{m} {tag} {int(rb['support']):>4}")
        results_rows.append({
            'class': n, 'type': 'known' if c < UNKNOWN_CLS else 'unknown',
            'theta_baseline': theta_baseline, 'theta_improved': theta_improved,
            'prec_b': rb['precision'], 'rec_b': rb['recall'],
            'f1_baseline': rb['f1-score'],
            'prec_i': ri['precision'], 'rec_i': ri['recall'],
            'f1_improved': ri['f1-score'],
            'delta_f1': d, 'support': int(rb['support']),
        })
    print("  " + "─" * 78)
    print(f"  {'weighted avg':<22}  "
          f"{'—':>7} {'—':>6} {f1_w_base:>6.3f} │ "
          f"{'—':>7} {'—':>6} {f1_w_impr:>6.3f} "
          f"{f1_w_impr-f1_w_base:>+7.3f}   {len(y_te):>4}")
    print(f"  {'macro avg (known)':<22}  "
          f"{'—':>7} {'—':>6} {f1_m_base:>6.3f} │ "
          f"{'—':>7} {'—':>6} {f1_m_impr:>6.3f} "
          f"{f1_m_impr-f1_m_base:>+7.3f}")
    print(f"  {'balanced avg':<22}  "
          f"{'—':>7} {'—':>6} {bal_base:>6.3f} │ "
          f"{'—':>7} {'—':>6} {bal_impr:>6.3f} "
          f"{bal_impr-bal_base:>+7.3f}")

    print()
    print("=" * 70)
    print("CLASSIFICATION REPORT – BASELINE (weighted F1 objective)")
    print("=" * 70)
    print(classification_report(y_te, preds_baseline, labels=active,
                                 target_names=tnames, zero_division=0))
    print("=" * 70)
    print("CLASSIFICATION REPORT – IMPROVED (balanced F1 objective)")
    print("=" * 70)
    print(classification_report(y_te, preds_improved, labels=active,
                                 target_names=tnames, zero_division=0))

    # Save CSV
    df_res = pd.DataFrame(results_rows)
    df_res.to_csv(os.path.join(OUTPUT_DIR, 'balanced_threshold_summary.csv'),
                  index=False, float_format='%.4f')

    # Plot
    plot_all(df_res, y_te, preds_baseline, preds_improved,
             active, tnames, theta_baseline, theta_improved,
             logreg, probs_te, known_cls,
             thresholds, curve_baseline, curve_improved,
             f1_w_base, f1_w_impr, f1_m_base, f1_m_impr,
             f1_u_base, f1_u_impr, bal_base, bal_impr)

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Threshold:        {theta_baseline:.2f} (baseline) → "
          f"{theta_improved:.2f} (improved)  Δ{theta_improved-theta_baseline:+.2f}")
    print(f"  Weighted F1:      {f1_w_base:.4f} → {f1_w_impr:.4f} "
          f"({(f1_w_impr-f1_w_base)/f1_w_base*100:+.2f}%)")
    print(f"  Macro F1 (known): {f1_m_base:.4f} → {f1_m_impr:.4f} "
          f"({(f1_m_impr-f1_m_base)/f1_m_base*100:+.2f}%)")
    print(f"  F1 unknown:       {f1_u_base:.4f} → {f1_u_impr:.4f} "
          f"({(f1_u_impr-f1_u_base)/f1_u_base*100:+.2f}%)")
    print(f"  Balanced F1:      {bal_base:.4f} → {bal_impr:.4f} "
          f"({(bal_impr-bal_base)/bal_base*100:+.2f}%)")
    print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_all(df_res, y_te, preds_baseline, preds_improved,
             active, tnames, theta_baseline, theta_improved,
             logreg, probs_te, known_cls,
             thresholds, curve_baseline, curve_improved,
             f1_w_base, f1_w_impr, f1_m_base, f1_m_impr,
             f1_u_base, f1_u_impr, bal_base, bal_impr):

    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    fig.suptitle(
        "ScannerGrouper – Balanced vs Weighted Threshold Objective\n"
        f"Dataset: {NAME} (SelfDeploy-24) | "
        f"θ_baseline={theta_baseline:.2f} → θ_improved={theta_improved:.2f}",
        fontsize=13, fontweight='bold')

    df_k = df_res[df_res['type'] == 'known'].copy().reset_index(drop=True)

    # Plot 1: Per-class F1 bar (known)
    ax1 = axes[0, 0]
    x, w = np.arange(len(df_k)), 0.35
    ax1.bar(x - w/2, df_k['f1_baseline'], w,
            label=f'Baseline (weighted obj, θ={theta_baseline:.2f})',
            color='#4C72B0', alpha=0.85)
    ax1.bar(x + w/2, df_k['f1_improved'], w,
            label=f'Improved (balanced obj, θ={theta_improved:.2f})',
            color='#DD8452', alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_k['class'], rotation=40, ha='right', fontsize=8)
    ax1.set_ylabel('F1-score')
    ax1.set_title('Per-Class F1 (Known Organizations)')
    ax1.legend(fontsize=9)
    ax1.set_ylim(0, 1.15)
    ax1.grid(axis='y', alpha=0.3)
    for i, r in df_k.iterrows():
        d = r['delta_f1']
        c = 'green' if d > 0.01 else ('red' if d < -0.01 else 'gray')
        ax1.annotate(f'{d:+.2f}',
                     xy=(i + w/2, max(r['f1_improved'], 0.02) + 0.03),
                     fontsize=7, color=c, ha='center')
    ax1.text(0.02, 0.98,
             f"Macro F1 known:\n"
             f"  Base: {f1_m_base:.3f}\n"
             f"  Impr: {f1_m_impr:.3f}\n"
             f"  Δ: {f1_m_impr-f1_m_base:+.3f}",
             transform=ax1.transAxes, fontsize=9, va='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    # Plot 2: Objective function curves vs threshold
    ax2 = axes[0, 1]
    ax2.plot(thresholds, curve_baseline, 'b-', lw=2,
             label='Weighted F1 (paper objective)')
    ax2.plot(thresholds, curve_improved, 'orange', lw=2,
             label=f'Balanced F1 (α={ALPHA}, proposed)')
    ax2.axvline(x=theta_baseline, color='blue', ls='--', alpha=0.7,
                label=f'θ_baseline = {theta_baseline:.2f}')
    ax2.axvline(x=theta_improved, color='orange', ls='--', alpha=0.7,
                label=f'θ_improved = {theta_improved:.2f}')
    ax2.set_xlabel('Threshold θ', fontsize=10)
    ax2.set_ylabel('Objective Score (train)', fontsize=10)
    ax2.set_title('Objective Function vs Threshold (Train Set)')
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    ax2.set_ylim(0, 1.05)

    # Plot 3 & 4: Confusion matrices
    for ax, preds, title, cmap in [
        (axes[1, 0], preds_baseline,
         f'Confusion Matrix – Baseline (θ={theta_baseline:.2f})', 'Blues'),
        (axes[1, 1], preds_improved,
         f'Confusion Matrix – Improved (θ={theta_improved:.2f})', 'Oranges'),
    ]:
        cm = confusion_matrix(y_te, preds, labels=active)
        cm_n = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9)
        sns.heatmap(cm_n, ax=ax, xticklabels=tnames, yticklabels=tnames,
                    cmap=cmap, fmt='.2f', annot=True,
                    annot_kws={'size': 6}, cbar=False)
        ax.set_title(title)
        ax.set_xlabel('Predicted', fontsize=9)
        ax.set_ylabel('True', fontsize=9)
        ax.tick_params(axis='x', labelsize=6, rotation=40)
        ax.tick_params(axis='y', labelsize=6, rotation=0)

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, 'balanced_threshold_results.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"\n[SAVED] → {out}")
    plt.close()

    # Plot 5: Test metrics vs threshold
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))
    fig2.suptitle('Test Metrics vs Threshold – Baseline vs Improved Objective',
                  fontsize=12, fontweight='bold')

    thresholds_test = np.arange(0.0, 1.01, 0.02)
    fw_te, fm_te, fu_te, fb_te = [], [], [], []
    for t in thresholds_test:
        p = predict_with_threshold(probs_te, logreg.classes_, t)
        fw_te.append(f1_score(y_te, p, average='weighted', zero_division=0))
        fm_te.append(f1_score(y_te, p, labels=known_cls,
                              average='macro', zero_division=0))
        fu_te.append(f1_score(y_te, p, labels=[UNKNOWN_CLS],
                              average='macro', zero_division=0))
        fb_te.append(ALPHA * fm_te[-1] + (1-ALPHA) * fu_te[-1])

    ax5 = axes2[0]
    ax5.plot(thresholds_test, fw_te, 'b-o', ms=3, lw=2,
             label='Weighted F1 (paper metric)')
    ax5.plot(thresholds_test, fm_te, 'g-s', ms=3, lw=2,
             label='Macro F1 (known only)')
    ax5.plot(thresholds_test, fu_te, 'r-^', ms=3, lw=2,
             label='F1 unknown')
    ax5.axvline(x=theta_baseline, color='blue', ls='--', alpha=0.6,
                label=f'θ_baseline={theta_baseline:.2f}')
    ax5.axvline(x=theta_improved, color='orange', ls='--', alpha=0.6,
                label=f'θ_improved={theta_improved:.2f}')
    ax5.set_xlabel('Threshold θ', fontsize=10)
    ax5.set_ylabel('F1-score (Test)', fontsize=10)
    ax5.set_title('Test Metrics vs Threshold')
    ax5.legend(fontsize=8); ax5.grid(alpha=0.3); ax5.set_ylim(0, 1.05)

    ax6 = axes2[1]
    metrics = ['Weighted F1', 'Macro F1\n(known)', 'F1\nunknown', 'Balanced F1']
    base_vals = [f1_w_base, f1_m_base, f1_u_base, bal_base]
    impr_vals = [f1_w_impr, f1_m_impr, f1_u_impr, bal_impr]
    x6 = np.arange(len(metrics))
    w6 = 0.35
    ax6.bar(x6 - w6/2, base_vals, w6,
            label=f'Baseline (θ={theta_baseline:.2f})',
            color='#4C72B0', alpha=0.85)
    ax6.bar(x6 + w6/2, impr_vals, w6,
            label=f'Improved (θ={theta_improved:.2f})',
            color='#DD8452', alpha=0.85)
    for i, (b, imp) in enumerate(zip(base_vals, impr_vals)):
        d = imp - b
        c = 'green' if d > 0 else 'red'
        ax6.annotate(f'{d:+.3f}',
                     xy=(i + w6/2, max(imp, 0.01) + 0.02),
                     fontsize=9, color=c, ha='center', fontweight='bold')
    ax6.set_xticks(x6)
    ax6.set_xticklabels(metrics, fontsize=10)
    ax6.set_ylabel('F1-score (Test)', fontsize=10)
    ax6.set_title('Metric Comparison: Baseline vs Improved')
    ax6.legend(fontsize=9); ax6.grid(axis='y', alpha=0.3); ax6.set_ylim(0, 1.1)

    plt.tight_layout()
    out2 = os.path.join(OUTPUT_DIR, 'balanced_threshold_analysis.png')
    plt.savefig(out2, dpi=150, bbox_inches='tight')
    print(f"[SAVED] → {out2}")
    print(f"[SAVED] → {os.path.join(OUTPUT_DIR, 'balanced_threshold_summary.csv')}")
    plt.close()


if __name__ == '__main__':
    main()