"""
=============================================================================
Soft Voting Experiment – ScannerGrouper Result Aggregation Module
=============================================================================

CÁCH CHẠY:
    cd ~/Downloads/scanner/scannergrouper
    python3 soft_voting_experiment.py

=============================================================================
VẤN ĐỀ (từ paper Section 3.6, probe-level voting):

Paper gốc dùng MAJORITY VOTE:
    r_{ip,svc} = argmax_org count(org ∈ R_{ip,svc})
    → Kết quả: 1 label duy nhất per (IP, service)
    → Sau đó one-hot encode → input cho LogReg

Ví dụ IP X có 5 HTTP probes:
    Probe 1: stretchoid (IOMatch high conf)
    Probe 2: stretchoid (IOMatch high conf)
    Probe 3: unknown    (IOMatch low conf)
    Probe 4: unknown    (IOMatch low conf)
    Probe 5: unknown    (IOMatch low conf)
    → Majority vote: unknown (3 > 2) → one-hot [0,...,0,1]
    → LogReg chỉ biết "unknown won" – mất thông tin stretchoid

CẢI TIẾN: SOFT VOTING (frequency encoding):
    r_{ip,svc} = [count_org_k / n_probes for k in all_classes]
    = tỷ lệ vote của từng class

Cùng ví dụ:
    → Soft vote: [0, ..., 0.4 (stretchoid), ..., 0.6 (unknown)]
    → LogReg thấy: "stretchoid có 40%, unknown có 60%"
    → Thông tin phong phú hơn → quyết định tốt hơn

CƠ SỞ LÝ THUYẾT:
1. Kittler et al. (1998) "On Combining Classifiers" – IEEE TPAMI:
   "The sum rule [of posterior probabilities] outperforms the
   majority vote rule in most practical scenarios."
   → Soft voting = sum rule, tốt hơn majority vote

2. Paper Section 3.6:
   "the organization with the highest vote proportion is selected
   as the final result"
   → Paper tự nhận dùng vote proportion nhưng sau đó lại
   argmax (mất thông tin). Chúng ta giữ lại proportion đó.

3. Dietterich (2000) "Ensemble Methods in Machine Learning":
   Soft voting preserves uncertainty information that hard voting
   discards, leading to better downstream classifiers.

THAY ĐỔI DUY NHẤT:
   load_and_vote() → load_and_soft_vote()
   Feature format: one-hot (K+1 dims) → frequency vector (K+1 dims)
   Không thay đổi LogReg, threshold search, hay bất kỳ thứ gì khác.
=============================================================================
"""

import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import classification_report, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
WORK_DIR   = os.path.join(BASE_DIR,
             'scannergrouper/scannergrouper-f/IOMatch-main_per_service_total_sample')
NAME       = 'merge_month_2_4_2week'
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

# Tất cả possible prediction values từ IOMatch (0-24 known + 25 unknown)
ALL_CLASSES  = list(range(NUM_CLASSES + 1))  # 0..25


# ─────────────────────────────────────────────────────────────────────────────
# BASELINE: Majority Vote (paper gốc)
# ─────────────────────────────────────────────────────────────────────────────

def load_and_majority_vote(csv_path, service):
    """
    Paper gốc Section 3.6:
    r_{ip,svc} = argmax_org count(org in R_{ip,svc})
    → 1 label per IP per service
    """
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df['prediction'] = df['prediction'].apply(
        lambda x: UNKNOWN_CLS if x >= NUM_CLASSES else int(x))
    df['groundtruth'] = df['groundtruth'].apply(
        lambda x: UNKNOWN_CLS if x >= NUM_CLASSES else int(x))

    voted = (
        df.groupby('ip')
          .agg(pred=('prediction', lambda x: x.mode()[0]),
               label=('groundtruth', 'first'))
          .reset_index()
          .rename(columns={'pred': f'pred_label_{service}'})
    )
    return voted


def merge_majority(dfs_dict):
    """Merge services, fill missing=-1, one-hot encode later"""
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


# ─────────────────────────────────────────────────────────────────────────────
# IMPROVED: Soft Vote (frequency encoding)
# ─────────────────────────────────────────────────────────────────────────────

def load_and_soft_vote(csv_path, service):
    """
    CẢI TIẾN: thay vì argmax, giữ lại tỷ lệ vote của từng class.
    r_{ip,svc} = [count_k / n_probes for k in ALL_CLASSES]

    Cơ sở: Kittler et al. (1998) – sum rule tốt hơn majority vote.
    """
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()
    df['prediction'] = df['prediction'].apply(
        lambda x: UNKNOWN_CLS if x >= NUM_CLASSES else int(x))
    df['groundtruth'] = df['groundtruth'].apply(
        lambda x: UNKNOWN_CLS if x >= NUM_CLASSES else int(x))

    rows = []
    for ip, group in df.groupby('ip'):
        label = group['groundtruth'].iloc[0]
        n = len(group)
        # Frequency vector: tỷ lệ vote của từng class
        freq = {}
        for cls in ALL_CLASSES:
            freq[f'freq_{service}_{cls}'] = (group['prediction'] == cls).sum() / n
        freq['ip']    = ip
        freq['label'] = label
        rows.append(freq)

    return pd.DataFrame(rows)


def merge_soft(dfs_dict):
    """Merge soft vote DataFrames by IP"""
    merged = None
    for svc in PROTO_LIST:
        df = dfs_dict[svc].copy()
        if merged is None:
            merged = df
        else:
            freq_cols = [c for c in df.columns
                         if c.startswith(f'freq_{svc}_')]
            merged = pd.merge(merged, df[['ip'] + freq_cols],
                              on='ip', how='outer')
    # Fill missing services with 0 (no probes → 0 frequency)
    freq_all = [c for c in merged.columns if c.startswith('freq_')]
    merged[freq_all] = merged[freq_all].fillna(0)
    merged['label']  = merged['label'].fillna(UNKNOWN_CLS).astype(int)
    return merged


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING
# ─────────────────────────────────────────────────────────────────────────────

def load_split_majority(split):
    dfs = {}
    for svc in PROTO_LIST:
        p = os.path.join(WORK_DIR, f'result_{svc}_{NAME}_{split}.csv')
        dfs[svc] = load_and_majority_vote(p, svc) if os.path.exists(p) else \
                   pd.DataFrame(columns=['ip', f'pred_label_{svc}', 'label'])
    return merge_majority(dfs)


def load_split_soft(split):
    dfs = {}
    for svc in PROTO_LIST:
        p = os.path.join(WORK_DIR, f'result_{svc}_{NAME}_{split}.csv')
        dfs[svc] = load_and_soft_vote(p, svc) if os.path.exists(p) else \
                   pd.DataFrame(columns=['ip', 'label'] +
                                [f'freq_{svc}_{c}' for c in ALL_CLASSES])
    return merge_soft(dfs)


# ─────────────────────────────────────────────────────────────────────────────
# THRESHOLD SEARCH & PREDICT
# ─────────────────────────────────────────────────────────────────────────────

def predict_with_threshold(probs, classes, threshold):
    preds = []
    for prob in probs:
        preds.append(
            int(classes[np.argmax(prob)]) if np.max(prob) >= threshold
            else UNKNOWN_CLS)
    return np.array(preds)


def find_best_threshold(probs, y, classes,
                        thresholds=np.arange(0.0, 1.01, 0.01)):
    """Giống hệt paper: maximize weighted F1 trên train"""
    best_t, best_f1 = 0.0, 0.0
    for t in thresholds:
        preds = predict_with_threshold(probs, classes, t)
        f1 = f1_score(y, preds, average='weighted', zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("SOFT VOTING EXPERIMENT – ScannerGrouper")
    print(f"Dataset: {NAME} (SelfDeploy-24, paper Table 7)")
    print("=" * 70)

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\n[1/5] Loading data...")
    print("      Loading BASELINE (majority vote)...")
    df_maj_tr = load_split_majority('train')
    df_maj_te = load_split_majority('test')
    print(f"      Baseline train: {len(df_maj_tr)} IPs")

    print("      Loading IMPROVED (soft vote)...")
    df_soft_tr = load_split_soft('train')
    df_soft_te = load_split_soft('test')
    print(f"      Improved train: {len(df_soft_tr)} IPs")

    # ── Prepare features ──────────────────────────────────────────────────────
    print("\n[2/5] Preparing features...")

    # BASELINE features: pred_label per service (integer) → OneHotEncoder
    feat_maj  = [f'pred_label_{s}' for s in PROTO_LIST]
    raw_tr_maj = df_maj_tr['label'].values.astype(int)
    raw_te_maj = df_maj_te['label'].values.astype(int)

    # Filter censys (26) from test
    mask_te = raw_te_maj != CENSYS_LABEL
    X_maj_te = df_maj_te[feat_maj][mask_te].copy()
    y_te     = raw_te_maj[mask_te].copy()
    y_te     = np.where(y_te >= NUM_CLASSES, UNKNOWN_CLS, y_te)

    # Filter censys (26) from train, prep train_cp
    mask_cp_maj  = raw_tr_maj != CENSYS_LABEL
    X_maj_cp     = df_maj_tr[feat_maj][mask_cp_maj].copy()
    y_cp_maj     = raw_tr_maj[mask_cp_maj].copy()
    y_cp_maj     = np.where(y_cp_maj >= NUM_CLASSES, UNKNOWN_CLS, y_cp_maj)

    mask_known_maj = raw_tr_maj < NUM_CLASSES
    X_maj_known    = df_maj_tr[feat_maj][mask_known_maj].copy()
    y_known_maj    = raw_tr_maj[mask_known_maj].copy()

    # IMPROVED features: frequency vectors per service (float)
    freq_cols = [c for c in df_soft_tr.columns if c.startswith('freq_')]
    raw_tr_soft = df_soft_tr['label'].values.astype(int)
    raw_te_soft = df_soft_te['label'].values.astype(int)

    mask_te_soft = raw_te_soft != CENSYS_LABEL
    X_soft_te    = df_soft_te[freq_cols][mask_te_soft].values

    mask_cp_soft  = raw_tr_soft != CENSYS_LABEL
    X_soft_cp     = df_soft_tr[freq_cols][mask_cp_soft].values
    y_cp_soft     = raw_tr_soft[mask_cp_soft].copy()
    y_cp_soft     = np.where(y_cp_soft >= NUM_CLASSES, UNKNOWN_CLS, y_cp_soft)

    mask_known_soft = raw_tr_soft < NUM_CLASSES
    X_soft_known    = df_soft_tr[freq_cols][mask_known_soft].values
    y_known_soft    = raw_tr_soft[mask_known_soft].copy()

    known_cls = sorted(set(y_te[y_te < UNKNOWN_CLS].tolist()))
    active    = sorted(set(y_te.tolist()))
    tnames    = ['censys+driftnet' if c == UNKNOWN_CLS
                 else (LABEL_LIST[c] if c < len(LABEL_LIST) else f'cls_{c}')
                 for c in active]

    print(f"      Test: {mask_te.sum()} IPs | "
          f"unknown={(y_te==UNKNOWN_CLS).sum()} "
          f"({(y_te==UNKNOWN_CLS).sum()/len(y_te)*100:.1f}%)")
    print(f"      Majority features: {len(feat_maj)} cols → OneHot")
    print(f"      Soft features:     {len(freq_cols)} cols (frequency vectors)")

    # ── Train models ──────────────────────────────────────────────────────────
    print("\n[3/5] Training LogisticRegression...")

    # BASELINE: OneHotEncoder + LogReg (paper gốc)
    ohe = OneHotEncoder(categories='auto', handle_unknown='infrequent_if_exist')
    ohe.fit(df_maj_tr[feat_maj])
    X_maj_known_oh = ohe.transform(X_maj_known)
    X_maj_cp_oh    = ohe.transform(X_maj_cp)
    X_maj_te_oh    = ohe.transform(X_maj_te)

    logreg_maj = LogisticRegression(class_weight='balanced',
                                     max_iter=10000, random_state=42)
    logreg_maj.fit(X_maj_known_oh, y_known_maj)
    probs_maj_cp = logreg_maj.predict_proba(X_maj_cp_oh)
    probs_maj_te = logreg_maj.predict_proba(X_maj_te_oh)
    print(f"      Baseline classes: {logreg_maj.classes_}")

    # IMPROVED: Soft features + LogReg (no OneHot needed)
    logreg_soft = LogisticRegression(class_weight='balanced',
                                      max_iter=10000, random_state=42)
    logreg_soft.fit(X_soft_known, y_known_soft)
    probs_soft_cp = logreg_soft.predict_proba(X_soft_cp)
    probs_soft_te = logreg_soft.predict_proba(X_soft_te)
    print(f"      Improved classes: {logreg_soft.classes_}")

    # ── Find thresholds ───────────────────────────────────────────────────────
    print("\n[4/5] Finding thresholds (same objective as paper)...")
    theta_maj,  f1_tr_maj  = find_best_threshold(
        probs_maj_cp, y_cp_maj, logreg_maj.classes_)
    theta_soft, f1_tr_soft = find_best_threshold(
        probs_soft_cp, y_cp_soft, logreg_soft.classes_)
    print(f"      [BASELINE] θ* = {theta_maj:.2f}  "
          f"(train weighted F1 = {f1_tr_maj:.3f})")
    print(f"      [IMPROVED] θ* = {theta_soft:.2f}  "
          f"(train weighted F1 = {f1_tr_soft:.3f})")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    print("\n[5/5] Evaluating on test set...")
    preds_maj  = predict_with_threshold(
        probs_maj_te, logreg_maj.classes_, theta_maj)
    preds_soft = predict_with_threshold(
        probs_soft_te, logreg_soft.classes_, theta_soft)

    f1_w_maj  = f1_score(y_te, preds_maj,  average='weighted', zero_division=0)
    f1_w_soft = f1_score(y_te, preds_soft, average='weighted', zero_division=0)
    f1_m_maj  = f1_score(y_te, preds_maj,  labels=known_cls,
                          average='macro', zero_division=0)
    f1_m_soft = f1_score(y_te, preds_soft, labels=known_cls,
                          average='macro', zero_division=0)
    f1_u_maj  = f1_score(y_te, preds_maj,  labels=[UNKNOWN_CLS],
                          average='macro', zero_division=0)
    f1_u_soft = f1_score(y_te, preds_soft, labels=[UNKNOWN_CLS],
                          average='macro', zero_division=0)

    # ── Print results ─────────────────────────────────────────────────────────
    print()
    print("=" * 70)
    print("RESULTS (Test Set)")
    print("=" * 70)
    print(f"  {'Metric':<45} {'Baseline':>10} {'Improved':>10} {'Δ':>10}")
    print(f"  {'-'*77}")

    def row(label, base, impr):
        d   = impr - base
        pct = d/base*100 if base > 0 else 0
        m   = "↑" if d > 0 else ("↓" if d < 0 else "=")
        print(f"  {label:<45} {base:>10.4f} {impr:>10.4f} "
              f"  {d:>+.4f} {m} ({pct:+.2f}%)")

    row("Weighted F1 (paper metric)", f1_w_maj, f1_w_soft)
    row("Macro F1 (known classes only)", f1_m_maj, f1_m_soft)
    row("F1 unknown (censys+driftnet)", f1_u_maj, f1_u_soft)

    rep_m = classification_report(y_te, preds_maj,  labels=active,
                                   target_names=tnames, output_dict=True,
                                   zero_division=0)
    rep_s = classification_report(y_te, preds_soft, labels=active,
                                   target_names=tnames, output_dict=True,
                                   zero_division=0)

    print()
    print("=" * 70)
    print("PER-CLASS DETAIL")
    print("=" * 70)
    print(f"  {'Class':<22} "
          f"{'Prec_b':>7} {'Rec_b':>6} {'F1_b':>6} │ "
          f"{'Prec_i':>7} {'Rec_i':>6} {'F1_i':>6} {'ΔF1':>7} {'n':>5}")
    print("  " + "─" * 80)

    results_rows = []
    for c, n in zip(active, tnames):
        if n not in rep_m: continue
        rm = rep_m[n]; rs = rep_s[n]
        d  = rs['f1-score'] - rm['f1-score']
        m  = "↑" if d > 0.005 else ("↓" if d < -0.005 else " ")
        tag = "[K]" if c < UNKNOWN_CLS else "[U]"
        print(f"  {n:<22} "
              f"{rm['precision']:>7.3f} {rm['recall']:>6.3f} "
              f"{rm['f1-score']:>6.3f} │ "
              f"{rs['precision']:>7.3f} {rs['recall']:>6.3f} "
              f"{rs['f1-score']:>6.3f} "
              f"{d:>+7.3f}{m} {tag} {int(rm['support']):>4}")
        results_rows.append({
            'class': n, 'type': 'known' if c < UNKNOWN_CLS else 'unknown',
            'theta_baseline': theta_maj, 'theta_improved': theta_soft,
            'f1_baseline': rm['f1-score'], 'f1_improved': rs['f1-score'],
            'prec_b': rm['precision'], 'rec_b': rm['recall'],
            'prec_i': rs['precision'], 'rec_i': rs['recall'],
            'delta_f1': d, 'support': int(rm['support']),
        })
    print("  " + "─" * 80)
    print(f"  {'weighted avg':<22}  {'—':>7} {'—':>6} {f1_w_maj:>6.3f} │ "
          f"{'—':>7} {'—':>6} {f1_w_soft:>6.3f} "
          f"{f1_w_soft-f1_w_maj:>+7.3f}   {len(y_te):>4}")
    print(f"  {'macro known avg':<22}  {'—':>7} {'—':>6} {f1_m_maj:>6.3f} │ "
          f"{'—':>7} {'—':>6} {f1_m_soft:>6.3f} "
          f"{f1_m_soft-f1_m_maj:>+7.3f}")

    print()
    print("=" * 70)
    print("CLASSIFICATION REPORT – BASELINE (majority vote)")
    print("=" * 70)
    print(classification_report(y_te, preds_maj, labels=active,
                                 target_names=tnames, zero_division=0))
    print("=" * 70)
    print("CLASSIFICATION REPORT – IMPROVED (soft vote)")
    print("=" * 70)
    print(classification_report(y_te, preds_soft, labels=active,
                                 target_names=tnames, zero_division=0))

    # Save
    df_res = pd.DataFrame(results_rows)
    df_res.to_csv(os.path.join(OUTPUT_DIR, 'soft_voting_summary.csv'),
                  index=False, float_format='%.4f')

    plot_all(df_res, y_te, preds_maj, preds_soft, active, tnames,
             theta_maj, theta_soft, f1_w_maj, f1_w_soft,
             f1_m_maj, f1_m_soft, f1_u_maj, f1_u_soft)

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  θ: {theta_maj:.2f} (baseline) → {theta_soft:.2f} (improved)")
    print(f"  Weighted F1:      {f1_w_maj:.4f} → {f1_w_soft:.4f} "
          f"({(f1_w_soft-f1_w_maj)/f1_w_maj*100:+.2f}%)")
    print(f"  Macro F1 (known): {f1_m_maj:.4f} → {f1_m_soft:.4f} "
          f"({(f1_m_soft-f1_m_maj)/f1_m_maj*100:+.2f}%)")
    print(f"  F1 unknown:       {f1_u_maj:.4f} → {f1_u_soft:.4f} "
          f"({(f1_u_soft-f1_u_maj)/f1_u_maj*100:+.2f}%)")
    print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# PLOTS
# ─────────────────────────────────────────────────────────────────────────────

def plot_all(df_res, y_te, preds_maj, preds_soft, active, tnames,
             theta_maj, theta_soft, f1_w_maj, f1_w_soft,
             f1_m_maj, f1_m_soft, f1_u_maj, f1_u_soft):

    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    fig.suptitle(
        "ScannerGrouper – Soft Voting vs Majority Vote\n"
        f"Dataset: {NAME} | "
        f"θ_base={theta_maj:.2f}, θ_impr={theta_soft:.2f}",
        fontsize=13, fontweight='bold')

    df_k = df_res[df_res['type'] == 'known'].copy().reset_index(drop=True)

    # Plot 1: Per-class F1
    ax1 = axes[0, 0]
    x, w = np.arange(len(df_k)), 0.35
    ax1.bar(x - w/2, df_k['f1_baseline'], w,
            label=f'Baseline (majority vote, θ={theta_maj:.2f})',
            color='#4C72B0', alpha=0.85)
    ax1.bar(x + w/2, df_k['f1_improved'], w,
            label=f'Improved (soft vote, θ={theta_soft:.2f})',
            color='#DD8452', alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_k['class'], rotation=40, ha='right', fontsize=8)
    ax1.set_ylabel('F1-score')
    ax1.set_title('Per-Class F1 (Known Organizations)')
    ax1.legend(fontsize=9); ax1.set_ylim(0, 1.15); ax1.grid(axis='y', alpha=0.3)
    for i, r in df_k.iterrows():
        d = r['delta_f1']
        c = 'green' if d > 0.01 else ('red' if d < -0.01 else 'gray')
        ax1.annotate(f'{d:+.2f}',
                     xy=(i + w/2, max(r['f1_improved'], 0.02) + 0.03),
                     fontsize=7, color=c, ha='center')
    ax1.text(0.02, 0.98,
             f"Weighted F1: {f1_w_maj:.3f}→{f1_w_soft:.3f} "
             f"({(f1_w_soft-f1_w_maj)/f1_w_maj*100:+.1f}%)\n"
             f"Macro F1:    {f1_m_maj:.3f}→{f1_m_soft:.3f} "
             f"({(f1_m_soft-f1_m_maj)/f1_m_maj*100:+.1f}%)",
             transform=ax1.transAxes, fontsize=9, va='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    # Plot 2: Recall comparison (key metric affected by voting)
    ax2 = axes[0, 1]
    ax2.bar(x - w/2, df_k['rec_b'], w,
            label=f'Baseline recall', color='#4C72B0', alpha=0.85)
    ax2.bar(x + w/2, df_k['rec_i'], w,
            label=f'Improved recall', color='#DD8452', alpha=0.85)
    ax2.set_xticks(x)
    ax2.set_xticklabels(df_k['class'], rotation=40, ha='right', fontsize=8)
    ax2.set_ylabel('Recall')
    ax2.set_title('Per-Class Recall (Known Organizations)')
    ax2.legend(fontsize=9); ax2.set_ylim(0, 1.15); ax2.grid(axis='y', alpha=0.3)

    # Plot 3 & 4: Confusion matrices
    for ax, preds, title, cmap in [
        (axes[1, 0], preds_maj,
         f'Confusion Matrix – Baseline (majority, θ={theta_maj:.2f})', 'Blues'),
        (axes[1, 1], preds_soft,
         f'Confusion Matrix – Improved (soft, θ={theta_soft:.2f})', 'Oranges'),
    ]:
        cm   = confusion_matrix(y_te, preds, labels=active)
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
    out = os.path.join(OUTPUT_DIR, 'soft_voting_results.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"\n[SAVED] → {out}")
    print(f"[SAVED] → {os.path.join(OUTPUT_DIR, 'soft_voting_summary.csv')}")
    plt.close()


if __name__ == '__main__':
    main()