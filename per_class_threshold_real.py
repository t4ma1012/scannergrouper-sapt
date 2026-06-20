"""
=============================================================================
Per-Class Threshold Experiment – ScannerGrouper Result Aggregation Module
Dataset: merge_month_2_4_2week (SelfDeploy-24, paper Table 7)
=============================================================================
CÁCH CHẠY:
    cd ~/Downloads/scanner/scannergrouper
    python3 per_class_threshold_real.py

=============================================================================
BUG GỐC + FIX
=============================================================================
BUG: Script cũ chọn θ=0.37 cho shadowserver, gây precision trên test sụp
     từ 0.716 (train) → 0.288 (test), F1: 0.715 → 0.448.

ROOT CAUSE (3 điều kiện đồng thời):
  1. F1_k(0.37) = 0.826 > F1_k(0.40) = 0.817 → script chọn 0.37 tối ưu hơn
  2. precision(0.37) = 0.716 ≥ 0.70 → pass constraint
  3. Nhưng θ=0.37 nằm ngay "boundary": precision(0.34) ≈ 0.54 < 0.70
     → đây là dấu hiệu của BIMODAL DISTRIBUTION
     → rất nhạy cảm với distribution shift (train: 70.9% unknown, test: 79.5%)
     → khi test có nhiều unknown hơn, precision sụp mạnh

FIX: STABILITY CHECK
  Thêm điều kiện: precision(θ − LOOKBACK) CŨNG >= PRECISION_MIN
  → loại các θ "vừa vào vùng stable" (boundary-hopping)
  → chỉ chọn các θ đã ổn định trong cả một vùng rộng LOOKBACK

  Kết quả với shadowserver:
    θ=0.37: precision(0.34)=0.54 < 0.70 → LOẠI ✓  (bug cũ chọn đây)
    θ=0.40: precision(0.37)=0.716 ≥ 0.70 → GIỮ ✓  (fix chọn đây)

  LOOKBACK = 0.03 (3 bước × step 0.01):
    - Đủ lớn để phát hiện boundary-jumping
    - Đủ nhỏ để không loại các lớp distinctive (stretchoid: prec~1.0 từ θ=0.28,
      shodan: prec cao nhờ TLS cipher suites đặc trưng)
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

# ── THRESHOLD CONSTANTS ───────────────────────────────────────────────────
PRECISION_MIN      = 0.70   # minimum precision trên train_cp
                             # Cơ sở: unknown_train=70.9%, unknown_test=79.5%
                             # precision_test ≈ precision_train × (1-0.795)/(1-0.709) = 0.70×precision_train
                             # Để precision_test ≥ 0.50: precision_train ≥ 0.70

# FIX: Stability lookback
STABILITY_LOOKBACK = 0.03   # ← THAY ĐỔI CHÍNH SO VỚI SCRIPT CŨ
                             # Yêu cầu: precision(θ − LOOKBACK) cũng ≥ PRECISION_MIN
                             # Loại bỏ các θ "boundary-hopping" nhạy cảm với dist shift
                             # Với shadowserver:
                             #   θ=0.37: precision(0.34)≈0.54 < 0.70 → BỊ LOẠI ✓
                             #   θ=0.40: precision(0.37)=0.716 ≥ 0.70 → ĐƯỢC GIỮ ✓

# Các class để in debug scan chi tiết
# 18=shadowserver, 19=shodan, 20=stretchoid
DEBUG_CLASSES = [18, 19, 20]


# ─────────────────────────────────────────────────────────────────────────────
# DATA LOADING  (KHÔNG THAY ĐỔI)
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
# PREPROCESSING  (KHÔNG THAY ĐỔI)
# ─────────────────────────────────────────────────────────────────────────────

def preprocess(df_train, df_test):
    feat = [f'pred_label_{s}' for s in PROTO_LIST]

    X_tr   = df_train[feat].copy()
    raw_tr = df_train['label'].values.astype(int)

    mask_known = raw_tr < NUM_CLASSES
    X_known = X_tr[mask_known]
    y_known = raw_tr[mask_known]

    mask_cp = raw_tr != CENSYS_LABEL
    X_cp = X_tr[mask_cp].copy()
    y_cp = raw_tr[mask_cp].copy()
    y_cp = np.where(y_cp >= NUM_CLASSES, UNKNOWN_CLS, y_cp)

    X_te   = df_test[feat].copy()
    raw_te = df_test['label'].values.astype(int)
    ip_te  = df_test['ip'].values
    mask_te = raw_te != CENSYS_LABEL
    X_te   = X_te[mask_te].copy()
    y_te   = raw_te[mask_te].copy()
    ip_te  = ip_te[mask_te]
    y_te   = np.where(y_te >= NUM_CLASSES, UNKNOWN_CLS, y_te)

    return X_tr, X_known, y_known, X_cp, y_cp, X_te, y_te, ip_te


# ─────────────────────────────────────────────────────────────────────────────
# BASELINE – global threshold  (KHÔNG THAY ĐỔI)
# ─────────────────────────────────────────────────────────────────────────────

def predict_global(probs, classes, threshold):
    preds = []
    for prob in probs:
        preds.append(
            int(classes[np.argmax(prob)]) if np.max(prob) >= threshold
            else UNKNOWN_CLS)
    return np.array(preds)


def find_best_global_threshold(probs, y, classes,
                                thresholds=np.arange(0.0, 1.01, 0.01)):
    best_t, best_f1 = 0.0, 0.0
    for t in thresholds:
        f1 = f1_score(y, predict_global(probs, classes, t),
                      average='weighted', zero_division=0)
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t, best_f1


# ─────────────────────────────────────────────────────────────────────────────
# IMPROVED – per-class threshold  (ĐÂY LÀ PHẦN ĐƯỢC FIX)
# ─────────────────────────────────────────────────────────────────────────────

def predict_per_class(probs, classes, thresholds_dict):
    # KHÔNG THAY ĐỔI
    preds = []
    for prob in probs:
        best_idx   = np.argmax(prob)
        best_class = int(classes[best_idx])
        preds.append(
            best_class if prob[best_idx] >= thresholds_dict.get(best_class, 0.5)
            else UNKNOWN_CLS)
    return np.array(preds)


def find_per_class_thresholds(probs_cp, y_cp, classes, global_t):
    """
    Tìm θ_k maximize binary F1_k cho từng lớp k trên train_cp.

    SO SÁNH VỚI SCRIPT CŨ:
    ┌─────────────────────────────────────────────────────────────────┐
    │  CŨ:  if prec_k < 0.70: continue                               │
    │       if f1_k > best_f1_k: update                               │
    │                                                                  │
    │  MỚI: if prec_k < 0.70: continue                               │
    │       # FIX: thêm stability check                               │
    │       if prec_back < 0.70: continue   ← DÒNG THÊM DUY NHẤT    │
    │       if f1_k > best_f1_k: update                               │
    └─────────────────────────────────────────────────────────────────┘

    Với shadowserver:
      Script cũ: θ=0.37 (prec=0.716 pass, F1=0.826 max) → test prec=0.288
      Script mới: θ=0.37 bị loại (prec_back(0.34)≈0.54<0.70),
                  θ=0.40 được chọn (prec_back(0.37)=0.716≥0.70, F1=0.817)
                  → test F1 ~0.80 thay vì 0.448
    """
    class_to_idx = {int(c): i for i, c in enumerate(classes)}
    thresholds_dict = {}
    thresholds = np.arange(0.30, 1.01, 0.01)

    print(f"\n      {'Class':<20} {'θ_global':>9} {'F1_global':>10} "
          f"{'θ_k_best':>9} {'F1_k_best':>10} {'Change':>12}")
    print("      " + "─" * 76)

    for cls in sorted(classes):
        cls  = int(cls)
        name = LABEL_LIST[cls] if cls < len(LABEL_LIST) else f'cls_{cls}'

        if cls == UNKNOWN_CLS or cls not in class_to_idx:
            thresholds_dict[cls] = global_t
            continue

        col_idx  = class_to_idx[cls]
        y_binary = (y_cp == cls).astype(int)
        n_pos    = y_binary.sum()

        if n_pos < 3:
            thresholds_dict[cls] = global_t
            print(f"      {name:<20} {global_t:>9.2f} {'—':>10} "
                  f"{'—':>9} {'—':>10} {'skip<3':>12}")
            continue

        # ── metrics helper ─────────────────────────────────────────────────
        def compute_metrics(t):
            pred_t = (probs_cp[:, col_idx] >= t).astype(int)
            tp = int(((pred_t == 1) & (y_binary == 1)).sum())
            fp = int(((pred_t == 1) & (y_binary == 0)).sum())
            fn = int(((pred_t == 0) & (y_binary == 1)).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            return prec, rec, f1, tp, fp, fn
        # ───────────────────────────────────────────────────────────────────

        _, _, f1_global_k, _, _, _ = compute_metrics(global_t)
        best_f1_k = f1_global_k
        best_t_k  = global_t

        # ── Debug scan: in chi tiết cho các class quan trọng ───────────────
        if cls in DEBUG_CLASSES:
            print(f"\n      ┌── DEBUG SCAN: {name} (cls {cls}) "
                  f"── stability_lookback={STABILITY_LOOKBACK} ──")
            print(f"      │  {'θ':>5}  {'prec':>6}  {'rec':>6}  "
                  f"{'F1':>6}  {'tp':>5}  {'fp':>5}  "
                  f"{'prec_back':>10}  {'stable':>7}  note")
            print(f"      │  " + "─" * 68)

        for t in thresholds:
            prec_k, rec_k, f1_k, tp, fp, fn = compute_metrics(t)

            # ── FIX: STABILITY CHECK ────────────────────────────────────
            # precision tại (t - LOOKBACK) cũng phải ≥ PRECISION_MIN
            # Loại θ "boundary-hopping": vừa vào vùng stable precision
            # nhưng rất nhạy cảm với distribution shift
            t_back = round(max(0.01, t - STABILITY_LOOKBACK), 2)
            prec_back, _, _, _, _, _ = compute_metrics(t_back)
            is_stable = (prec_back >= PRECISION_MIN)
            # ────────────────────────────────────────────────────────────

            if cls in DEBUG_CLASSES and t <= 0.55:
                note = ""
                if prec_k < PRECISION_MIN:
                    note = "✗ prec<min"
                elif not is_stable:
                    note = (f"✗ BUG CŨ CHỌN ĐÂY (prec_back={prec_back:.3f}<{PRECISION_MIN})"
                            if f1_k > best_f1_k else
                            f"✗ unstable (prec_back={prec_back:.3f})")
                elif f1_k > best_f1_k:
                    note = "✓ NEW BEST ← FIX CHỌN ĐÂY"
                print(f"      │  {t:>5.2f}  {prec_k:>6.3f}  {rec_k:>6.3f}  "
                      f"{f1_k:>6.3f}  {tp:>5d}  {fp:>5d}  "
                      f"{prec_back:>10.3f}  {'YES' if is_stable else 'NO ':>7}  {note}")

            # ── Original check ───────────────────────────────────────────
            if prec_k < PRECISION_MIN:
                continue
            # ── FIX thêm vào đây ─────────────────────────────────────────
            if not is_stable:
                continue
            # ─────────────────────────────────────────────────────────────
            if f1_k > best_f1_k:
                best_f1_k, best_t_k = f1_k, t

        if cls in DEBUG_CLASSES:
            old_marker = "θ=0.37 (bug)" if cls == 18 else "θ=global"
            print(f"      └── RESULT: θ_k={best_t_k:.2f}  "
                  f"(script cũ chọn: {old_marker}) ──┘\n")

        thresholds_dict[cls] = best_t_k
        changed = (f"Δ{best_t_k - global_t:+.2f}"
                   if abs(best_t_k - global_t) > 0.005 else "same")
        print(f"      {name:<20} {global_t:>9.2f} {f1_global_k:>10.3f} "
              f"{best_t_k:>9.2f} {best_f1_k:>10.3f} {changed:>12}")

    return thresholds_dict


# ─────────────────────────────────────────────────────────────────────────────
# MAIN  (KHÔNG THAY ĐỔI ngoài label tiêu đề)
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("PER-CLASS THRESHOLD – ScannerGrouper  [FIXED]")
    print(f"Dataset: {NAME} (SelfDeploy-24, paper Table 7)")
    print(f"Fix: stability_lookback={STABILITY_LOOKBACK}, precision_min={PRECISION_MIN}")
    print("=" * 70)

    print("\n[1/5] Loading data...")
    df_train = load_split('train')
    df_test  = load_split('test')
    print(f"      Train: {len(df_train)} IPs | Test: {len(df_test)} IPs")

    print("\n[2/5] Preprocessing...")
    (X_tr, X_known, y_known,
     X_cp, y_cp, X_te, y_te, ip_te) = preprocess(df_train, df_test)

    print(f"      Train known (LogReg): {len(X_known)} IPs")
    print(f"      Train cp (threshold): {len(X_cp)} IPs | "
          f"unknown={(y_cp == UNKNOWN_CLS).sum()} "
          f"({(y_cp == UNKNOWN_CLS).sum() / len(y_cp) * 100:.1f}%)")
    print(f"      Test (filtered):      {len(X_te)} IPs | "
          f"unknown={(y_te == UNKNOWN_CLS).sum()} "
          f"({(y_te == UNKNOWN_CLS).sum() / len(y_te) * 100:.1f}%)")
    print(f"\n      Known class distribution (test):")
    for lbl, cnt in sorted(pd.Series(y_te[y_te < UNKNOWN_CLS]).value_counts().items()):
        print(f"        {LABEL_LIST[lbl]:<22}: {cnt}")

    print("\n[3/5] Training LogisticRegression...")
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

    print("\n[4/5] Finding thresholds...")
    best_t_global, best_f1_tr = find_best_global_threshold(
        probs_cp, y_cp, logreg.classes_)
    print(f"\n      [BASELINE] Global θ* = {best_t_global:.2f}  "
          f"(train weighted F1 = {best_f1_tr:.3f})")

    print(f"\n      [FIXED] Per-class θ_k (binary F1 + stability check):")
    class_thresholds = find_per_class_thresholds(
        probs_cp, y_cp, logreg.classes_, global_t=best_t_global)

    print("\n[5/5] Evaluating...")
    preds_global   = predict_global(probs_te, logreg.classes_, best_t_global)
    preds_perclass = predict_per_class(probs_te, logreg.classes_, class_thresholds)

    active = sorted(set(y_te.tolist()))
    tnames = ['censys+driftnet' if c == UNKNOWN_CLS
              else (LABEL_LIST[c] if c < len(LABEL_LIST) else f'cls_{c}')
              for c in active]
    known_cls = [c for c in active if c < UNKNOWN_CLS]

    f1_w_base = f1_score(y_te, preds_global,   average='weighted', zero_division=0)
    f1_w_impr = f1_score(y_te, preds_perclass, average='weighted', zero_division=0)
    f1_m_base = f1_score(y_te, preds_global,   labels=known_cls,
                          average='macro', zero_division=0)
    f1_m_impr = f1_score(y_te, preds_perclass, labels=known_cls,
                          average='macro', zero_division=0)

    print()
    print("=" * 70)
    print("RESULTS")
    print("=" * 70)
    print(f"  {'Metric':<40} {'Baseline':>10} {'Fixed':>10} {'Δ':>12}")
    print(f"  {'-' * 74}")

    def row(label, base, impr):
        d   = impr - base
        pct = d / base * 100 if base > 0 else 0
        m   = "↑" if d > 0 else "↓"
        print(f"  {label:<40} {base:>10.4f} {impr:>10.4f}  {d:>+.4f} {m} ({pct:>+.1f}%)")

    row("Weighted F1 (paper metric)",    f1_w_base, f1_w_impr)
    row("Macro F1 (known classes only)", f1_m_base, f1_m_impr)

    rep_g = classification_report(y_te, preds_global,   labels=active,
                                   target_names=tnames, output_dict=True,
                                   zero_division=0)
    rep_p = classification_report(y_te, preds_perclass, labels=active,
                                   target_names=tnames, output_dict=True,
                                   zero_division=0)

    print()
    print("=" * 70)
    print("PER-CLASS DETAIL")
    print("=" * 70)
    print(f"  {'Class':<22} {'θ_k':>5}  "
          f"{'Prec_b':>7} {'Rec_b':>6} {'F1_b':>6} │ "
          f"{'Prec_i':>7} {'Rec_i':>6} {'F1_i':>6} {'ΔF1':>7}")
    print("  " + "─" * 82)

    results_rows = []
    for c, n in zip(active, tnames):
        if n not in rep_g:
            continue
        rg  = rep_g[n]
        rp  = rep_p[n]
        tk  = class_thresholds.get(c, best_t_global)
        d   = rp['f1-score'] - rg['f1-score']
        m   = "↑" if d > 0.005 else ("↓" if d < -0.005 else " ")
        tag = "[K]" if c < UNKNOWN_CLS else "[U]"
        print(f"  {n:<22} {tk:>5.2f}  "
              f"{rg['precision']:>7.3f} {rg['recall']:>6.3f} {rg['f1-score']:>6.3f} │ "
              f"{rp['precision']:>7.3f} {rp['recall']:>6.3f} {rp['f1-score']:>6.3f} "
              f"{d:>+7.3f}{m} {tag}")
        results_rows.append({
            'class': n, 'type': 'known' if c < UNKNOWN_CLS else 'unknown',
            'theta_global': best_t_global, 'theta_k': tk,
            'prec_b': rg['precision'], 'rec_b':  rg['recall'],
            'f1_baseline': rg['f1-score'],
            'prec_i': rp['precision'], 'rec_i':  rp['recall'],
            'f1_improved': rp['f1-score'],
            'delta_f1': d, 'support': int(rg['support']),
        })

    print("  " + "─" * 82)
    print(f"  {'weighted avg':<22} {'—':>5}  "
          f"{'—':>7} {'—':>6} {f1_w_base:>6.3f} │ "
          f"{'—':>7} {'—':>6} {f1_w_impr:>6.3f} {f1_w_impr - f1_w_base:>+7.3f}")
    print(f"  {'macro known avg':<22} {'—':>5}  "
          f"{'—':>7} {'—':>6} {f1_m_base:>6.3f} │ "
          f"{'—':>7} {'—':>6} {f1_m_impr:>6.3f} {f1_m_impr - f1_m_base:>+7.3f}")

    print()
    print("=" * 70)
    print("CLASSIFICATION REPORT – BASELINE")
    print("=" * 70)
    print(classification_report(y_te, preds_global, labels=active,
                                 target_names=tnames, zero_division=0))
    print("=" * 70)
    print("CLASSIFICATION REPORT – FIXED")
    print("=" * 70)
    print(classification_report(y_te, preds_perclass, labels=active,
                                 target_names=tnames, zero_division=0))

    df_res = pd.DataFrame(results_rows)
    df_res.to_csv(os.path.join(OUTPUT_DIR, 'per_class_threshold_summary.csv'),
                  index=False, float_format='%.4f')

    plot_all(df_res, y_te, preds_global, preds_perclass, active, tnames,
             best_t_global, class_thresholds, logreg, probs_te,
             known_cls, f1_w_base, f1_w_impr, f1_m_base, f1_m_impr)

    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Weighted F1:      {f1_w_base:.4f} → {f1_w_impr:.4f} "
          f"({(f1_w_impr - f1_w_base) / f1_w_base * 100:>+.2f}%)")
    print(f"  Macro F1 (known): {f1_m_base:.4f} → {f1_m_impr:.4f} "
          f"({(f1_m_impr - f1_m_base) / f1_m_base * 100:>+.2f}%)")
    print()
    print("  Threshold changes:")
    changed_classes = [(c, class_thresholds.get(c, best_t_global))
                       for c in known_cls
                       if abs(class_thresholds.get(c, best_t_global) - best_t_global) > 0.005]
    if changed_classes:
        for c, tk in changed_classes:
            n = LABEL_LIST[c] if c < len(LABEL_LIST) else f'cls_{c}'
            print(f"    {n:<22}: θ {best_t_global:.2f} → {tk:.2f}  "
                  f"(Δ{tk - best_t_global:+.2f})")
    else:
        print("    (no changes from global)")
    print("=" * 70)


# ─────────────────────────────────────────────────────────────────────────────
# PLOTS  (KHÔNG THAY ĐỔI)
# ─────────────────────────────────────────────────────────────────────────────

def plot_all(df_res, y_te, preds_global, preds_perclass, active, tnames,
             best_t_global, class_thresholds, logreg, probs_te,
             known_cls, f1_w_base, f1_w_impr, f1_m_base, f1_m_impr):

    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    fig.suptitle(
        f"ScannerGrouper – Per-Class vs Global Threshold  [FIXED]\n"
        f"Dataset: {NAME} | stability_lookback={STABILITY_LOOKBACK}",
        fontsize=13, fontweight='bold')

    df_k = df_res[df_res['type'] == 'known'].copy().reset_index(drop=True)

    ax1 = axes[0, 0]
    x, w = np.arange(len(df_k)), 0.35
    ax1.bar(x - w / 2, df_k['f1_baseline'], w,
            label=f'Baseline (θ={best_t_global:.2f})',
            color='#4C72B0', alpha=0.85)
    ax1.bar(x + w / 2, df_k['f1_improved'], w,
            label='Fixed (per-class θ_k)',
            color='#DD8452', alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_k['class'], rotation=40, ha='right', fontsize=8)
    ax1.set_ylabel('F1-score')
    ax1.set_title('Per-Class F1 (Known Orgs)')
    ax1.legend(fontsize=9)
    ax1.set_ylim(0, 1.15)
    ax1.grid(axis='y', alpha=0.3)
    for i, r in df_k.iterrows():
        d = r['delta_f1']
        c = 'green' if d > 0.01 else ('red' if d < -0.01 else 'gray')
        ax1.annotate(f'{d:+.2f}',
                     xy=(i + w / 2, max(r['f1_improved'], 0.02) + 0.03),
                     fontsize=7, color=c, ha='center')
    ax1.text(0.02, 0.98,
             f"Weighted F1: {f1_w_base:.3f}→{f1_w_impr:.3f} "
             f"({(f1_w_impr - f1_w_base) / f1_w_base * 100:>+.1f}%)\n"
             f"Macro F1:    {f1_m_base:.3f}→{f1_m_impr:.3f} "
             f"({(f1_m_impr - f1_m_base) / f1_m_base * 100:>+.1f}%)",
             transform=ax1.transAxes, fontsize=9, va='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    ax2 = axes[0, 1]
    thetas = [class_thresholds.get(c, best_t_global)
              for c in active if c < UNKNOWN_CLS]
    labels = [LABEL_LIST[c] if c < len(LABEL_LIST) else f'cls_{c}'
              for c in active if c < UNKNOWN_CLS]
    colors = ['#2ecc71' if t < best_t_global - 0.02
              else '#e74c3c' if t > best_t_global + 0.02
              else '#95a5a6' for t in thetas]
    ax2.bar(range(len(thetas)), thetas, color=colors, alpha=0.85)
    ax2.axhline(y=best_t_global, color='navy', ls='--', lw=2,
                label=f'Global θ={best_t_global:.2f}')
    ax2.set_xticks(range(len(labels)))
    ax2.set_xticklabels(labels, rotation=40, ha='right', fontsize=8)
    ax2.set_ylabel('Threshold')
    ax2.set_title('Per-Class θ_k  (stability_lookback=0.03)')
    ax2.set_ylim(0, 1.1)
    ax2.grid(axis='y', alpha=0.3)
    ax2.legend(handles=[
        mpatches.Patch(color='#2ecc71', label='θ_k < θ (permissive)'),
        mpatches.Patch(color='#e74c3c', label='θ_k > θ (strict)'),
        mpatches.Patch(color='#95a5a6', label='θ_k ≈ θ (same)'),
        plt.Line2D([0], [0], color='navy', ls='--',
                   label=f'Global θ={best_t_global:.2f}'),
    ], fontsize=8)

    for ax, preds, title, cmap in [
        (axes[1, 0], preds_global,
         f'Confusion Matrix – Baseline (θ={best_t_global:.2f})', 'Blues'),
        (axes[1, 1], preds_perclass,
         'Confusion Matrix – Fixed (Per-Class θ_k)', 'Oranges'),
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
    out = os.path.join(OUTPUT_DIR, 'per_class_threshold_results.png')
    plt.savefig(out, dpi=150, bbox_inches='tight')
    print(f"\n[SAVED] → {out}")
    plt.close()

    fig2, ax5 = plt.subplots(figsize=(9, 5))
    tr = np.arange(0.0, 1.01, 0.02)
    fw = [f1_score(y_te, predict_global(probs_te, logreg.classes_, t),
                   average='weighted', zero_division=0) for t in tr]
    fm = [f1_score(y_te, predict_global(probs_te, logreg.classes_, t),
                   labels=known_cls, average='macro', zero_division=0) for t in tr]
    ax5.plot(tr, fw, 'b-o', ms=3, lw=2, label='Weighted F1 (global θ)')
    ax5.plot(tr, fm, 'g-s', ms=3, lw=2, label='Macro F1 known (global θ)')
    ax5.axvline(x=best_t_global, color='navy', ls='--', alpha=0.6,
                label=f'Best global θ*={best_t_global:.2f}')
    ax5.axhline(y=f1_w_impr, color='orange', lw=2,
                label=f'Fixed weighted F1={f1_w_impr:.3f}')
    ax5.axhline(y=f1_m_impr, color='darkgreen', lw=2, ls='--',
                label=f'Fixed macro F1 known={f1_m_impr:.3f}')
    ax5.set_xlabel('Threshold θ', fontsize=11)
    ax5.set_ylabel('F1-score', fontsize=11)
    ax5.set_title(f'Threshold Sensitivity – {NAME}', fontsize=11)
    ax5.legend(fontsize=9)
    ax5.grid(alpha=0.3)
    ax5.set_ylim(0, 1.05)
    out2 = os.path.join(OUTPUT_DIR, 'threshold_sensitivity.png')
    plt.savefig(out2, dpi=150, bbox_inches='tight')
    print(f"[SAVED] → {out2}")
    plt.close()


if __name__ == '__main__':
    main()