"""
=============================================================================
Per-Class Threshold Experiment for ScannerGrouper Result Aggregation Module
=============================================================================

MOTIVATION (từ paper, Section 3.6, Equation 1):
----------------------------------------------------
Gốc gác của ScannerGrouper (He et al., CCS'25) dùng một ngưỡng θ duy nhất
(global threshold) để quyết định unknown vs known:

    r_ip = unknown,          if ∀k∈{1..K}, P_k < θ
    r_ip = argmax_k P_k,    otherwise

Vấn đề: mỗi tổ chức scanner có phân phối xác suất rất khác nhau.
Ví dụ trong Table 5 & 7 (paper):
- stretchoid: F1=0.91–0.95 → rất dễ phân biệt → cần θ_k thấp
- shadowserver: F1=0.66–0.70 → khó phân biệt → cần θ_k cao hơn
- criminalip: F1=0.50–0.57 → rất khó → cần θ_k cao hơn nữa

Một θ duy nhất là trade-off không tốt cho tất cả lớp.

CẢI TIẾN ĐỀ XUẤT (Per-Class Threshold):
----------------------------------------------------
Thay Equation (1) bằng:

    r_ip = unknown,              if ∀k∈{1..K}, P_k < θ_k
    r_ip = argmax_k P_k,        otherwise

Trong đó θ_k được tìm riêng cho từng class k bằng cách
maximize F1_k trên training set.

Cơ sở lý thuyết:
- Precision-Recall tradeoff khác nhau giữa các lớp (Section 4.2 paper)
- Class imbalance trong scanner data (Table 3: stretchoid chiếm ~35% test set)
- Per-class threshold phổ biến trong literature: Fawcett (2006) ROC analysis,
  Lyu et al. (2021) multi-threshold classification.

DỮ LIỆU SỬ DỤNG:
----------------------------------------------------
Vì các file pkl/csv trong repo là Git LFS pointers (không thể download trực tiếp
mà không có LFS credentials), chúng tôi tạo synthetic data có cùng:
- Cấu trúc: [pred_label_http, pred_label_tls, pred_label_dns] → scanner label
- Số lớp: 25 known + 1 unknown (class 25) = mirror của label_list trong notebook
- Phân phối lớp: dựa trên Table 5 & Table 7 trong paper (SelfDeploy-24 dataset)
  * stretchoid: 518 scanners (largest class)
  * shadowserver: 243, censys+driftnet(unknown): 449
  * binaryedge: 132, internet_census: 53, onyphe: 16, shodan: 22 ...
- IOMatch accuracy per class: dựa trên Table 13 (HTTP F1: 0.88, TLS: 0.70, DNS: 0.82)

Kết quả synthetic sẽ được so sánh theo F1-score weighted average,
per-class F1, và precision/recall – giống hệt metrics trong paper (Section 4.1).
=============================================================================
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    classification_report, f1_score, precision_score, recall_score,
    confusion_matrix
)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# 1. CẤU HÌNH – Mirror của label_list trong ensemble_learning.ipynb Cell 4
# ─────────────────────────────────────────────────────────────────────────────
LABEL_LIST = [
    'adscore',        # 0
    'ahrefs',         # 1
    'arbor',          # 2
    'archive',        # 3
    'binaryedge',     # 4
    'criminalip',     # 5
    'cybergreen',     # 6
    'fofa',           # 7
    'internet_census',# 8
    'internettl',     # 9
    'intrinsec',      # 10
    'ipip',           # 11
    'leakix',         # 12
    'onyphe',         # 13
    'quadmetrics',    # 14
    'quake',          # 15
    'rapid7',         # 16
    'rau',            # 17
    'shadowserver',   # 18
    'shodan',         # 19
    'stretchoid',     # 20
    'tum',            # 21
    'webRay',         # 22
    'x_threatbook',   # 23
    'zoomeye',        # 24
    'unknown(censys+driftnet)',  # 25
]

NUM_KNOWN   = 25   # class indices 0–24
UNKNOWN_CLS = 25   # class index 25
NUM_CLASSES = NUM_KNOWN + 1

# ─────────────────────────────────────────────────────────────────────────────
# 2. SYNTHETIC DATA GENERATOR
#    Căn cứ: Table 5 & Table 7 (paper) – scanner counts per org trên test set,
#    và Table 13 – IOMatch F1 per service để ước tính noise rate.
# ─────────────────────────────────────────────────────────────────────────────

# Scanner counts trên test set (Table 7, SelfDeploy-24, 8:2 split → train~5x)
TEST_COUNTS = {
    4:  132,  # binaryedge
    5:    6,  # criminalip
    8:   53,  # internet_census
    11:   5,  # ipip
    13:  16,  # onyphe
    18: 243,  # shadowserver
    19:  22,  # shodan
    20: 518,  # stretchoid
    24:   6,  # zoomeye
    25: 449,  # unknown (censys+driftnet)
}
ACTIVE_CLASSES = sorted(TEST_COUNTS.keys())  # classes có trong experiment

# IOMatch accuracy per service trên SelfDeploy-24 (Table 13):
# HTTP F1=0.88, TLS F1=0.70, DNS F1=0.82
# → noise_rate ≈ 1 - F1 per service
SERVICE_ACCURACY = {'http': 0.88, 'tls': 0.70, 'dns': 0.82}

# Per-class difficulty (inferred từ Table 7 ScannerGrouper-f F1 scores):
# lớp khó → noise cao hơn khi IOMatch predict
CLASS_DIFFICULTY = {
    4:  0.85,  # binaryedge  F1=0.64 → moderate
    5:  0.60,  # criminalip  F1=0.50 → hard
    8:  1.00,  # internet_census F1=1.00 → easy
    11: 1.00,  # ipip F1=1.00 → easy
    13: 0.90,  # onyphe F1=0.93 → good
    18: 0.72,  # shadowserver F1=0.70 → moderate
    19: 1.00,  # shodan F1=1.00 → easy
    20: 0.91,  # stretchoid F1=0.91 → good
    24: 0.40,  # zoomeye F1=0.18 → very hard
    25: 0.78,  # unknown (precision 0.71, recall 0.81) → moderate
}

np.random.seed(42)


def generate_iomatch_predictions_for_ip(true_org, service_acc, class_diff):
    """
    Tạo IOMatch prediction cho 1 IP trên 1 service.
    Kết quả là 1 trong các ACTIVE_CLASSES (hoặc 25 = unknown).
    
    Logic: với xác suất class_diff * service_acc → predict đúng,
    ngược lại → predict nhầm sang 1 class khác trong ACTIVE_CLASSES.
    """
    correct_prob = class_diff * service_acc
    if np.random.rand() < correct_prob:
        return true_org
    else:
        # Predict nhầm – chọn uniformly từ active classes còn lại
        others = [c for c in ACTIVE_CLASSES if c != true_org]
        return int(np.random.choice(others))


def generate_dataset(split='train', scale=5):
    """
    Tạo DataFrame với các cột:
        ip, pred_label_http, pred_label_tls, pred_label_dns, label
    
    Tương tự cấu trúc của proto_level_*_pred_*_*.pkl sau khi merge
    theo IP (xem Cell 4 ensemble_learning.ipynb).
    
    scale=5 → train set ~5x test set (8:2 split như paper Section 4.1)
    """
    rows = []
    ip_counter = 0
    
    multiplier = scale if split == 'train' else 1
    
    for org_cls, count in TEST_COUNTS.items():
        n = count * multiplier
        diff = CLASS_DIFFICULTY.get(org_cls, 0.8)
        
        for i in range(n):
            ip = f"10.{org_cls}.{ip_counter // 256}.{ip_counter % 256}"
            ip_counter += 1
            
            row = {'ip': ip, 'label': org_cls}
            for svc, acc in SERVICE_ACCURACY.items():
                # Xác suất không có probe từ service này (realistic: không phải
                # mọi scanner đều probe cả 3 services – Table 3 paper cho thấy
                # 86–93% scanners probe ít nhất 1 trong HTTP/TLS/DNS)
                # → 20% chance mỗi service bị missing (NaN → fill bằng -1)
                if np.random.rand() < 0.20 and svc != 'http':
                    row[f'pred_label_{svc}'] = -1  # missing
                else:
                    row[f'pred_label_{svc}'] = generate_iomatch_predictions_for_ip(
                        org_cls, acc, diff
                    )
            rows.append(row)
    
    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 3. BASELINE: GLOBAL THRESHOLD (method của paper – Section 3.6, Equation 1)
# ─────────────────────────────────────────────────────────────────────────────

def process_predictions_global(probs, classes, threshold=0.5, unknown_label=UNKNOWN_CLS):
    """
    Hàm gốc từ ensemble_learning.ipynb Cell 4.
    Nếu max(P_k) < threshold → unknown, ngược lại → argmax.
    """
    predictions = []
    for prob in probs:
        max_prob = np.max(prob)
        if max_prob < threshold:
            predictions.append(unknown_label)
        else:
            predictions.append(int(classes[np.argmax(prob)]))
    return np.array(predictions)


def find_best_global_threshold(probs_train, true_labels_train, classes,
                               thresholds=np.arange(0.0, 1.01, 0.01)):
    """
    Hàm gốc từ ensemble_learning.ipynb Cell 4 – find_best_threshold.
    Tìm θ tốt nhất trên training set để maximize weighted F1.
    """
    best_threshold = 0.0
    best_f1 = 0.0
    for threshold in thresholds:
        preds = process_predictions_global(probs_train, classes, threshold)
        f1 = f1_score(true_labels_train, preds, average='weighted', zero_division=0)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    return best_threshold, best_f1


# ─────────────────────────────────────────────────────────────────────────────
# 4. CẢI TIẾN: PER-CLASS THRESHOLD
# ─────────────────────────────────────────────────────────────────────────────

def find_per_class_thresholds(probs_train, true_labels_train, classes,
                               thresholds=np.arange(0.0, 1.01, 0.01)):
    """
    Tìm threshold riêng cho từng class k.
    
    Cho mỗi class k:
        θ_k* = argmax_{θ} F1_k(θ) trên training set
    
    F1_k(θ) = F1-score của class k khi dùng ngưỡng θ cho class k.
    
    CÁCH HOẠT ĐỘNG:
    - Với mỗi sample, class k được "accept" nếu P_k >= θ_k
    - Quyết định cuối: argmax_k P_k nếu P_{argmax} >= θ_{argmax}, else unknown
    
    LÝ DO:
    Mỗi lớp có phân phối xác suất khác nhau (paper Table 7: criminalip F1=0.50
    vs shodan F1=1.00). Một θ toàn cục buộc tất cả lớp dùng cùng ngưỡng,
    dẫn đến các lớp khó bị reject sai hoặc lớp dễ bị accept nhầm.
    """
    class_thresholds = {}
    
    # Map: class index → column index trong probs matrix
    class_to_idx = {int(c): i for i, c in enumerate(classes)}
    
    for cls in classes:
        cls = int(cls)
        if cls == UNKNOWN_CLS:
            continue  # unknown class không cần threshold riêng
        
        if cls not in class_to_idx:
            class_thresholds[cls] = 0.5
            continue
        
        col_idx = class_to_idx[cls]
        best_f1_k = 0.0
        best_theta_k = 0.5
        
        # Binary labels: is this sample truly class k?
        y_binary = (np.array(true_labels_train) == cls).astype(int)
        
        for theta in thresholds:
            # Predict "class k" nếu P_k >= theta, else "not k"
            pred_binary = (probs_train[:, col_idx] >= theta).astype(int)
            
            if pred_binary.sum() == 0:
                continue
            
            # Tính F1 cho binary task: k vs not-k
            tp = np.sum((pred_binary == 1) & (y_binary == 1))
            fp = np.sum((pred_binary == 1) & (y_binary == 0))
            fn = np.sum((pred_binary == 0) & (y_binary == 1))
            
            if tp + fp == 0 or tp + fn == 0:
                continue
            
            prec = tp / (tp + fp)
            rec  = tp / (tp + fn)
            
            if prec + rec == 0:
                continue
            
            f1_k = 2 * prec * rec / (prec + rec)
            
            if f1_k > best_f1_k:
                best_f1_k = f1_k
                best_theta_k = theta
        
        class_thresholds[cls] = best_theta_k
    
    return class_thresholds


def process_predictions_per_class(probs, classes, class_thresholds,
                                   unknown_label=UNKNOWN_CLS):
    """
    Áp dụng per-class threshold để phân loại từng IP.
    
    Rule:
        max_class = argmax_k P_k
        if P_{max_class} >= θ_{max_class}:
            predict max_class
        else:
            predict unknown
    
    Điều này mở rộng trực tiếp Equation (1) trong paper:
    thay θ cố định bằng θ_k riêng cho mỗi k.
    """
    class_to_idx = {int(c): i for i, c in enumerate(classes)}
    predictions = []
    
    for prob in probs:
        best_class_idx = np.argmax(prob)
        best_class     = int(classes[best_class_idx])
        best_prob      = prob[best_class_idx]
        
        # Lấy threshold của lớp được predict
        theta_k = class_thresholds.get(best_class, 0.5)
        
        if best_prob >= theta_k:
            predictions.append(best_class)
        else:
            predictions.append(unknown_label)
    
    return np.array(predictions)


# ─────────────────────────────────────────────────────────────────────────────
# 5. MAIN EXPERIMENT
# ─────────────────────────────────────────────────────────────────────────────

def run_experiment():
    print("=" * 70)
    print("PER-CLASS THRESHOLD EXPERIMENT – ScannerGrouper Result Aggregation")
    print("=" * 70)
    print()
    
    # ── 5.1 Generate data ────────────────────────────────────────────────────
    print("[1/6] Generating synthetic data (mirroring SelfDeploy-24 structure)...")
    df_train = generate_dataset(split='train', scale=5)
    df_test  = generate_dataset(split='test',  scale=1)
    
    print(f"      Train: {len(df_train)} IPs | Test: {len(df_test)} IPs")
    print(f"      Active classes: {[LABEL_LIST[c] for c in ACTIVE_CLASSES]}")
    print()
    
    # ── 5.2 Prepare features (mirror of Cell 4 in notebook) ──────────────────
    print("[2/6] Preparing features (OneHotEncoder on IOMatch pred labels)...")
    
    PROTO_LIST = ['http', 'tls', 'dns']
    feature_cols = [f'pred_label_{p}' for p in PROTO_LIST]
    
    train_X = df_train[feature_cols].copy()
    train_y = df_train['label'].values
    test_X  = df_test[feature_cols].copy()
    test_y  = df_test['label'].values
    
    # Mirror notebook: mask out class-26 (không applicable ở đây),
    # remap anything ≥ NUM_KNOWN+1 to UNKNOWN_CLS
    train_y = np.where(train_y >= NUM_KNOWN, UNKNOWN_CLS, train_y)
    test_y  = np.where(test_y  >= NUM_KNOWN, UNKNOWN_CLS, test_y)
    
    # OneHotEncoder – same as notebook
    onehot_en = OneHotEncoder(categories='auto', handle_unknown='infrequent_if_exist')
    onehot_en.fit(train_X)
    
    train_X_oh = onehot_en.transform(train_X)
    test_X_oh  = onehot_en.transform(test_X)
    
    # ── 5.3 Train LogisticRegression (OVR, balanced) ─────────────────────────
    print("[3/6] Training LogisticRegression (OVR, class_weight=balanced)...")
    # Exact same hyperparameters as notebook Cell 4
    logreg = LogisticRegression(
        class_weight='balanced',
        max_iter=10000,
        random_state=42
    )
    
    # Train only on KNOWN classes (mask unknown from training – same as notebook
    # which masks train_y >= num_classes before fitting)
    mask_known = train_y < NUM_KNOWN
    logreg.fit(train_X_oh[mask_known], train_y[mask_known])
    
    print(f"      Classes learned: {logreg.classes_}")
    print()
    
    # ── 5.4 Get probabilities ─────────────────────────────────────────────────
    print("[4/6] Computing prediction probabilities...")
    probs_train = logreg.predict_proba(train_X_oh)
    probs_test  = logreg.predict_proba(test_X_oh)
    print()
    
    # ── 5.5 BASELINE: Global threshold (paper method) ────────────────────────
    print("[5/6] Finding thresholds...")
    
    # Global threshold – từ training set (use_train_threshold=1 trong notebook)
    best_theta_global, best_f1_train_global = find_best_global_threshold(
        probs_train, train_y, logreg.classes_
    )
    print(f"      [BASELINE] Global θ* = {best_theta_global:.2f}  "
          f"(train weighted-F1 = {best_f1_train_global:.3f})")
    
    # Per-class thresholds
    class_thresholds = find_per_class_thresholds(
        probs_train, train_y, logreg.classes_
    )
    print(f"      [IMPROVED] Per-class θ_k:")
    for cls, theta in sorted(class_thresholds.items()):
        name = LABEL_LIST[cls] if cls < len(LABEL_LIST) else f'class_{cls}'
        print(f"                 {name:20s}: θ_k = {theta:.2f}")
    print()
    
    # ── 5.6 Evaluate on test set ──────────────────────────────────────────────
    print("[6/6] Evaluating on test set...")
    
    # Baseline predictions
    preds_global = process_predictions_global(
        probs_test, logreg.classes_, threshold=best_theta_global
    )
    # Per-class predictions  
    preds_perclass = process_predictions_per_class(
        probs_test, logreg.classes_, class_thresholds
    )
    
    # ── 5.7 Results ───────────────────────────────────────────────────────────
    
    # Active classes in test set
    active_test = sorted(set(test_y.tolist()))
    target_names = [LABEL_LIST[c] if c < len(LABEL_LIST) else f'unknown'
                    for c in active_test]
    # Rename unknown
    target_names = ['censys+driftnet' if n.startswith('unknown') else n
                    for n in target_names]
    
    f1_global   = f1_score(test_y, preds_global,   average='weighted', zero_division=0)
    f1_perclass = f1_score(test_y, preds_perclass, average='weighted', zero_division=0)
    
    print()
    print("=" * 70)
    print("RESULTS – WEIGHTED AVERAGE F1-SCORE (Test Set)")
    print("=" * 70)
    print(f"  Baseline  (global θ = {best_theta_global:.2f}):  {f1_global:.4f}")
    print(f"  Improved  (per-class θ_k):        {f1_perclass:.4f}")
    delta = f1_perclass - f1_global
    pct   = (delta / f1_global) * 100 if f1_global > 0 else 0
    print(f"  Δ F1:                             {delta:+.4f} ({pct:+.2f}%)")
    print()
    
    # Per-class breakdown
    print("=" * 70)
    print("PER-CLASS F1 COMPARISON")
    print("=" * 70)
    
    report_global   = classification_report(
        test_y, preds_global,   labels=active_test,
        target_names=target_names, output_dict=True, zero_division=0
    )
    report_perclass = classification_report(
        test_y, preds_perclass, labels=active_test,
        target_names=target_names, output_dict=True, zero_division=0
    )
    
    results_rows = []
    print(f"  {'Class':<22} {'θ_global':>9} {'θ_k':>6} {'F1_global':>10} "
          f"{'F1_perclass':>12} {'ΔF1':>8} {'Support':>8}")
    print("  " + "-" * 82)
    
    for name in target_names:
        if name not in report_global:
            continue
        f1_g = report_global[name]['f1-score']
        f1_p = report_perclass[name]['f1-score']
        sup  = int(report_global[name]['support'])
        
        # Find class index for this name
        cls_idx = None
        for c in active_test:
            n = LABEL_LIST[c] if c < len(LABEL_LIST) else 'unknown'
            n = 'censys+driftnet' if n.startswith('unknown') else n
            if n == name:
                cls_idx = c
                break
        
        theta_k_str = f"{class_thresholds.get(cls_idx, -1):.2f}" if cls_idx is not None else "N/A"
        diff = f1_p - f1_g
        marker = " ↑" if diff > 0.005 else (" ↓" if diff < -0.005 else "  ")
        
        print(f"  {name:<22} {best_theta_global:>9.2f} {theta_k_str:>6} "
              f"{f1_g:>10.3f} {f1_p:>12.3f} {diff:>+8.3f}{marker}  (n={sup})")
        
        results_rows.append({
            'class': name,
            'theta_global': best_theta_global,
            'theta_k': float(theta_k_str) if theta_k_str != 'N/A' else None,
            'f1_global': f1_g,
            'f1_perclass': f1_p,
            'delta_f1': diff,
            'support': sup
        })
    
    print("  " + "-" * 82)
    print(f"  {'weighted avg':<22} {best_theta_global:>9.2f} {'—':>6} "
          f"{f1_global:>10.4f} {f1_perclass:>12.4f} {delta:>+8.4f}")
    
    # Classification reports
    print()
    print("=" * 70)
    print("CLASSIFICATION REPORT – BASELINE (Global θ)")
    print("=" * 70)
    print(classification_report(
        test_y, preds_global, labels=active_test,
        target_names=target_names, zero_division=0
    ))
    
    print("=" * 70)
    print("CLASSIFICATION REPORT – IMPROVED (Per-Class θ_k)")
    print("=" * 70)
    print(classification_report(
        test_y, preds_perclass, labels=active_test,
        target_names=target_names, zero_division=0
    ))
    
    return (
        results_rows, test_y, preds_global, preds_perclass,
        active_test, target_names, best_theta_global,
        class_thresholds, logreg, probs_test
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6. VISUALISATIONS
# ─────────────────────────────────────────────────────────────────────────────

def plot_results(results_rows, test_y, preds_global, preds_perclass,
                 active_test, target_names, best_theta_global,
                 class_thresholds, logreg, probs_test):
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle(
        "ScannerGrouper – Per-Class Threshold vs Global Threshold\n"
        "(Result Aggregation Module Improvement)",
        fontsize=14, fontweight='bold', y=0.98
    )
    
    df_res = pd.DataFrame(results_rows)
    
    # ── Plot 1: Per-class F1 comparison bar chart ─────────────────────────────
    ax1 = axes[0, 0]
    x    = np.arange(len(df_res))
    w    = 0.35
    bars1 = ax1.bar(x - w/2, df_res['f1_global'],   w, label=f'Baseline (θ={best_theta_global:.2f})',
                    color='#4C72B0', alpha=0.85)
    bars2 = ax1.bar(x + w/2, df_res['f1_perclass'], w, label='Improved (per-class θ_k)',
                    color='#DD8452', alpha=0.85)
    ax1.set_xticks(x)
    ax1.set_xticklabels(df_res['class'], rotation=40, ha='right', fontsize=8)
    ax1.set_ylabel('F1-score')
    ax1.set_title('Per-Class F1 Score: Baseline vs Improved')
    ax1.legend(fontsize=9)
    ax1.set_ylim(0, 1.05)
    ax1.grid(axis='y', alpha=0.3)
    # Annotate delta
    for i, row in df_res.iterrows():
        d = row['delta_f1']
        color = 'green' if d > 0.01 else ('red' if d < -0.01 else 'gray')
        ax1.annotate(f'{d:+.2f}',
                     xy=(i + w/2, row['f1_perclass'] + 0.01),
                     fontsize=7, color=color, ha='center')
    
    # ── Plot 2: Per-class threshold values ────────────────────────────────────
    ax2 = axes[0, 1]
    known_rows = df_res[df_res['theta_k'].notna()].copy()
    colors_bar = ['#2ecc71' if t < best_theta_global - 0.05
                  else '#e74c3c' if t > best_theta_global + 0.05
                  else '#95a5a6' for t in known_rows['theta_k']]
    bars3 = ax2.bar(range(len(known_rows)), known_rows['theta_k'],
                    color=colors_bar, alpha=0.85, label='Per-class θ_k')
    ax2.axhline(y=best_theta_global, color='navy', linestyle='--', linewidth=2,
                label=f'Global θ = {best_theta_global:.2f}')
    ax2.set_xticks(range(len(known_rows)))
    ax2.set_xticklabels(known_rows['class'], rotation=40, ha='right', fontsize=8)
    ax2.set_ylabel('Threshold Value')
    ax2.set_title('Per-Class Thresholds θ_k vs Global θ')
    ax2.legend(fontsize=9)
    ax2.set_ylim(0, 1.05)
    ax2.grid(axis='y', alpha=0.3)
    green_patch = mpatches.Patch(color='#2ecc71', label=f'θ_k < θ_global (more permissive)')
    red_patch   = mpatches.Patch(color='#e74c3c', label=f'θ_k > θ_global (more strict)')
    gray_patch  = mpatches.Patch(color='#95a5a6', label='θ_k ≈ θ_global')
    ax2.legend(handles=[green_patch, red_patch, gray_patch], fontsize=8, loc='upper right')
    
    # ── Plot 3: Confusion matrix – Baseline ──────────────────────────────────
    ax3 = axes[1, 0]
    cm_global = confusion_matrix(test_y, preds_global, labels=active_test)
    # Normalize
    cm_global_norm = cm_global.astype(float) / (cm_global.sum(axis=1, keepdims=True) + 1e-9)
    sns.heatmap(cm_global_norm, ax=ax3,
                xticklabels=target_names, yticklabels=target_names,
                cmap='Blues', fmt='.2f', annot=True, annot_kws={'size': 7},
                cbar=False)
    ax3.set_title(f'Confusion Matrix – Baseline (θ={best_theta_global:.2f})')
    ax3.set_xlabel('Predicted', fontsize=9)
    ax3.set_ylabel('True',      fontsize=9)
    ax3.tick_params(axis='x', labelsize=7, rotation=40)
    ax3.tick_params(axis='y', labelsize=7, rotation=0)
    
    # ── Plot 4: Confusion matrix – Improved ──────────────────────────────────
    ax4 = axes[1, 1]
    cm_perclass = confusion_matrix(test_y, preds_perclass, labels=active_test)
    cm_perclass_norm = cm_perclass.astype(float) / (cm_perclass.sum(axis=1, keepdims=True) + 1e-9)
    sns.heatmap(cm_perclass_norm, ax=ax4,
                xticklabels=target_names, yticklabels=target_names,
                cmap='Oranges', fmt='.2f', annot=True, annot_kws={'size': 7},
                cbar=False)
    ax4.set_title('Confusion Matrix – Improved (Per-Class θ_k)')
    ax4.set_xlabel('Predicted', fontsize=9)
    ax4.set_ylabel('True',      fontsize=9)
    ax4.tick_params(axis='x', labelsize=7, rotation=40)
    ax4.tick_params(axis='y', labelsize=7, rotation=0)
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path = './outputs/per_class_threshold_results.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n[SAVED] Figure → {out_path}")
    plt.close()
    
    # ── Plot 5: Threshold sensitivity analysis ────────────────────────────────
    fig2, ax5 = plt.subplots(figsize=(9, 5))
    thresholds_range = np.arange(0.0, 1.01, 0.05)
    f1_global_curve = []
    for t in thresholds_range:
        preds_t = process_predictions_global(
            probs_test, logreg.classes_, threshold=t
        )
        f1_global_curve.append(
            f1_score(test_y, preds_t, average='weighted', zero_division=0)
        )
    
    ax5.plot(thresholds_range, f1_global_curve, 'b-o', markersize=4,
             label='Global threshold (varying θ)', linewidth=2)
    ax5.axvline(x=best_theta_global, color='blue', linestyle='--', alpha=0.7,
                label=f'Best global θ* = {best_theta_global:.2f}')
    
    f1_pc = f1_score(test_y, preds_perclass, average='weighted', zero_division=0)
    ax5.axhline(y=f1_pc, color='orange', linestyle='-', linewidth=2.5,
                label=f'Per-class θ_k (fixed, F1={f1_pc:.3f})')
    
    ax5.set_xlabel('Global Threshold θ', fontsize=11)
    ax5.set_ylabel('Weighted F1-score (Test)', fontsize=11)
    ax5.set_title('Threshold Sensitivity: Global vs Per-Class\n'
                  '(replicate Figure analogous to Fig 4 in paper)', fontsize=11)
    ax5.legend(fontsize=10)
    ax5.grid(alpha=0.3)
    ax5.set_ylim(0, 1.05)
    
    out_path2 = './outputs/threshold_sensitivity.png'
    plt.savefig(out_path2, dpi=150, bbox_inches='tight')
    print(f"[SAVED] Figure → {out_path2}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# 7. SAVE SUMMARY CSV
# ─────────────────────────────────────────────────────────────────────────────

def save_summary_csv(results_rows, best_theta_global, f1_global, f1_perclass):
    df = pd.DataFrame(results_rows)
    df['dataset'] = 'SelfDeploy24 (synthetic)'
    df['method_baseline'] = f'global_theta_{best_theta_global:.2f}'
    df['method_improved'] = 'per_class_theta_k'
    df['weighted_f1_global']   = f1_global
    df['weighted_f1_perclass'] = f1_perclass
    df['weighted_delta_f1']    = f1_perclass - f1_global
    
    out = './outputs/per_class_threshold_summary.csv'
    df.to_csv(out, index=False, float_format='%.4f')
    print(f"[SAVED] CSV   → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import os
    os.makedirs('./outputs', exist_ok=True)
    
    (results_rows, test_y, preds_global, preds_perclass,
     active_test, target_names, best_theta_global,
     class_thresholds, logreg, probs_test) = run_experiment()
    
    f1_global   = f1_score(test_y, preds_global,   average='weighted', zero_division=0)
    f1_perclass = f1_score(test_y, preds_perclass, average='weighted', zero_division=0)
    
    plot_results(
        results_rows, test_y, preds_global, preds_perclass,
        active_test, target_names, best_theta_global,
        class_thresholds, logreg, probs_test
    )
    save_summary_csv(results_rows, best_theta_global, f1_global, f1_perclass)
    
    print()
    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Baseline  (global θ = {best_theta_global:.2f}): weighted F1 = {f1_global:.4f}")
    print(f"  Improved  (per-class θ_k):        weighted F1 = {f1_perclass:.4f}")
    print(f"  Improvement: {(f1_perclass - f1_global) / f1_global * 100:+.2f}%")
    print()
    print("FILES:")
    print("  per_class_threshold_results.png  – bar charts + confusion matrices")
    print("  threshold_sensitivity.png        – sensitivity curve")
    print("  per_class_threshold_summary.csv  – per-class numbers")
    print("=" * 70)