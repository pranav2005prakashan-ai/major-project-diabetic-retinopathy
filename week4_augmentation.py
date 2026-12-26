"""
Week 4 Assignment - Data Augmentation & Class Imbalance Balancing
=================================================================
Task:  Class distribution entropy is 0.8.
       Perform data augmentation and balance the class imbalance in training.

Steps:
  1. Compute class distribution & entropy (BEFORE)
  2. Augment minority classes until all classes are equal
  3. Compute class distribution & entropy (AFTER)
  4. Save augmented images to disk
  5. Plot before/after comparison charts
"""

import os
import sys
# Force UTF-8 output on Windows to avoid cp1252 errors
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")               # headless – no GUI window needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.stats import entropy as scipy_entropy

# ── Paths ────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
CSV_PATH   = os.path.join(BASE_DIR, "data", "raw", "train.csv")
IMG_DIR    = os.path.join(BASE_DIR, "data", "raw", "train_images")
AUG_DIR    = os.path.join(BASE_DIR, "data", "augmented")        # saved augmented images
OUT_CSV    = os.path.join(BASE_DIR, "data", "augmented_train.csv")
PLOT_PATH  = os.path.join(BASE_DIR, "data", "week4_augmentation_report.png")

os.makedirs(AUG_DIR, exist_ok=True)

# ── Class Info ───────────────────────────────────────────────────
CLASS_NAMES = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR",
}
CLASS_COLORS = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c", "#9b59b6"]
TARGET_COUNT = 1434   # balance all classes to the majority class count

# ── Augmentation parameters ──────────────────────────────────────
AUG_PARAMS = {
    "rotation_range"    : 360,    # retinal images are rotationally symmetric
    "horizontal_flip"   : True,
    "vertical_flip"     : True,
    "brightness_delta"  : 0.25,   # ±25% brightness
    "zoom_range"        : 0.10,   # ±10% zoom
    "shift_range"       : 0.05,   # ±5% translation
}

np.random.seed(42)


# ═══════════════════════════════════════════════════════════════════
# SECTION 1 — Entropy Calculation
# ═══════════════════════════════════════════════════════════════════
def class_entropy(counts: np.ndarray) -> float:
    """
    Normalized Shannon entropy of a class distribution.
    H_norm = H / H_max  where H_max = log2(num_classes)
    Result = 1.0 for perfectly balanced, < 1.0 for imbalanced.
    """
    probs = counts / counts.sum()
    H     = scipy_entropy(probs, base=2)          # Shannon entropy
    H_max = np.log2(len(counts))                  # maximum possible entropy
    return H / H_max


# ═══════════════════════════════════════════════════════════════════
# SECTION 2 — Single-image Augmentation
# ═══════════════════════════════════════════════════════════════════
def augment_image(img: np.ndarray) -> np.ndarray:
    """
    Apply a random combination of augmentations to one image.
    img : uint8 BGR/RGB array (H x W x 3)
    """
    h, w = img.shape[:2]

    # 1. Random rotation (0–360°)
    angle  = np.random.uniform(0, 360)
    M      = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img    = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

    # 2. Random horizontal / vertical flip
    if np.random.rand() > 0.5:
        img = cv2.flip(img, 1)    # horizontal
    if np.random.rand() > 0.5:
        img = cv2.flip(img, 0)    # vertical

    # 3. Random brightness adjustment
    delta   = np.random.uniform(-AUG_PARAMS["brightness_delta"],
                                  AUG_PARAMS["brightness_delta"])
    img_f   = img.astype(np.float32) / 255.0
    img_f   = np.clip(img_f + delta, 0, 1)
    img     = (img_f * 255).astype(np.uint8)

    # 4. Random zoom (crop + resize)
    zoom    = np.random.uniform(-AUG_PARAMS["zoom_range"], AUG_PARAMS["zoom_range"])
    crop_h  = int(h * (1 - abs(zoom)))
    crop_w  = int(w * (1 - abs(zoom)))
    y_off   = (h - crop_h) // 2
    x_off   = (w - crop_w) // 2
    img     = img[y_off:y_off+crop_h, x_off:x_off+crop_w]
    img     = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

    # 5. Random translation (shift)
    tx  = int(np.random.uniform(-AUG_PARAMS["shift_range"],
                                  AUG_PARAMS["shift_range"]) * w)
    ty  = int(np.random.uniform(-AUG_PARAMS["shift_range"],
                                  AUG_PARAMS["shift_range"]) * h)
    M_t = np.float32([[1, 0, tx], [0, 1, ty]])
    img = cv2.warpAffine(img, M_t, (w, h), borderMode=cv2.BORDER_REFLECT)

    return img


# ═══════════════════════════════════════════════════════════════════
# SECTION 3 — Augment minority classes
# ═══════════════════════════════════════════════════════════════════
def augment_and_balance(df: pd.DataFrame, target: int) -> pd.DataFrame:
    """
    For each class with count < target, generate augmented images
    and save them to AUG_DIR. Returns an extended DataFrame.
    """
    new_rows = []
    class_counts = df["diagnosis"].value_counts().sort_index()

    for cls in range(5):
        existing   = class_counts.get(cls, 0)
        needed     = target - existing
        class_df   = df[df["diagnosis"] == cls].reset_index(drop=True)

        print(f"\n[Class {cls}] {CLASS_NAMES[cls]}")
        print(f"  Existing : {existing}")
        print(f"  Needed   : {max(needed, 0)}")

        if needed <= 0:
            print(f"  → Already at or above target. Skipping.")
            continue

        # cycle through existing images to generate 'needed' augmented copies
        generated = 0
        idx       = 0
        while generated < needed:
            row      = class_df.iloc[idx % len(class_df)]
            img_path = os.path.join(IMG_DIR, row["id_code"] + ".png")
            if not os.path.exists(img_path):
                img_path = os.path.join(IMG_DIR, row["id_code"] + ".jpg")
            if not os.path.exists(img_path):
                idx += 1
                continue

            img     = cv2.imread(img_path)
            aug_img = augment_image(img)

            # Save
            new_id   = f"aug_cls{cls}_{generated:05d}"
            save_path = os.path.join(AUG_DIR, new_id + ".png")
            cv2.imwrite(save_path, aug_img)

            new_rows.append({"id_code": new_id, "diagnosis": cls, "augmented": True})
            generated += 1
            idx       += 1

            if generated % 100 == 0 or generated == needed:
                print(f"  → Generated {generated}/{needed}", end="\r")

        print(f"  ✓ Done — generated {generated} augmented images")

    aug_df = pd.DataFrame(new_rows)
    df["augmented"] = False
    return pd.concat([df, aug_df], ignore_index=True)


# ═══════════════════════════════════════════════════════════════════
# SECTION 4 — Plotting
# ═══════════════════════════════════════════════════════════════════
def make_report(before_counts, after_counts, entropy_before, entropy_after, sample_imgs):
    """
    Generate a comprehensive 3-row visual report:
    Row 1 — Before / After bar charts + entropy gauge
    Row 2 — Augmentation sample images
    Row 3 — Summary table
    """
    fig = plt.figure(figsize=(18, 14), facecolor="#0a0e1a")
    gs  = gridspec.GridSpec(3, 3, figure=fig,
                            hspace=0.45, wspace=0.35,
                            height_ratios=[1, 1, 0.45])

    txt_kw   = dict(color="white")
    title_kw = dict(color="#4fc3f7", fontweight="bold", fontsize=11)

    # ── Header ────────────────────────────────────────────────────
    fig.text(0.5, 0.97,
             "Week 4 — Data Augmentation & Class Imbalance Balancing",
             ha="center", va="top", fontsize=16, fontweight="bold",
             color="#4fc3f7")
    fig.text(0.5, 0.94,
             "APTOS 2019 Diabetic Retinopathy Dataset  |  EfficientNetB3 Project",
             ha="center", va="top", fontsize=10, color="#7a9cc0")

    cls_labels = [f"G{i}\n{CLASS_NAMES[i].split()[0]}" for i in range(5)]
    x          = np.arange(5)
    bar_kw     = dict(width=0.55, edgecolor="none", zorder=3)

    # ── (0,0) Before bar chart ────────────────────────────────────
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor("#0d1526")
    bars = ax1.bar(x, before_counts, color=CLASS_COLORS, **bar_kw)
    ax1.set_xticks(x); ax1.set_xticklabels(cls_labels, fontsize=8, color="white")
    ax1.set_ylabel("Sample Count", color="white", fontsize=9)
    ax1.set_title("BEFORE Augmentation", **title_kw)
    ax1.tick_params(colors="white"); ax1.spines[:].set_color("#1a3a6a")
    ax1.set_ylim(0, max(before_counts) * 1.25)
    for bar, val in zip(bars, before_counts):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                 str(val), ha="center", va="bottom", fontsize=8, color="white")
    ax1.axhline(TARGET_COUNT, color="#ff6b6b", linewidth=1.2,
                linestyle="--", alpha=0.7, label=f"Target = {TARGET_COUNT}")
    ax1.legend(fontsize=8, labelcolor="white",
               facecolor="#0d1526", edgecolor="#1a3a6a")
    ax1.grid(axis="y", color="#1a3a6a", linewidth=0.5, alpha=0.5)

    # ── (0,1) After bar chart ─────────────────────────────────────
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor("#0d1526")
    bars2 = ax2.bar(x, after_counts, color=CLASS_COLORS, **bar_kw)
    ax2.set_xticks(x); ax2.set_xticklabels(cls_labels, fontsize=8, color="white")
    ax2.set_ylabel("Sample Count", color="white", fontsize=9)
    ax2.set_title("AFTER Augmentation", **title_kw)
    ax2.tick_params(colors="white"); ax2.spines[:].set_color("#1a3a6a")
    ax2.set_ylim(0, max(after_counts) * 1.25)
    for bar, val in zip(bars2, after_counts):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
                 str(val), ha="center", va="bottom", fontsize=8, color="white")
    ax2.grid(axis="y", color="#1a3a6a", linewidth=0.5, alpha=0.5)

    # ── (0,2) Entropy gauge / comparison ─────────────────────────
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.set_facecolor("#0d1526"); ax3.axis("off")
    ax3.set_title("Entropy Comparison", **title_kw)

    # Gauge bars
    bar_before = ax3.barh([1], [entropy_before], color="#e84040",
                          height=0.35, left=0)
    bar_after  = ax3.barh([0], [entropy_after],  color="#00c896",
                          height=0.35, left=0)
    ax3.set_xlim(0, 1.15)
    ax3.text(entropy_before + 0.02, 1, f"{entropy_before:.4f}",
             va="center", color="#e84040", fontweight="bold", fontsize=11)
    ax3.text(entropy_after  + 0.02, 0, f"{entropy_after:.4f}",
             va="center", color="#00c896", fontweight="bold", fontsize=11)
    ax3.set_yticks([0, 1])
    ax3.set_yticklabels(["After", "Before"], color="white", fontsize=10)
    ax3.axvline(1.0, color="#4fc3f7", linewidth=1, linestyle="--", alpha=0.6)
    ax3.text(1.02, 0.5, "Max\n(1.0)", color="#4fc3f7", fontsize=7.5,
             va="center", ha="left")
    ax3.set_xlabel("Normalized Entropy", color="white", fontsize=9)
    ax3.tick_params(colors="white")
    ax3.spines[:].set_color("#1a3a6a")

    # Big numbers
    ax3.text(0.5, -0.7, f"▲ {entropy_after - entropy_before:+.4f}",
             transform=ax3.transData, ha="center",
             color="#00c896", fontsize=13, fontweight="bold")
    ax3.text(0.5, -1.05, "Entropy Improvement",
             transform=ax3.transData, ha="center",
             color="#7a9cc0", fontsize=8)

    # ── Row 1: Pie charts before / after ─────────────────────────
    ax4 = fig.add_subplot(gs[1, 0])
    ax4.set_facecolor("#0d1526")
    wedges, texts, autotexts = ax4.pie(
        before_counts, labels=cls_labels, colors=CLASS_COLORS,
        autopct="%1.1f%%", startangle=90,
        textprops={"color":"white","fontsize":8},
        pctdistance=0.75
    )
    for at in autotexts: at.set_fontsize(7.5)
    ax4.set_title("Class % BEFORE", **title_kw)

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.set_facecolor("#0d1526")
    wedges2, texts2, autotexts2 = ax5.pie(
        after_counts, labels=cls_labels, colors=CLASS_COLORS,
        autopct="%1.1f%%", startangle=90,
        textprops={"color":"white","fontsize":8},
        pctdistance=0.75
    )
    for at in autotexts2: at.set_fontsize(7.5)
    ax5.set_title("Class % AFTER", **title_kw)

    # ── Augmentation Technique list ───────────────────────────────
    ax6 = fig.add_subplot(gs[1, 2])
    ax6.set_facecolor("#0d1526"); ax6.axis("off")
    ax6.set_title("Augmentation Techniques", **title_kw)
    techniques = [
        ("🔄", "Random Rotation",    "0° – 360°"),
        ("↔️", "Horizontal Flip",    "p = 0.5"),
        ("↕️", "Vertical Flip",      "p = 0.5"),
        ("☀️", "Brightness Jitter",  "± 25%"),
        ("🔍", "Random Zoom",        "± 10%"),
        ("↗️", "Translation Shift",  "± 5%"),
    ]
    for i, (icon, name, val) in enumerate(techniques):
        y_pos = 0.85 - i * 0.14
        ax6.text(0.05, y_pos, f"{icon} {name}", transform=ax6.transAxes,
                 color="white", fontsize=9.5, va="center")
        ax6.text(0.75, y_pos, val, transform=ax6.transAxes,
                 color="#4fc3f7", fontsize=9, va="center",
                 fontfamily="monospace")

    # ── Summary Table ─────────────────────────────────────────────
    ax7 = fig.add_subplot(gs[2, :])
    ax7.set_facecolor("#0a0e1a"); ax7.axis("off")

    col_labels = ["Class", "Grade", "Before", "After", "Added", "% Change"]
    table_data = []
    for i in range(5):
        added   = after_counts[i] - before_counts[i]
        pct_chg = (added / before_counts[i]) * 100 if before_counts[i] > 0 else 0
        table_data.append([
            CLASS_NAMES[i],
            f"Grade {i}",
            str(before_counts[i]),
            str(after_counts[i]),
            f"+{added}",
            f"+{pct_chg:.1f}%"
        ])
    table_data.append([
        "TOTAL", "—",
        str(sum(before_counts)),
        str(sum(after_counts)),
        f"+{sum(after_counts) - sum(before_counts)}",
        f"+{((sum(after_counts)/sum(before_counts))-1)*100:.1f}%"
    ])

    tbl = ax7.table(
        cellText=table_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center"
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 1.8)

    header_color = "#1565c0"
    row_colors   = ["#0d1f3a", "#0a1628"]
    total_color  = "#1a3a2a"

    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor("#1a3a6a")
        if row == 0:
            cell.set_facecolor(header_color)
            cell.set_text_props(color="white", fontweight="bold")
        elif row == len(table_data):
            cell.set_facecolor(total_color)
            cell.set_text_props(color="#00c896", fontweight="bold")
        else:
            cell.set_facecolor(row_colors[row % 2])
            cell.set_text_props(color="white")

    # Entropy summary line
    fig.text(0.5, 0.03,
             f"Entropy BEFORE: {entropy_before:.4f}   →   Entropy AFTER: {entropy_after:.4f}"
             f"   |   Improvement: {entropy_after - entropy_before:+.4f}   |   "
             f"Total samples: {sum(before_counts)} → {sum(after_counts)}",
             ha="center", fontsize=10, color="#7a9cc0")

    plt.savefig(PLOT_PATH, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n[✓] Report saved → {PLOT_PATH}")


# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("  Week 4 — Data Augmentation & Class Balancing")
    print("=" * 60)

    # ── Load CSV ──────────────────────────────────────────────────
    if not os.path.exists(CSV_PATH):
        print(f"[ERROR] CSV not found: {CSV_PATH}")
        sys.exit(1)

    df = pd.read_csv(CSV_PATH)
    print(f"\n[INFO] Loaded {len(df)} records from train.csv")

    # ── BEFORE stats ──────────────────────────────────────────────
    counts_before = np.array([
        len(df[df["diagnosis"] == c]) for c in range(5)
    ])
    H_before = class_entropy(counts_before)

    print("\n── Class Distribution BEFORE Augmentation ──")
    for i, (name, cnt) in enumerate(zip(CLASS_NAMES.values(), counts_before)):
        bar = "█" * int(cnt / 30)
        print(f"  Grade {i} | {name:<20} | {cnt:>5} | {bar}")
    print(f"\n  Normalized Shannon Entropy (H): {H_before:.4f}")
    print(f"  → Imbalanced distribution (H < 1.0 means unequal classes)")

    # ── Augment ───────────────────────────────────────────────────
    print(f"\n── Augmenting minority classes to TARGET = {TARGET_COUNT} ──")
    df_augmented = augment_and_balance(df, TARGET_COUNT)

    # Save augmented CSV
    df_augmented.to_csv(OUT_CSV, index=False)
    print(f"\n[✓] Augmented CSV saved → {OUT_CSV}")

    # ── AFTER stats ───────────────────────────────────────────────
    counts_after = np.array([
        len(df_augmented[df_augmented["diagnosis"] == c]) for c in range(5)
    ])
    H_after = class_entropy(counts_after)

    print("\n── Class Distribution AFTER Augmentation ──")
    for i, (name, cnt) in enumerate(zip(CLASS_NAMES.values(), counts_after)):
        bar = "█" * int(cnt / 30)
        print(f"  Grade {i} | {name:<20} | {cnt:>5} | {bar}")
    print(f"\n  Normalized Shannon Entropy (H): {H_after:.4f}")
    print(f"  → {'Perfectly balanced (H ≈ 1.0)' if H_after > 0.99 else 'Improved balance'}")

    # ── Summary ───────────────────────────────────────────────────
    print("\n── Summary ──")
    print(f"  Entropy BEFORE : {H_before:.4f}")
    print(f"  Entropy AFTER  : {H_after:.4f}")
    print(f"  Improvement    : {H_after - H_before:+.4f}")
    print(f"  Total images   : {counts_before.sum()} → {counts_after.sum()}")
    print(f"  New augmented  : {counts_after.sum() - counts_before.sum()}")
    print(f"  Saved to       : {AUG_DIR}")

    # ── Plot Report ───────────────────────────────────────────────
    print("\n── Generating visual report ──")
    make_report(counts_before, counts_after, H_before, H_after, sample_imgs=None)

    print("\n" + "=" * 60)
    print("  Week 4 Assignment COMPLETE ✓")
    print("=" * 60)
    print(f"\n  Report PNG → {PLOT_PATH}")
    print(f"  Augmented CSV → {OUT_CSV}")
    print(f"  Augmented images → {AUG_DIR}")


if __name__ == "__main__":
    main()
