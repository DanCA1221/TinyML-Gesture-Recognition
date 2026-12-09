import glob
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Output folder for generated table PNGs and summary CSVs
OUTPUT_DIR = "analysis_tables"

# Human-readable labels for your current sweep (any new result12.csv+ will auto-label)
VARIANT_LABELS = {
    "results.csv":  "Base (48x48, 3L, Gray, 16-32-32)",
    "result1.csv":  "1: 32x32 Resolution",
    "result2.csv":  "2: 64x64 Resolution",
    "result3.csv":  "3: 2 Conv Layers",
    "result4.csv":  "4: 4 Conv Layers",
    "result5.csv":  "5: RGB (3-Channel)",
    "result6.csv":  "6: Slim Filters (8-16-16)",
    "result7.csv":  "7: Wide Filters (32-64-64)",
    "result8.csv":  "8: 5x5 Kernel (L1 Only)",
    "result9.csv":  "9: 5x5 Kernel (All Layers)",
    "result10.csv": "10: L2 Stride-2 (No MaxPool)",
    "result11.csv": "11: L1 Stride-1 + MaxPool",
    "result12.csv": "12: Final Model Test 1",
    "result13.csv": "13: Final Model Test 2"
    
}

# The 6 target metrics: (csv_column, display_title, unit, decimal_places, higher_is_better)
METRICS = [
    ("fp32_tflite_kb",     "Normal (FP32) Model Size",       "KB", 2, False),
    ("int8_tflite_kb",     "Quantized (INT8) Model Size",    "KB", 2, False),
    ("fp32_test_acc_pct",  "Normal (FP32) Test Accuracy",    "%",  2, True),
    ("int8_test_acc_pct",  "Quantized (INT8) Test Accuracy", "%",  2, True),
    ("est_peak_sram_kb",   "Estimated Peak Activation SRAM", "KB", 2, False),
    ("pc_int8_latency_ms", "INT8 Inference Latency",         "ms", 3, False),
]


def discover_csv_files():
    """Find results.csv and all result#.csv files in natural numeric order."""
    files = []
    if os.path.exists("results.csv"):
        files.append("results.csv")

    numbered = []
    for path in glob.glob("result*.csv"):
        name = os.path.basename(path)
        match = re.fullmatch(r"result(\d+)\.csv", name)
        if match:
            numbered.append((int(match.group(1)), name))

    numbered.sort(key=lambda x: x[0])
    files.extend([name for _, name in numbered])
    return files


def build_metric_summary(csv_files, col, decimals):
    """Compute N, Mean, Std, Median, Min, Max, and Delta vs Base for one metric."""
    rows = []
    base_mean = None

    for fname in csv_files:
        df = pd.read_csv(fname)
        if col not in df.columns:
            continue

        vals = df[col].dropna().astype(float)
        n = len(vals)
        mean_val = vals.mean()
        std_val = vals.std(ddof=1) if n > 1 else 0.0
        med_val = vals.median()
        min_val = vals.min()
        max_val = vals.max()

        if fname == "results.csv":
            base_mean = mean_val

        rows.append({
            "File": fname,
            "Model Variant": VARIANT_LABELS.get(fname, fname.replace(".csv", "")),
            "N": n,
            "Mean": mean_val,
            "Std": std_val,
            "Median": med_val,
            "Min": min_val,
            "Max": max_val,
        })

    summary_df = pd.DataFrame(rows)

    # Add Delta vs. Baseline column
    if base_mean is not None:
        summary_df["Delta vs Base"] = summary_df["Mean"] - base_mean
    else:
        summary_df["Delta vs Base"] = np.nan

    return summary_df


def save_table_image(summary_df, col, title, unit, decimals, higher_is_better):
    """Render a clean, publication-ready table PNG using Matplotlib."""
    display_df = summary_df[["Model Variant", "N", "Mean", "Std", "Median", "Min", "Max", "Delta vs Base"]].copy()

    # Format numbers for display
    fmt = f"{{:.{decimals}f}}"
    for c in ["Mean", "Std", "Median", "Min", "Max"]:
        display_df[c] = display_df[c].map(lambda x: fmt.format(x))

    display_df["Delta vs Base"] = summary_df["Delta vs Base"].map(
        lambda x: "—" if pd.isna(x) or abs(x) < 1e-9 else f"{x:+.{decimals}f}"
    )
    # Mark baseline row's delta explicitly as "—"
    if "results.csv" in summary_df["File"].values:
        base_idx = summary_df.index[summary_df["File"] == "results.csv"][0]
        display_df.loc[base_idx, "Delta vs Base"] = "—"

    # Identify the best Mean value to highlight in bold
    best_mean = summary_df["Mean"].max() if higher_is_better else summary_df["Mean"].min()
    best_rows = set(summary_df.index[np.isclose(summary_df["Mean"], best_mean)])

    # Figure sizing scales with row count
    n_rows = len(display_df)
    fig_height = max(3.2, 0.42 * n_rows + 1.4)
    fig, ax = plt.subplots(figsize=(12.5, fig_height))
    ax.axis("off")

    col_widths = [0.30, 0.05, 0.10, 0.09, 0.10, 0.10, 0.10, 0.13]
    table = ax.table(
        cellText=display_df.values,
        colLabels=display_df.columns,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.45)

    # Style header and rows
    for (row_idx, col_idx), cell in table.get_celld().items():
        cell.set_edgecolor("#CCCCCC")
        cell.set_linewidth(0.7)

        if row_idx == 0:
            # Header row
            cell.set_facecolor("#222222")
            cell.set_text_props(color="white", weight="bold")
        else:
            data_idx = row_idx - 1
            # Left-align model variant names
            if col_idx == 0:
                cell.set_text_props(ha="left")

            # Subtle row shading (highlight baseline slightly)
            if summary_df.loc[data_idx, "File"] == "results.csv":
                cell.set_facecolor("#EAEAEA")
            elif data_idx % 2 == 1:
                cell.set_facecolor("#F7F7F7")
            else:
                cell.set_facecolor("white")

            # Bold the best-performing Mean cell(s)
            if data_idx in best_rows and col_idx == 2:
                cell.set_text_props(weight="bold")

    direction_note = "Higher is better" if higher_is_better else "Lower is better"
    ax.set_title(
        f"{title} ({unit})  —  {direction_note}",
        fontsize=12.5,
        fontweight="bold",
        pad=12,
    )

    plt.tight_layout()
    out_png = os.path.join(OUTPUT_DIR, f"table_{col}.png")
    plt.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close()
    print(f"Saved table image: {out_png}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    csv_files = discover_csv_files()

    if not csv_files:
        print("No results.csv or result#.csv files found in this directory.")
        return

    print(f"Found {len(csv_files)} CSV files: {', '.join(csv_files)}\n")

    for col, title, unit, decimals, higher_is_better in METRICS:
        summary_df = build_metric_summary(csv_files, col, decimals)

        # Save numeric summary CSV
        out_csv = os.path.join(OUTPUT_DIR, f"summary_{col}.csv")
        summary_df.to_csv(out_csv, index=False, float_format=f"%.{decimals}f")

        # Save visual table PNG
        save_table_image(summary_df, col, title, unit, decimals, higher_is_better)

    print(f"\nDone! All tables and summary CSVs saved to '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()