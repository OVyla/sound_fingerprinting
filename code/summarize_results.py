import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "output" / "reports"
FIGURES_DIR = PROJECT_ROOT / "output" / "figures"


def metrics_at_threshold(df, thresh):
    in_db = df[df["ground_truth_id"].notna()]
    out_db = df[df["ground_truth_id"].isna()]

    fpr = float((out_db["score"] >= thresh).mean())
    correct = (in_db["top_candidate_id"] == in_db["ground_truth_id"]) & (in_db["score"] >= thresh)
    acc = float(correct.mean())
    return fpr, acc


def calibrate_threshold(df_dev, max_fpr=0.01):
    out_db = df_dev[df_dev["ground_truth_id"].isna()]
    max_score = int(df_dev["score"].max())

    for thresh in range(1, max_score + 2):
        fpr = float((out_db["score"] >= thresh).mean())
        if fpr <= max_fpr:
            return thresh
    return max_score + 1


def load_runs():
    rows = []
    out_scores_by_k = {}

    for json_path in sorted(REPORTS_DIR.glob("output_*.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        cfg = data.get("config", {})
        csv_path = json_path.with_name(f"{json_path.stem}_all.csv")

        if data.get("dataset", {}).get("songs_indexed", 0) < 1000:
            continue
        if cfg.get("hop_length") != 256 or not csv_path.exists():
            continue

        df = pd.read_csv(
            csv_path,
            dtype={"song_id": str, "ground_truth_id": str, "predicted_id": str, "top_candidate_id": str},
        )
        df_dev = df[df["split"] == "dev"]
        df_test = df[df["split"] == "test"]

        # Calibrem el llindar a dev (FPR <= 1%) i avaluem a test
        thresh = calibrate_threshold(df_dev, max_fpr=0.01)
        test_fpr, test_acc = metrics_at_threshold(df_test, thresh)
        fix_fpr, fix_acc = metrics_at_threshold(df_test, 7)

        k = int(cfg["quant_bits_f"])
        exp = data.get("experiment", "")
        if exp in ("quantization", "definitive_baseline"):
            out_scores_by_k[k] = df_test[df_test["ground_truth_id"].isna()]["score"].to_numpy()

        m = data["metrics"]
        rows.append({
            "file": json_path.name,
            "experiment": exp,
            "index_type": cfg.get("index_type", "dict"),
            "k": k,
            "fan_out": int(cfg.get("fan_out", 5)),
            "peaks_per_sec": float(cfg.get("peaks_per_sec", 15.0)),
            "unique_keys": m["unique_keys"],
            "total_postings": m["total_postings"],
            "mem_mb": m["mem_size_mb"],
            "disk_mb": m["disk_size_mb"],
            "match_ms": float(df_test["match_latency_ms"].mean()),
            "acc_7": fix_acc * 100.0,
            "fpr_7": fix_fpr * 100.0,
            "thresh": thresh,
            "test_acc": test_acc * 100.0,
            "test_fpr": test_fpr * 100.0,
        })

    return pd.DataFrame(rows), out_scores_by_k


def get_curve(df, experiment, col, ascending=True):
    sub = df[df["experiment"].isin([experiment, "definitive_baseline", "baseline"])]
    sub = sub.sort_values("file").drop_duplicates(subset=[col], keep="last")
    return sub.sort_values(col, ascending=ascending).reset_index(drop=True)


def save_summary_table(base, df_quant, df_fo, df_pps, df_compact, df_comb):
    base_mem = float(base["mem_mb"])
    entries = [("Baseline", "dict (k=9, F=5, pps=15)", base)]

    for _, r in df_quant.iterrows():
        if r["k"] != 9:
            entries.append(("Strategy 1: Quantization", f"k={int(r['k'])}", r))

    for _, r in df_fo.iterrows():
        if r["fan_out"] != 5:
            entries.append(("Strategy 2a: Fan-out", f"F={int(r['fan_out'])}", r))

    for _, r in df_pps.iterrows():
        if r["peaks_per_sec"] != 15.0:
            entries.append(("Strategy 2b: Peak Density", f"pps={int(r['peaks_per_sec'])}", r))

    for _, r in df_compact.iterrows():
        if r["index_type"] != "dict":
            name = "compact (uncompressed)" if r["index_type"] == "compact_uncompressed" else "compact (zlib)"
            entries.append(("Strategy 3: Compact Arrays", name, r))

    for _, r in df_comb.sort_values("peaks_per_sec", ascending=False).iterrows():
        if r["peaks_per_sec"] != 15.0:
            entries.append(("Combined (2b + 3)", f"compact + pps={int(r['peaks_per_sec'])}", r))

    table_rows = []
    for strategy, config_name, r in entries:
        table_rows.append({
            "Strategy": strategy,
            "Config": config_name,
            "Postings": int(r["total_postings"]),
            "Unique_Keys": int(r["unique_keys"]),
            "RAM_MB": round(float(r["mem_mb"]), 2),
            "Compression_x": round(base_mem / float(r["mem_mb"]), 1),
            "Disk_MB": round(float(r["disk_mb"]), 2),
            "Threshold": int(r["thresh"]),
            "Test_Acc_%": round(float(r["test_acc"]), 2),
            "Test_FPR_%": round(float(r["test_fpr"]), 2),
            "Match_ms": round(float(r["match_ms"]), 2),
        })

    df_summary = pd.DataFrame(table_rows)
    csv_path = REPORTS_DIR / "summary_results.csv"
    md_path = REPORTS_DIR / "summary_results.md"
    df_summary.to_csv(csv_path, index=False)

    # Taula en Markdown per posar directament a l'informe
    lines = [
        "| Strategy | Configuration | Postings | Unique Keys | RAM (MB) | Comp. | Disk (MB) | Thresh | Test Acc (%) | Test FPR (%) | Match (ms) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in table_rows:
        lines.append(
            f"| {r['Strategy']} | `{r['Config']}` | {r['Postings']:,} | {r['Unique_Keys']:,} "
            f"| {r['RAM_MB']:.2f} | x{r['Compression_x']:.1f} | {r['Disk_MB']:.2f} "
            f"| {r['Threshold']} | {r['Test_Acc_%']:.2f} | {r['Test_FPR_%']:.2f} | {r['Match_ms']:.2f} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n=== SUMMARY TABLE (TEST SPLIT, CALIBRATED AT DEV FPR <= 1%) ===")
    print(df_summary.to_string(index=False))
    print(f"\nSaved CSV: {csv_path}")
    print(f"Saved Markdown: {md_path}")


def plot_main_comparison(base, df_quant, df_fo, df_pps, df_compact, df_comb):
    fig, ax = plt.subplots(figsize=(8.8, 5.6))

    # 1. Quantization (k)
    ax.plot(df_quant["mem_mb"], df_quant["test_acc"], marker="o", lw=2, label="Strategy 1: Frequency Quantization (k)")
    k_pos = {8: (-12, -14), 7: (-8, 7), 6: (-24, 7), 5: (6, -8), 4: (6, -4)}
    for _, r in df_quant.iterrows():
        if r["k"] != 9:
            ax.annotate(f"k={int(r['k'])}", (r["mem_mb"], r["test_acc"]),
                        textcoords="offset points", xytext=k_pos.get(int(r["k"]), (6, 4)), fontsize=8.5)

    # 2a. Fan-out (F)
    ax.plot(df_fo["mem_mb"], df_fo["test_acc"], marker="s", lw=2, label="Strategy 2a: Fan-out (F)")
    fo_pos = {1: (6, 5), 2: (6, 4), 3: (6, -11), 8: (6, -6)}
    for _, r in df_fo.iterrows():
        if r["fan_out"] != 5:
            ax.annotate(f"F={int(r['fan_out'])}", (r["mem_mb"], r["test_acc"]),
                        textcoords="offset points", xytext=fo_pos.get(int(r["fan_out"]), (6, 4)), fontsize=8.5)

    # 2b. Peak density (pps)
    ax.plot(df_pps["mem_mb"], df_pps["test_acc"], marker="^", lw=2, label="Strategy 2b: Peak Density (pps)")
    pps_pos = {5: (-36, 4), 10: (-42, 11), 20: (6, -4)}
    for _, r in df_pps.iterrows():
        if r["peaks_per_sec"] != 15.0:
            p = int(r["peaks_per_sec"])
            ax.annotate(f"pps={p}", (r["mem_mb"], r["test_acc"]),
                        textcoords="offset points", xytext=pps_pos.get(p, (6, 4)), fontsize=8.5)

    # Punt baseline compartit
    ax.scatter([base["mem_mb"]], [base["test_acc"]], s=110, facecolors="none", edgecolors="black", lw=1.5, zorder=5)
    ax.annotate("Baseline (dict)\n(k=9, F=5, pps=15)", (base["mem_mb"], base["test_acc"]),
                textcoords="offset points", xytext=(-45, 16), fontsize=8.5, fontweight="bold")

    # 3. Compact arrays
    comp_rows = df_compact[df_compact["index_type"] == "compact"]
    if not comp_rows.empty:
        comp = comp_rows.iloc[-1]
        ax.plot([base["mem_mb"], comp["mem_mb"]], [base["test_acc"], comp["test_acc"]],
                ls="--", lw=1.5, color="tab:red", alpha=0.75)
        ax.scatter([comp["mem_mb"]], [comp["test_acc"]], marker="*", s=180,
                   color="tab:red", edgecolors="black", lw=0.8, zorder=6,
                   label="Strategy 3: Compact Arrays (lossless)")
        ratio = base["mem_mb"] / comp["mem_mb"]
        ax.annotate(f"Compact (pps=15)\n({comp['mem_mb']:.1f} MB, x{ratio:.0f})",
                    (comp["mem_mb"], comp["test_acc"]), textcoords="offset points",
                    xytext=(10, 2), fontsize=8.5, fontweight="bold", color="tab:red")

    # 4. Combinació Compact + pps
    if len(df_comb) > 1:
        ax.plot(df_comb["mem_mb"], df_comb["test_acc"], marker="D", lw=2.2,
                color="tab:purple", zorder=5, label="Combined (2b + 3): Compact + Peak Density")
        comb_pos = {10: (10, -20), 5: (10, -24)}
        for _, r in df_comb.iterrows():
            p = int(r["peaks_per_sec"])
            if p != 15:
                ratio = base["mem_mb"] / r["mem_mb"]
                ax.annotate(f"Compact (pps={p})\n({r['mem_mb']:.1f} MB, x{ratio:.0f})",
                            (r["mem_mb"], r["test_acc"]), textcoords="offset points",
                            xytext=comb_pos.get(p, (8, -10)), fontsize=8.5,
                            fontweight="bold", color="tab:purple")

    ax.set_xscale("log")
    xticks = [5, 10, 20, 50, 100, 200, 500]
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(t) for t in xticks])
    ax.set_xlim(4.2, 650)
    ax.set_ylim(72.5, 97.6)

    ax.set_xlabel("Index Memory Size (MB, log scale)")
    ax.set_ylabel("Accuracy at FPR ≤ 1% (%)")
    ax.set_title("Index Memory Size vs. Accuracy (FPR ≤ 1%) — Strategy Comparison")
    ax.grid(True, which="major", alpha=0.35)
    ax.grid(True, which="minor", alpha=0.15)
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "comparison_mb_vs_accuracy_fpr1pct.png", dpi=150)
    plt.close(fig)


def plot_quantization_figures(df_quant, out_scores_by_k):
    # Mida vs precisió (només quantització)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(df_quant["mem_mb"], df_quant["test_acc"], marker="o")
    for _, r in df_quant.iterrows():
        ax.annotate(f"k={int(r['k'])}", (r["mem_mb"], r["test_acc"]), textcoords="offset points", xytext=(6, 4))
    ax.set_xlabel("Index Memory Size (MB)")
    ax.set_ylabel("Accuracy at FPR ≤ 1% (%)")
    ax.set_title("Index Size vs. Accuracy (FPR ≤ 1%)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "quant_mb_vs_accuracy_fpr1pct.png", dpi=150)
    plt.close(fig)

    # Latència vs k
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(df_quant["k"], df_quant["match_ms"], marker="o")
    ax.set_yscale("log")
    ax.set_xticks(df_quant["k"])
    ax.invert_xaxis()
    ax.set_xlabel("k (frequency bits kept)")
    ax.set_ylabel("Mean Matching Latency (ms, log scale)")
    ax.set_title("Matching Latency vs. Quantization Bits (k)")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "quant_match_latency_vs_k.png", dpi=150)
    plt.close(fig)

    # Histogrames de puntuacions out-of-DB per cada k
    ks = [int(k) for k in df_quant["k"] if int(k) in out_scores_by_k]
    if ks:
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey=True)
        for ax, k in zip(axes.flat, ks):
            scores = out_scores_by_k[k]
            ax.hist(scores, bins=30, edgecolor="black", alpha=0.75)
            ax.axvline(7, color="red", ls="--", lw=1.2, label="threshold=7")
            ax.set_title(f"k = {k} (FPR@7 = {(scores >= 7).mean() * 100:.1f}%)")
            ax.set_xlabel("Max Score (Out-of-DB)")
            ax.set_ylabel("Queries")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.2)
        fig.suptitle("Out-of-Database Query Score Distribution by k")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "quant_outdb_score_histograms.png", dpi=150)
        plt.close(fig)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df_all, out_scores_by_k = load_runs()

    df_quant = get_curve(df_all, "quantization", "k", ascending=False)
    df_fo = get_curve(df_all, "fan_out", "fan_out", ascending=True)
    df_pps = get_curve(df_all, "peaks_per_sec", "peaks_per_sec", ascending=True)
    df_compact = get_curve(df_all, "compact", "index_type", ascending=False)

    df_comb = df_all[(df_all["index_type"] == "compact") & (df_all["k"] == 9) & (df_all["fan_out"] == 5)]
    df_comb = df_comb.sort_values("file").drop_duplicates(subset=["peaks_per_sec"], keep="last")
    df_comb = df_comb.sort_values("peaks_per_sec").reset_index(drop=True)

    base = df_fo[df_fo["fan_out"] == 5].iloc[0]

    save_summary_table(base, df_quant, df_fo, df_pps, df_compact, df_comb)
    plot_main_comparison(base, df_quant, df_fo, df_pps, df_compact, df_comb)
    plot_quantization_figures(df_quant, out_scores_by_k)
    print(f"Saved figures to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
