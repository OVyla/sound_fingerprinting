import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "output" / "reports"
FIGURES_DIR = PROJECT_ROOT / "output" / "figures"


def metrics_at_threshold(df: pd.DataFrame, thresh: int):
    in_db = df[df["ground_truth_id"].notna()]
    out_db = df[df["ground_truth_id"].isna()]
    fpr = float((out_db["score"] >= thresh).mean()) if len(out_db) else 0.0
    acc = (
        float(((in_db["top_candidate_id"] == in_db["ground_truth_id"]) & (in_db["score"] >= thresh)).mean())
        if len(in_db) else 0.0
    )
    return fpr, acc


def metrics_at_max_fpr(df: pd.DataFrame, max_fpr: float = 0.01):
    out_db = df[df["ground_truth_id"].isna()]

    max_score = int(df["score"].max())
    for thresh in range(1, max_score + 2):
        fpr = float((out_db["score"] >= thresh).mean())
        if fpr <= max_fpr:
            _, acc = metrics_at_threshold(df, thresh)
            return thresh, fpr, acc
    return max_score + 1, 0.0, 0.0


def load_all_runs(min_songs: int = 1000, required_hop: int = 256):
    records = []
    out_scores_by_k = {}

    for json_path in sorted(REPORTS_DIR.glob("output_*.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        songs_indexed = data.get("dataset", {}).get("songs_indexed", 0)
        cfg = data.get("config", {})
        k = cfg.get("quant_bits_f")
        hop = cfg.get("hop_length")
        csv_path = json_path.with_name(f"{json_path.stem}_all.csv")

        if songs_indexed < min_songs or hop != required_hop or k is None or not csv_path.exists():
            continue

        k = int(k)
        fan_out = int(cfg.get("fan_out", 5))
        pps = float(cfg.get("peaks_per_sec", 15.0))
        index_type = str(cfg.get("index_type", "dict"))
        exp = data.get("experiment", "quantization")

        m = data["metrics"]
        ev = data["evaluation"]["overall"]

        df = pd.read_csv(
            csv_path,
            dtype={"song_id": str, "ground_truth_id": str, "predicted_id": str, "top_candidate_id": str},
        )
        df_dev = df[df["split"] == "dev"]
        df_test = df[df["split"] == "test"]

        # Calibrate threshold on dev (FPR <= 1%), evaluate on held-out test
        thresh_1pct, dev_fpr_1pct, dev_acc_1pct = metrics_at_max_fpr(df_dev, max_fpr=0.01)
        test_fpr_1pct, test_acc_1pct = metrics_at_threshold(df_test, thresh_1pct)
        test_fpr_fix, test_acc_fix = metrics_at_threshold(df_test, 7)

        if exp in ("quantization", "definitive_baseline"):
            out_scores_by_k[k] = df_test.loc[df_test["ground_truth_id"].isna(), "score"].to_numpy()

        records.append({
            "file": json_path.name,
            "experiment": exp,
            "index_type": index_type,
            "k": k,
            "fan_out": fan_out,
            "peaks_per_sec": pps,
            "unique_keys": m["unique_keys"],
            "total_postings": m["total_postings"],
            "mem_mb": m["mem_size_mb"],
            "disk_mb": m["disk_size_mb"],
            "ram_mb": m["ram_mb"],
            "peak_ram_mb": m.get("peak_ram_mb"),
            "mem_bytes_per_posting": m.get("mem_bytes_per_posting"),
            "disk_bytes_per_posting": m.get("disk_bytes_per_posting"),
            "real_peaks_per_sec": m.get("real_peaks_per_sec"),
            "hashes_per_sec": m.get("hashes_per_sec"),
            "avg_fan_out": m.get("avg_fan_out"),
            "avg_postings_per_key": m.get("avg_postings_per_key"),
            "match_ms": float(df_test["match_latency_ms"].mean()),
            "acc_pct": test_acc_fix * 100.0,
            "fpr_pct": test_fpr_fix * 100.0,
            "thresh_1pct": thresh_1pct,
            "dev_acc_1pct_pct": dev_acc_1pct * 100.0,
            "dev_fpr_1pct_pct": dev_fpr_1pct * 100.0,
            "acc_1pct_pct": test_acc_1pct * 100.0,
            "fpr_1pct_pct": test_fpr_1pct * 100.0,
        })

    return pd.DataFrame(records), out_scores_by_k


def build_curve(df: pd.DataFrame, experiment: str, param_col: str, ascending: bool = True) -> pd.DataFrame:
    sub = df[df["experiment"].isin([experiment, "definitive_baseline", "baseline"])].copy()
    sub = sub.sort_values("file").drop_duplicates(subset=[param_col], keep="last")
    return sub.sort_values(param_col, ascending=ascending).reset_index(drop=True)


def print_strategy_tables(title: str, df_curve: pd.DataFrame, param_col: str):
    print(f"\n==================== {title} ====================")
    cols1 = [param_col, "unique_keys", "mem_mb", "disk_mb", "match_ms", "acc_pct", "fpr_pct"]
    print("Taula 1 (llindar fix score >= 7, test):")
    print(df_curve[cols1].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    cols2 = [param_col, "mem_mb", "disk_mb", "thresh_1pct", "acc_1pct_pct", "fpr_1pct_pct"]
    if df_curve["real_peaks_per_sec"].notna().any():
        cols2 += ["real_peaks_per_sec", "hashes_per_sec", "avg_fan_out"]
    print("\nTaula 2 (llindar calibrat a dev amb FPR <= 1%, avaluat a test):")
    print(df_curve[cols2].to_string(index=False, float_format=lambda x: f"{x:.2f}"))


def plot_combined_key_figure(
    df_quant: pd.DataFrame,
    df_fo: pd.DataFrame,
    df_pps: pd.DataFrame,
    df_compact: pd.DataFrame | None = None,
    df_comb_pps: pd.DataFrame | None = None,
):
    fig, ax = plt.subplots(figsize=(8.8, 5.6))

    # 1) Quantization (k)
    ax.plot(
        df_quant["mem_mb"],
        df_quant["acc_1pct_pct"],
        marker="o",
        linewidth=2,
        label="Strategy 1: Frequency Quantization (k)",
    )
    k_offsets = {8: (6, -12), 7: (6, 6), 6: (-24, 7), 5: (6, -8), 4: (6, -4)}
    for _, r in df_quant.iterrows():
        k_val = int(r["k"])
        if k_val == 9:
            continue
        ax.annotate(
            f"k={k_val}",
            (r["mem_mb"], r["acc_1pct_pct"]),
            textcoords="offset points",
            xytext=k_offsets.get(k_val, (6, -10)),
            fontsize=8.5,
        )

    # 2) Fan-out (F)
    ax.plot(
        df_fo["mem_mb"],
        df_fo["acc_1pct_pct"],
        marker="s",
        linewidth=2,
        label="Strategy 2a: Fan-out (F)",
    )
    fo_offsets = {1: (6, 5), 2: (6, 4), 3: (6, -11), 8: (-28, -12)}
    for _, r in df_fo.iterrows():
        fo_val = int(r["fan_out"])
        if fo_val == 5:
            continue
        ax.annotate(
            f"F={fo_val}",
            (r["mem_mb"], r["acc_1pct_pct"]),
            textcoords="offset points",
            xytext=fo_offsets.get(fo_val, (6, 5)),
            fontsize=8.5,
        )

    # 3) Peak density (pps)
    ax.plot(
        df_pps["mem_mb"],
        df_pps["acc_1pct_pct"],
        marker="^",
        linewidth=2,
        label="Strategy 2b: Peak Density (pps)",
    )
    pps_offsets = {5.0: (-36, 4), 10.0: (-18, 8), 20.0: (6, -4)}
    for _, r in df_pps.iterrows():
        pps_val = float(r["peaks_per_sec"])
        if pps_val == 15.0:
            continue
        ax.annotate(
            f"pps={int(pps_val)}",
            (r["mem_mb"], r["acc_1pct_pct"]),
            textcoords="offset points",
            xytext=pps_offsets.get(pps_val, (6, 5)),
            fontsize=8.5,
        )

    # Highlight shared baseline
    base = df_fo[df_fo["fan_out"] == 5].iloc[0]
    ax.scatter([base["mem_mb"]], [base["acc_1pct_pct"]], s=110, facecolors="none", edgecolors="black", linewidths=1.5, zorder=5)
    ax.annotate(
        "Baseline (dict)\n(k=9, F=5, pps=15)",
        (base["mem_mb"], base["acc_1pct_pct"]),
        textcoords="offset points",
        xytext=(10, 8),
        fontsize=8.5,
        fontweight="bold",
    )

    # 4) Strategy 3: CompactArrayIndex
    if df_compact is not None and not df_compact.empty:
        comp_rows = df_compact[df_compact["index_type"] == "compact"]
        if not comp_rows.empty:
            comp = comp_rows.iloc[-1]
            ax.plot(
                [base["mem_mb"], comp["mem_mb"]],
                [base["acc_1pct_pct"], comp["acc_1pct_pct"]],
                linestyle="--",
                linewidth=1.5,
                color="tab:red",
                alpha=0.75,
            )
            ax.scatter(
                [comp["mem_mb"]],
                [comp["acc_1pct_pct"]],
                marker="*",
                s=180,
                color="tab:red",
                edgecolors="black",
                linewidths=0.8,
                zorder=6,
                label="Strategy 3: Compact Arrays (lossless)",
            )
            ax.annotate(
                f"Compact (pps=15)\n({comp['mem_mb']:.1f} MB, ×{base['mem_mb']/comp['mem_mb']:.0f})",
                (comp["mem_mb"], comp["acc_1pct_pct"]),
                textcoords="offset points",
                xytext=(10, 2),
                fontsize=8.5,
                fontweight="bold",
                color="tab:red",
            )

    # 5) Combined Strategy 2b + 3: Compact + Peak Density (pps = 5, 10, 15)
    if df_comb_pps is not None and len(df_comb_pps) > 1:
        ax.plot(
            df_comb_pps["mem_mb"],
            df_comb_pps["acc_1pct_pct"],
            marker="D",
            linewidth=2.2,
            color="tab:purple",
            zorder=5,
            label="Combined (2b + 3): Compact + Peak Density",
        )
        comb_offsets = {10.0: (10, -20), 5.0: (10, -24)}
        for _, r in df_comb_pps.iterrows():
            pps_val = float(r["peaks_per_sec"])
            if pps_val == 15.0:
                continue
            ax.annotate(
                f"Compact (pps={int(pps_val)})\n({r['mem_mb']:.1f} MB, ×{base['mem_mb']/r['mem_mb']:.0f})",
                (r["mem_mb"], r["acc_1pct_pct"]),
                textcoords="offset points",
                xytext=comb_offsets.get(pps_val, (8, -6)),
                fontsize=8.5,
                fontweight="bold",
                color="tab:purple",
            )

    ax.set_xlabel("Index Memory Size (MB)")
    ax.set_ylabel("Accuracy at FPR ≤ 1% (%)")
    ax.set_title("Index Memory Size vs. Accuracy (FPR ≤ 1%) — Strategy Comparison")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    out_path = FIGURES_DIR / "comparison_mb_vs_accuracy_fpr1pct.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df_all, out_scores_by_k = load_all_runs(min_songs=1000, required_hop=256)

    df_quant = build_curve(df_all, "quantization", "k", ascending=False)
    df_fo = build_curve(df_all, "fan_out", "fan_out", ascending=True)
    df_pps = build_curve(df_all, "peaks_per_sec", "peaks_per_sec", ascending=True)
    df_compact = build_curve(df_all, "compact", "index_type", ascending=False)

    df_comb_pps = df_all[
        (df_all["index_type"] == "compact") & (df_all["k"] == 9) & (df_all["fan_out"] == 5)
    ].copy()
    df_comb_pps = (
        df_comb_pps.sort_values("file")
        .drop_duplicates(subset=["peaks_per_sec"], keep="last")
        .sort_values("peaks_per_sec", ascending=True)
        .reset_index(drop=True)
    )

    print_strategy_tables("ESTRATÈGIA 1: Quantització (k)", df_quant, "k")
    print_strategy_tables("ESTRATÈGIA 2a: Fan-out (F)", df_fo, "fan_out")
    print_strategy_tables("ESTRATÈGIA 2b: Densitat de pics (peaks_per_sec)", df_pps, "peaks_per_sec")
    if len(df_compact) > 1:
        print_strategy_tables("ESTRATÈGIA 3: Emmagatzematge compacte (index_type)", df_compact, "index_type")
    if len(df_comb_pps) > 1:
        print_strategy_tables("COMBINACIÓ (2b + 3): Compact + Densitat de pics (pps)", df_comb_pps, "peaks_per_sec")

    key_fig_path = plot_combined_key_figure(df_quant, df_fo, df_pps, df_compact, df_comb_pps)

    # Quantization-specific figures (preserved)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(df_quant["mem_mb"], df_quant["acc_1pct_pct"], marker="o")
    for _, r in df_quant.iterrows():
        ax.annotate(f"k={int(r['k'])}", (r["mem_mb"], r["acc_1pct_pct"]), textcoords="offset points", xytext=(6, 4))
    ax.set_xlabel("Index Memory Size (MB)")
    ax.set_ylabel("Accuracy at FPR ≤ 1% (%)")
    ax.set_title("Index Size vs. Accuracy (FPR ≤ 1%)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "quant_mb_vs_accuracy_fpr1pct.png", dpi=150)
    plt.close(fig)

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

    ks = [int(k) for k in df_quant["k"] if int(k) in out_scores_by_k]
    if ks:
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=False, sharey=True)
        for ax, k in zip(axes.flat, ks):
            scores = out_scores_by_k[k]
            ax.hist(scores, bins=30, edgecolor="black", alpha=0.75)
            ax.axvline(7, color="red", linestyle="--", linewidth=1.2, label="threshold=7")
            ax.set_title(f"k = {k} (FPR@7 = {(scores >= 7).mean() * 100:.1f}%)")
            ax.set_xlabel("Max Score (Out-of-DB)")
            ax.set_ylabel("Queries")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.2)
        fig.suptitle("Out-of-Database Query Score Distribution by k")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / "quant_outdb_score_histograms.png", dpi=150)
        plt.close(fig)

    print(f"\nFigura clau desada a: {key_fig_path}")
    print(f"Totes les figures desades a: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
