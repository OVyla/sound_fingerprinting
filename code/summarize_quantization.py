import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "output" / "reports"
FIGURES_DIR = PROJECT_ROOT / "output" / "figures"


def load_runs():
    by_k = {}
    for json_path in sorted(REPORTS_DIR.glob("output_*.json")):
        data = json.loads(json_path.read_text(encoding="utf-8"))
        k = data.get("config", {}).get("quant_bits_f")
        csv_path = json_path.with_name(f"{json_path.stem}_dev.csv")
        if k is None or not csv_path.exists():
            continue
        by_k[int(k)] = (data, csv_path)
    return [by_k[k] for k in sorted(by_k.keys(), reverse=True)]


def metrics_at_max_fpr(df: pd.DataFrame, max_fpr: float = 0.01):
    in_db = df[df["ground_truth_id"].notna()]
    out_db = df[df["ground_truth_id"].isna()]

    max_score = int(df["score"].max())
    for thresh in range(1, max_score + 2):
        fpr = float((out_db["score"] >= thresh).mean())
        if fpr <= max_fpr:
            acc = float(((in_db["top_candidate_id"] == in_db["ground_truth_id"]) & (in_db["score"] >= thresh)).mean())
            return thresh, fpr, acc
    return max_score + 1, 0.0, 0.0


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    runs = load_runs()

    rows = []
    out_scores_by_k = {}

    for data, csv_path in runs:
        k = int(data["config"]["quant_bits_f"])
        m = data["metrics"]
        ev = data["evaluation"]["overall"]

        df = pd.read_csv(
            csv_path,
            dtype={"ground_truth_id": str, "predicted_id": str, "top_candidate_id": str},
        )
        out_scores_by_k[k] = df.loc[df["ground_truth_id"].isna(), "score"].to_numpy()
        thresh_1pct, fpr_1pct, acc_1pct = metrics_at_max_fpr(df, max_fpr=0.01)

        rows.append({
            "k": k,
            "unique_keys": m["unique_keys"],
            "mem_mb": m["mem_size_mb"],
            "disk_mb": m["disk_size_mb"],
            "ram_mb": m["ram_mb"],
            "match_ms": ev["mean_match_latency_ms"],
            "acc_pct": ev["accuracy"] * 100.0,
            "fpr_pct": ev["false_positive_rate"] * 100.0,
            "thresh_1pct": thresh_1pct,
            "acc_1pct_pct": acc_1pct * 100.0,
            "fpr_1pct_pct": fpr_1pct * 100.0,
        })

    summary = pd.DataFrame(rows)

    print("\n=== TAULA 1: Resum general (llindar fix score >= 10) ===")
    print(summary[["k", "unique_keys", "mem_mb", "disk_mb", "match_ms", "acc_pct", "fpr_pct"]].to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}",
    ))

    print("\n=== TAULA 2: Rendiment amb FPR <= 1% ===")
    print(summary[["k", "mem_mb", "disk_mb", "thresh_1pct", "acc_1pct_pct", "fpr_1pct_pct"]].to_string(
        index=False,
        float_format=lambda x: f"{x:.2f}",
    ))

    # 1) Figure: Index Size (MB) vs Accuracy at FPR <= 1%
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(summary["mem_mb"], summary["acc_1pct_pct"], marker="o")
    for _, r in summary.iterrows():
        ax.annotate(f"k={int(r['k'])}", (r["mem_mb"], r["acc_1pct_pct"]), textcoords="offset points", xytext=(6, 4))
    ax.set_xlabel("Index Memory Size (MB)")
    ax.set_ylabel("Accuracy at FPR ≤ 1% (%)")
    ax.set_title("Index Size vs. Accuracy (FPR ≤ 1%)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "quant_mb_vs_accuracy_fpr1pct.png", dpi=150)
    plt.close(fig)

    # 2) Figure: Matching Latency vs k (log y-axis)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(summary["k"], summary["match_ms"], marker="o")
    ax.set_yscale("log")
    ax.set_xticks(summary["k"])
    ax.invert_xaxis()
    ax.set_xlabel("k (frequency bits kept)")
    ax.set_ylabel("Mean Matching Latency (ms, log scale)")
    ax.set_title("Matching Latency vs. Quantization Bits (k)")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "quant_match_latency_vs_k.png", dpi=150)
    plt.close(fig)

    # 3) Figure: Out-of-DB Score Histograms for each k
    ks = list(summary["k"])
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharex=False, sharey=True)
    for ax, k in zip(axes.flat, ks):
        scores = out_scores_by_k[k]
        ax.hist(scores, bins=30, edgecolor="black", alpha=0.75)
        ax.axvline(10, color="red", linestyle="--", linewidth=1.2, label="threshold=10")
        ax.set_title(f"k = {k} (FPR@10 = {(scores >= 10).mean() * 100:.1f}%)")
        ax.set_xlabel("Max Score (Out-of-DB)")
        ax.set_ylabel("Queries")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.2)
    fig.suptitle("Out-of-Database Query Score Distribution by k")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "quant_outdb_score_histograms.png", dpi=150)
    plt.close(fig)

    print(f"\nFigures desades a: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
