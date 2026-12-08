from audio import load_audio, slice_audio
from constellation import compute_spectrogram, extract_peaks
from collections import Counter
from hashing import generate_hashes
from index import FingerprintIndex
from compression_strategies import CompactArrayIndex
from matcher import AudioMatcher
from evaluation import (
    create_or_load_dataset_split,
    get_fma_path,
    generate_query_samples,
    evaluate_queries,
    summarize_evaluation_df,
)
from pathlib import Path
import argparse
import tracemalloc
import time
import gc
from datetime import datetime
import json
import pickle
from typing import Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = PROJECT_ROOT / "data" 
FMA_SMALL = AUDIO_DIR / "raw" / "fma_small"
SPLITS_DIR = AUDIO_DIR / "splits"
INDICES_DIR = AUDIO_DIR / "indices"
PEAKS_DIR = AUDIO_DIR / "peaks"
REPORTS_DIR = PROJECT_ROOT / "output" / "reports"
QUERIES_DIR = AUDIO_DIR / "queries"


CONFIG = {
    "n_fft": 1024,
    "hop_length": 256,
    "neighborhood_size": (20, 20),
    "amp_min_db": -60.0,
    "peaks_per_sec": 15.0,
    
    "fan_out": 5,
    "dt_min": 1,
    "dt_max": 100,
    "df_max": None,
    "bits_f": 9,
    "bits_dt": 7,
    "quant_bits_f": 9,
    "offset_tolerance": 1,
    "min_score_threshold": 7,
    "index_type": "dict",
}


def build_index_filename(n_songs: int, config: dict) -> str:
    pps = config["peaks_per_sec"]
    pps_str = f"{pps:g}" if pps is not None else "none"
    ext = "npz" if config["index_type"] in ("compact", "compact_uncompressed") else "pkl"
    return (
        f"index_{n_songs}_f{config['quant_bits_f']}"
        f"_p{pps_str}_F{config['fan_out']}_hop{config['hop_length']}_{config['index_type']}.{ext}"
    )


def audio_peaks(audio, sr, config):
    spectrogram, _, _ = compute_spectrogram(
        audio, 
        sr, 
        n_fft=config["n_fft"], 
        hop_length=config["hop_length"]
    )

    peaks = extract_peaks(
        spectrogram, 
        neighborhood_size=config["neighborhood_size"], 
        amp_min_db=config["amp_min_db"], 
        peaks_per_sec=config["peaks_per_sec"],
        sr=sr, 
        n_fft=config["n_fft"], 
        hop_length=config["hop_length"]
    )

    return peaks


def peaks_to_hashes(peaks, config):
    return generate_hashes(
        peaks=peaks,
        fan_out=config["fan_out"],
        dt_min=config["dt_min"],
        dt_max=config["dt_max"],
        df_max=config["df_max"],
        bits_f=config["bits_f"],
        bits_dt=config["bits_dt"],
        k=config["quant_bits_f"],
    )


def audio_hash(audio, sr, config):
    peaks = audio_peaks(audio, sr, config)
    hashes = peaks_to_hashes(peaks, config)
    return hashes, len(peaks)


def main(
    n_index: int = 1000,
    n_out_of_db: int = 200,
    k: int = 9,
    fan_out: int = 5,
    peaks_per_sec: Optional[float] = 15.0,
    index_type: str = "dict",
    eval_split: str = "all",
    threshold: int = 7,
    experiment: str = "baseline",
    report_name: Optional[str] = None,
):
    cfg = dict(CONFIG)
    cfg["quant_bits_f"] = k
    cfg["fan_out"] = fan_out
    cfg["peaks_per_sec"] = float(peaks_per_sec) if peaks_per_sec is not None else None
    cfg["min_score_threshold"] = threshold
    cfg["index_type"] = index_type

    if cfg["index_type"] not in ("dict", "compact", "compact_uncompressed"):
        raise NotImplementedError(f"index_type='{cfg['index_type']}' encara no està implementat.")

    print(
        f"1 - Compute index (experiment={experiment}, k={k}, fan_out={fan_out}, "
        f"peaks_per_sec={cfg['peaks_per_sec']}, index_type={cfg['index_type']})"
    )
    queries_path = QUERIES_DIR / "queries_1000_200.json"

    splits = create_or_load_dataset_split(
        FMA_SMALL, SPLITS_DIR, n_in_db=n_index, n_out_of_db=n_out_of_db, random_seed=42
    )

    N_INDEX = n_index

    if not queries_path.exists():
        generate_query_samples(
            in_db_ids=splits["in_db"],
            out_of_db_ids=splits["out_of_db"],
            fma_dir=FMA_SMALL,
            save_path=queries_path,
        )

    audio_files = [get_fma_path(FMA_SMALL, sid) for sid in splits["in_db"][:N_INDEX]]

    nh_f, nh_t = cfg["neighborhood_size"]
    pps_tag = f"{cfg['peaks_per_sec']}" if cfg["peaks_per_sec"] is not None else "none"
    peaks_cache_path = PEAKS_DIR / (
        f"peaks_global_n{len(audio_files)}_fft{cfg['n_fft']}_hop{cfg['hop_length']}"
        f"_nh{nh_f}x{nh_t}_amp{cfg['amp_min_db']}_pps{pps_tag}.pkl"
    )

    if peaks_cache_path.exists():
        with open(peaks_cache_path, "rb") as f:
            extracted_peaks, failed_files = pickle.load(f)
        total_duration_sec = sum(dur for _, _, dur in extracted_peaks)
        print(f"Loaded peaks cache: {peaks_cache_path} ({len(extracted_peaks)} songs)")
    else:
        failed_files = []
        total_duration_sec = 0.0
        extracted_peaks = []

        for file in audio_files:
            try:
                audio, sr = load_audio(str(file))
                duration_sec = len(audio) / sr
                peaks = audio_peaks(audio, sr, cfg)
                extracted_peaks.append((file.stem, peaks, duration_sec))
                total_duration_sec += duration_sec

            except Exception as e:
                failed_files.append((file.name, str(e)))
                print(f"[ERROR] {file.name}: {e}")

        PEAKS_DIR.mkdir(parents=True, exist_ok=True)
        with open(peaks_cache_path, "wb") as f:
            pickle.dump((extracted_peaks, failed_files), f)
        print(f"Saved peaks cache: {peaks_cache_path} ({len(extracted_peaks)} songs)")

    # Measure hashing + index construction (excludes MP3 loading / spectrogram cache)
    t_start = time.perf_counter()

    extracted_data = [
        (track_name, peaks_to_hashes(peaks, cfg), duration_sec)
        for track_name, peaks, duration_sec in extracted_peaks
    ]
    total_peaks = sum(len(peaks) for _, peaks, _ in extracted_peaks)
    del extracted_peaks
    gc.collect()

    # Fase 2: Construcció de l'índex aïllada amb tracemalloc
    tracemalloc.start()
    if cfg["index_type"] == "dict":
        index = FingerprintIndex()
        for track_name, hashes, duration_sec in extracted_data:
            index.add_song(track_name, hashes, metadata={"duration": duration_sec})
    else:
        index = CompactArrayIndex()
        for track_name, hashes, duration_sec in extracted_data:
            index.add_song(track_name, hashes, metadata={"duration": duration_sec})
        index.finalize()

    elapsed_time = time.perf_counter() - t_start
    ram_bytes, peak_ram_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    del extracted_data
    gc.collect()
        
    INDICES_DIR.mkdir(parents=True, exist_ok=True)
    index_path = INDICES_DIR / build_index_filename(len(audio_files), cfg)
    if isinstance(index, CompactArrayIndex):
        index.save(index_path, compressed=(cfg["index_type"] == "compact"))
    else:
        index.save(index_path)

    disc_memory = index_path.stat().st_size
    idx_memory = index.get_size_bytes()
    arrays_memory = index.get_arrays_size_bytes() if isinstance(index, CompactArrayIndex) else None

    if isinstance(index, CompactArrayIndex):
        unique_keys = index.unique_keys
        total_postings = index.total_postings
    else:
        unique_keys = len(index.table)
        total_postings = sum(len(postings) for postings in index.table.values())

    real_peaks_per_sec = total_peaks / total_duration_sec
    hashes_per_sec = total_postings / total_duration_sec
    avg_fan_out = total_postings / total_peaks
    avg_postings_per_key = total_postings / unique_keys

    print(f"\n\ndisc_memory: {disc_memory}")
    print(f"idx_memory: {idx_memory}")
    if arrays_memory is not None:
        print(f"arrays_only_memory: {arrays_memory} ({arrays_memory / total_postings:.2f} bytes/posting)")
    print()
    print(f"ram usage (current): {ram_bytes}")
    print(f"ram usage (peak): {peak_ram_bytes}\n")

    total_hours = total_duration_sec / 3600.0
    
    disk_bytes_per_posting = disc_memory / total_postings
    disk_mb_per_hour = (disc_memory / total_hours) / (1024 * 1024)

    mem_bytes_per_posting = idx_memory / total_postings
    mem_mb_per_hour = (idx_memory / total_hours) / (1024 * 1024)

    print(f"audio duration: {total_duration_sec:.1f}s")
    print(f"Disc - Bytes/posting: {disk_bytes_per_posting:.2f}")
    print(f"Disc - Mb/h: {disk_mb_per_hour:.2f}")
    print(f"Memory - Bytes/posting: {mem_bytes_per_posting:.2f}")
    print(f"Memory - Mb/h: {mem_mb_per_hour:.2f}")

    print(f"{len(failed_files)} filed files")
    for name, err in failed_files:
        print(f"  - {name}: {err}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if report_name:
        stem = report_name[:-5] if report_name.endswith(".json") else report_name
        report_path = REPORTS_DIR / f"{stem}.json"
    else:
        n = len(list(REPORTS_DIR.glob("output_*.json"))) + 1
        while (REPORTS_DIR / f"output_{n}_{experiment}.json").exists():
            n += 1
        report_path = REPORTS_DIR / f"output_{n}_{experiment}.json"

    report_data = {
        "timestamp": timestamp,
        "experiment": experiment,
        "index_path": str(index_path),
        "config": cfg,
        "dataset": {
            "songs_indexed": len(audio_files) - len(failed_files),
            "failed_files": [name for name, _ in failed_files],
            "total_duration_sec": round(total_duration_sec, 2),
            "total_hours": round(total_hours, 4),
        },
        "metrics": {
            "elapsed_time_sec": round(elapsed_time, 3),
            "unique_keys": unique_keys,
            "total_postings": total_postings,
            "mem_size_mb": round(idx_memory / (1024 * 1024), 4),
            "disk_size_mb": round(disc_memory / (1024 * 1024), 4),
            "ram_mb": round(ram_bytes / (1024 * 1024), 4),
            "peak_ram_mb": round(peak_ram_bytes / (1024 * 1024), 4),
            "disk_bytes_per_posting": round(disk_bytes_per_posting, 2),
            "disk_mb_per_hour": round(disk_mb_per_hour, 2),
            "mem_bytes_per_posting": round(mem_bytes_per_posting, 2),
            "mem_mb_per_hour": round(mem_mb_per_hour, 2),
            **(
                {
                    "arrays_only_size_mb": round(arrays_memory / (1024 * 1024), 4),
                    "arrays_only_bytes_per_posting": round(arrays_memory / total_postings, 2),
                }
                if arrays_memory is not None
                else {}
            ),
            "real_peaks_per_sec": round(real_peaks_per_sec, 2),
            "hashes_per_sec": round(hashes_per_sec, 2),
            "avg_fan_out": round(avg_fan_out, 2),
            "avg_postings_per_key": round(avg_postings_per_key, 2),
        }
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=4)

    print(f"\nSAVED AT: {report_path}\n\n\n")

    print(f"\nEVALUATION ({eval_split})")
    with open(queries_path, "r", encoding="utf-8") as f:
        all_queries = json.load(f)

    query_specs = all_queries if eval_split == "all" else [q for q in all_queries if q["split"] == eval_split]
    matcher = AudioMatcher(
        min_score_threshold=cfg["min_score_threshold"],
        offset_tolerance=cfg["offset_tolerance"],
    )
    df_test = evaluate_queries(
        query_specs=query_specs,
        fma_dir=FMA_SMALL,
        index=index,
        matcher=matcher,
        hash_fn=audio_hash,
        config=cfg,
        save_csv_path=report_path.with_name(f"{report_path.stem}_{eval_split}.csv"),
    )
    print(df_test[["query_id", "ground_truth_id", "predicted_id", "score", "duration_sec", "condition", "snr_db", "latency_ms"]])
    eval_summary = summarize_evaluation_df(df_test)
    report_data["evaluation"] = {
        "split": eval_split,
        "min_score_threshold": matcher.min_score_threshold,
        **eval_summary,
    }
    print(json.dumps(report_data["evaluation"], indent=4))

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build fingerprint index and evaluate a configuration.")
    parser.add_argument("--n-index", type=int, default=1000)
    parser.add_argument("--n-out", type=int, default=200)
    parser.add_argument("--k", type=int, default=9, help="Frequency quantization bits.")
    parser.add_argument("--fan-out", type=int, default=5, help="Target zone fan-out.")
    parser.add_argument("--peaks-per-sec", type=float, default=15.0, help="Peak density quota per second (or -1 for None).")
    parser.add_argument("--index-type", type=str, default="dict", help="Index backend type.")
    parser.add_argument("--split", type=str, default="all", choices=["all", "dev", "test"], help="Query split to evaluate.")
    parser.add_argument("--threshold", type=int, default=7, help="Matcher min_score_threshold.")
    parser.add_argument("--experiment", type=str, default="baseline", help="Experiment name label.")
    parser.add_argument("--report-name", type=str, default=None, help="Optional explicit report stem.")
    args = parser.parse_args()

    pps = None if args.peaks_per_sec < 0 else args.peaks_per_sec
    main(
        n_index=args.n_index,
        n_out_of_db=args.n_out,
        k=args.k,
        fan_out=args.fan_out,
        peaks_per_sec=pps,
        index_type=args.index_type,
        eval_split=args.split,
        threshold=args.threshold,
        experiment=args.experiment,
        report_name=args.report_name,
    )