from audio import load_audio, slice_audio
from constellation import compute_spectrogram, extract_peaks
from collections import Counter
from hashing import generate_hashes
from index import FingerprintIndex
from matcher import AudioMatcher
from evaluation import (
    create_or_load_dataset_split,
    get_fma_path,
    generate_query_samples,
    evaluate_queries,
    compute_metrics,
)
from pathlib import Path
import tracemalloc
import time
import gc
from datetime import datetime
import json
import pickle
import random


PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = PROJECT_ROOT / "data" 
FMA_SMALL = AUDIO_DIR / "raw" / "fma_small"
INDICES_DIR = AUDIO_DIR / "indices"
PEAKS_DIR = AUDIO_DIR / "peaks"
REPORTS_DIR = PROJECT_ROOT / "output" / "reports"
QUERIES_DIR = AUDIO_DIR / "queries"


CONFIG = {
    "n_fft": 1024,
    "hop_length": 512,
    "neighborhood_size": (20, 20),
    "amp_min_db": -60.0,
    "peaks_per_sec": 15.0,
    
    "fan_out": 5,
    "dt_min": 1,
    "dt_max": 50,
    "df_max": None,
    "bits_f": 9,
    "bits_dt": 6,
    "quant_bits_f": 9,
}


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
    n_index: int = 7000,
    k: int = 9,
    fan_out: int = 5,
    peaks_per_sec: float = 15.0,
    experiment: str = "baseline",
):
    CONFIG["quant_bits_f"] = k
    CONFIG["fan_out"] = fan_out
    CONFIG["peaks_per_sec"] = float(peaks_per_sec)
    print(f"1 - Compute index (experiment={experiment}, k={k}, fan_out={fan_out}, peaks_per_sec={CONFIG['peaks_per_sec']})")
    split_path = QUERIES_DIR / "dataset_split.json"
    queries_path = QUERIES_DIR / "eval_queries.json"

    splits = create_or_load_dataset_split(FMA_SMALL, split_path, n_in_db=7000, random_seed=42)

    N_QUERY_SONGS = 500
    N_INDEX = n_index
    EVAL_SPLIT = "dev"  # Canvia a "test" només per a l'avaluació final

    if not queries_path.exists():
        generate_query_samples(
            in_db_ids=random.Random(42).sample(splits["in_db"], N_QUERY_SONGS),
            out_of_db_ids=random.Random(42).sample(splits["out_of_db"], N_QUERY_SONGS),
            fma_dir=FMA_SMALL,
            save_path=queries_path,
        )

    audio_files = [get_fma_path(FMA_SMALL, sid) for sid in splits["in_db"][:N_INDEX]]

    nh_f, nh_t = CONFIG["neighborhood_size"]
    peaks_cache_path = PEAKS_DIR / (
        f"peaks_n{len(audio_files)}_fft{CONFIG['n_fft']}_hop{CONFIG['hop_length']}"
        f"_nh{nh_f}x{nh_t}_amp{CONFIG['amp_min_db']}_pps{CONFIG['peaks_per_sec']}.pkl"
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
                peaks = audio_peaks(audio, sr, CONFIG)
                extracted_peaks.append((file.stem, peaks, duration_sec))
                total_duration_sec += duration_sec
                print(f"{file.name} -> pics: {len(peaks)}")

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
        (track_name, peaks_to_hashes(peaks, CONFIG), duration_sec)
        for track_name, peaks, duration_sec in extracted_peaks
    ]
    total_peaks = sum(len(peaks) for _, peaks, _ in extracted_peaks)
    del extracted_peaks
    gc.collect()

    # Fase 2: Construcció de l'índex aïllada amb tracemalloc
    tracemalloc.start()
    index = FingerprintIndex()
    for track_name, hashes, duration_sec in extracted_data:
        index.add_song(track_name, hashes, metadata={"duration": duration_sec})

    elapsed_time = time.perf_counter() - t_start
    ram_bytes, peak_ram_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    del extracted_data
    gc.collect()
        
    INDICES_DIR.mkdir(parents=True, exist_ok=True)
    index_path = INDICES_DIR / f"index_{len(audio_files)}_songs.pkl"
    index.save(index_path)

    disc_memory = index_path.stat().st_size
    idx_memory = index.get_size_bytes()

    unique_keys = len(index.table)
    total_postings = sum(len(postings) for postings in index.table.values())

    real_peaks_per_sec = total_peaks / total_duration_sec
    hashes_per_sec = total_postings / total_duration_sec
    avg_fan_out = total_postings / total_peaks
    avg_postings_per_key = total_postings / unique_keys

    print(f"\n\ndisc_memory: {disc_memory}")
    print(f"idx_memory: {idx_memory}\n")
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
    n = len(list(REPORTS_DIR.glob("output_*.json"))) + 1
    while (REPORTS_DIR / f"output_{n}_{experiment}.json").exists():
        n += 1
    report_path = REPORTS_DIR / f"output_{n}_{experiment}.json"

    report_data = {
        "timestamp": timestamp,
        "experiment": experiment,
        "config": CONFIG,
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
            "real_peaks_per_sec": round(real_peaks_per_sec, 2),
            "hashes_per_sec": round(hashes_per_sec, 2),
            "avg_fan_out": round(avg_fan_out, 2),
            "avg_postings_per_key": round(avg_postings_per_key, 2),
        }
    }

    with open(report_path, "x", encoding="utf-8") as f:
        json.dump(report_data, f, indent=4)

    print(f"\nSAVED AT: {report_path}\n\n\n")

    print(f"\nEVALUATION ({EVAL_SPLIT})")
    with open(queries_path, "r", encoding="utf-8") as f:
        all_queries = json.load(f)

    matcher = AudioMatcher(min_score_threshold=10)
    df_test = evaluate_queries(
        query_specs=[q for q in all_queries if q["split"] == EVAL_SPLIT],
        fma_dir=FMA_SMALL,
        index=index,
        matcher=matcher,
        hash_fn=audio_hash,
        config=CONFIG,
        save_csv_path=report_path.with_name(f"{report_path.stem}_{EVAL_SPLIT}.csv"),
    )
    print(df_test[["query_id", "ground_truth_id", "predicted_id", "score", "duration_sec", "condition", "snr_db", "latency_ms"]])
    report_data["evaluation"] = {
        "split": EVAL_SPLIT,
        "min_score_threshold": matcher.min_score_threshold,
        "overall": compute_metrics(df_test.to_dict("records")),
        "by_condition": {
            f"{dur:g}s_{cond}" + ("" if cond == "clean" else f"_{snr:g}dB"): compute_metrics(group.to_dict("records"))
            for (dur, cond, snr), group in df_test.groupby(["duration_sec", "condition", "snr_db"], dropna=False)
        },
    }
    print(json.dumps(report_data["evaluation"], indent=4))

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=4)

        
if __name__ == "__main__":
    experiments = [
        # Baseline 
        (5, 15.0, "baseline"),
        # A: fan_out (peaks_per_sec=15.0, k=9)
        (1, 15.0, "fan_out"),
        (2, 15.0, "fan_out"),
        (3, 15.0, "fan_out"),
        (8, 15.0, "fan_out"),
        # B: peaks_per_sec (fan_out=5, k=9)
        (5, 5.0, "peaks_per_sec"),
        (5, 10.0, "peaks_per_sec"),
        (5, 20.0, "peaks_per_sec"),
    ]
    for fan_out, peaks_per_sec, experiment in experiments:
        main(fan_out=fan_out, peaks_per_sec=peaks_per_sec, experiment=experiment)