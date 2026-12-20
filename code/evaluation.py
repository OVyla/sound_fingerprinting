from typing import List, Dict, Tuple, Any, Optional
from pathlib import Path
import time
import numpy as np
import pandas as pd
import soundfile as sf
import json
from audio import load_audio, slice_audio, add_noise
from index import FingerprintIndex
from compression_strategies import CompactArrayIndex
from matcher import AudioMatcher


CORRUPTED_IDS = {"098565", "098567", "098569", "099134", "108925", "133297"}

def get_fma_path(fma_dir: Path, song_id: str) -> Path:
    return fma_dir / song_id[:3] / f"{song_id}.mp3"

def create_or_load_dataset_split(fma_dir: Path, split_dir: Path, n_in_db: int = 1000, n_out_of_db: int = 200, random_seed: int = 42) -> Dict[str, List[str]]:
    """Load fixed indexed/out-of-index song ID lists, or create them once."""

    indexed_path = split_dir / "indexed.txt"
    out_path = split_dir / "out_of_index.txt"

    if indexed_path.exists() and out_path.exists():
        with open(indexed_path, "r", encoding="utf-8") as f:
            in_db = [line.strip() for line in f if line.strip()]
        with open(out_path, "r", encoding="utf-8") as f:
            out_of_db = [line.strip() for line in f if line.strip()]
        return {"n_in_db": len(in_db), "n_out_of_db": len(out_of_db), "random_seed": random_seed, "in_db": in_db, "out_of_db": out_of_db}

    valid_ids = []

    for p in sorted(fma_dir.glob("*/*.mp3")):
        if p.stem in CORRUPTED_IDS:
            continue
        try:
            if sf.info(str(p)).duration >= 10.0:
                valid_ids.append(p.stem)
        except Exception:
            continue

    if len(valid_ids) < n_in_db + n_out_of_db:
        raise ValueError(f"Need valid: {n_in_db + n_out_of_db}")

    rng = np.random.default_rng(random_seed)
    rng.shuffle(valid_ids)

    in_db = sorted(valid_ids[:n_in_db])
    out_of_db = sorted(valid_ids[n_in_db : n_in_db + n_out_of_db])

    split_dir.mkdir(parents=True, exist_ok=True)
    with open(indexed_path, "w", encoding="utf-8") as f:
        f.write("\n".join(in_db) + "\n")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out_of_db) + "\n")

    return {"n_in_db": len(in_db), "n_out_of_db": len(out_of_db), "random_seed": random_seed, "in_db": in_db, "out_of_db": out_of_db}


def generate_query_samples(in_db_ids: List[str], out_of_db_ids: List[str], fma_dir: Path, durations: List[float] = [5.0, 10.0], conditions: List[Tuple[str, Optional[float]]] = [("clean", None), ("white_noise", 10.0), ("white_noise", 0.0)], queries_per_track: int = 1, dev_ratio: float = 0.2, random_seed: int = 42, save_path: Optional[Path] = None) -> List[dict]:
    """
     fixed evaluation query list across tracks, durations and noise conditions 

    Param:
    in_db_ids : List[str] (Track IDs in the fingerprint index)s
    out_of_db_ids : List[str] (Track IDs excluded from the index (measure fpr))
    fma_dir : Path
    durations : List[float], default=[3.0, 5.0, 10.0] (Query durations in sec)
    conditions : List[Tuple[str, Optional[float]]]
    queries_per_track : int, default=1 (base extracts sampled per track and duration)
    dev_ratio : float, default=0.2 (in-db and out-db ratio tracks)
    random_seed : int, default=42
    save_path : Optional[Path], default=None

    Returns:
    query_specs : List[dict] (List of query dictionaries containing query_id, song_id, ground_truth_id, split, start_sec, duration_sec, condition, snr_db, and noise_seed)
    """


    ss = np.random.SeedSequence(random_seed)
    seed_split, seed_offsets, seed_noise = ss.spawn(3)
    rng_split = np.random.default_rng(seed_split)
    rng_offsets = np.random.default_rng(seed_offsets)
    rng_noise = np.random.default_rng(seed_noise)

    in_shuffled = list(in_db_ids)
    out_shuffled = list(out_of_db_ids)
    rng_split.shuffle(in_shuffled)
    rng_split.shuffle(out_shuffled)


    n_dev_in = int(round(len(in_shuffled) * dev_ratio))
    n_dev_out = int(round(len(out_shuffled) * dev_ratio))


    track_records = (
        [(sid, True, "dev") for sid in in_shuffled[:n_dev_in]]
        + [(sid, True, "test") for sid in in_shuffled[n_dev_in:]]
        + [(sid, False, "dev") for sid in out_shuffled[:n_dev_out]]
        + [(sid, False, "test") for sid in out_shuffled[n_dev_out:]])
    track_records.sort(key=lambda x: x[0])

    base_snippets = []
    for song_id, is_in_db, split in track_records:
        file_path = get_fma_path(fma_dir, song_id)
        try:
            total_dur = sf.info(str(file_path)).duration
        except Exception:
            continue  # corrupted

        for dur in durations:
            if total_dur < dur:
                continue  # song too short
            for _ in range(queries_per_track):
                start_sec = float(rng_offsets.uniform(0.0, total_dur - dur))
                base_snippets.append((song_id, is_in_db, split, round(start_sec, 4), dur))

    query_specs = []
    query_id = 0
    for song_id, is_in_db, split, start_sec, dur in base_snippets:
        for cond_name, snr_db in conditions:
            noise_seed = int(rng_noise.integers(0, 2**31 - 1)) if snr_db is not None else None
            query_specs.append({
                "query_id": query_id,
                "song_id": song_id,
                "ground_truth_id": song_id if is_in_db else None,
                "split": split,
                "start_sec": start_sec,
                "duration_sec": dur,
                "condition": cond_name,
                "snr_db": snr_db,
                "noise_seed": noise_seed,
            })
            query_id += 1

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(query_specs, f, indent=2)

    return query_specs


def evaluate_queries(query_specs: List[dict], fma_dir: Path, index: FingerprintIndex, matcher: AudioMatcher, hash_fn: callable, config: Dict[str, any], save_csv_path: Optional[Path] = None) -> pd.DataFrame:
    records = []
    cached_id = None
    cached_audio = None
    cached_sr = None

    for q in query_specs:
        if q["song_id"] != cached_id:
            file_path = get_fma_path(fma_dir, q["song_id"])
            cached_audio, cached_sr = load_audio(str(file_path))
            cached_id = q["song_id"]

        segment = slice_audio(
            cached_audio,
            cached_sr,
            start_sec=q["start_sec"],
            duration_sec=q["duration_sec"],
        )

        # Noise
        if q["condition"] == "clean":
            pass
        elif q["condition"] == "white_noise":
            segment = add_noise(
                segment,
                noise_type="white_noise",
                snr_db=q["snr_db"],
                seed=q["noise_seed"],
            )
        else:
            raise ValueError(f"Condició de soroll desconeguda: '{q['condition']}'")


        t0 = time.perf_counter()
        q_hashes, _ = hash_fn(segment, cached_sr, config)
        t_match = time.perf_counter()
        res = matcher.match(q_hashes, index)
        match_latency_ms = (time.perf_counter() - t_match) * 1000.0
        latency_ms = (time.perf_counter() - t0) * 1000.0


    
        top_cand = max(res.all_scores, key=res.all_scores.get) if res.all_scores else None
        top_score = res.all_scores[top_cand] if top_cand is not None else 0

        records.append({
            "query_id": q["query_id"],
            "song_id": q["song_id"],
            "ground_truth_id": q["ground_truth_id"],
            "predicted_id": res.song_id,
            "top_candidate_id": top_cand,
            "score": top_score,
            "offset_frame": res.offset_frame,
            "confidence": res.confidence,
            "split": q["split"],
            "duration_sec": q["duration_sec"],
            "condition": q["condition"],
            "snr_db": q["snr_db"],
            "latency_ms": round(latency_ms, 3),
            "match_latency_ms": round(match_latency_ms, 3),
        })


    df = pd.DataFrame(records)

    if save_csv_path is not None:
        save_csv_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_csv_path, index=False)


    return df

def compute_metrics(predictions: List[dict]) -> Dict[str, float]:
    """
    identification accuracy, false positive rate, and mean query latency

    Param:
    predictions : List[dict]
        - 'ground_truth_id': True song ID (or None if out-of-database query)
        - 'predicted_id': Predicted song ID (or None if rejected)
        - 'latency_ms': Query response time in milliseconds
        - 'score': Match peak vote score

    Ret
    
    metrics : Dictionary containing 'accuracy', 'false_positive_rate', 'mean_latency_ms'.
    """
    in_db = [p for p in predictions if pd.notna(p["ground_truth_id"])]
    out_db = [p for p in predictions if pd.isna(p["ground_truth_id"])]

    accuracy = (
        sum(p["predicted_id"] == p["ground_truth_id"] for p in in_db) / len(in_db)
        if in_db else 0.0
    )
    fpr = (
        sum(pd.notna(p["predicted_id"]) for p in out_db) / len(out_db)
        if out_db else 0.0
    )
    mean_latency = float(np.mean([p["latency_ms"] for p in predictions])) if predictions else 0.0
    mean_match_latency = float(np.mean([p["match_latency_ms"] for p in predictions])) if predictions else 0.0

    return {"accuracy": accuracy, "false_positive_rate": fpr, "mean_latency_ms": mean_latency, "mean_match_latency_ms": mean_match_latency}


def summarize_evaluation_df(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute overall and per-condition metrics from an evaluation DataFrame."""
    return {
        "overall": compute_metrics(df.to_dict("records")),
        "by_condition": {
            f"{dur:g}s_{cond}" + ("" if cond == "clean" else f"_{snr:g}dB"): compute_metrics(group.to_dict("records"))
            for (dur, cond, snr), group in df.groupby(["duration_sec", "condition", "snr_db"], dropna=False)
        },
    }


