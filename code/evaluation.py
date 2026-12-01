from typing import List, Dict, Tuple, Any, Optional
from pathlib import Path
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import soundfile as sf
import json
from audio import load_audio, slice_audio, add_noise
from index import FingerprintIndex
from matcher import AudioMatcher


CORRUPTED_IDS = {"098565", "098567", "098569", "099134", "108925", "133297"}

def get_fma_path(fma_dir: Path, song_id: str) -> Path:
    """Reconstrueix la ruta d'una pista FMA a partir del seu song_id (ex. '000002' -> fma_dir/000/000002.mp3)."""
    return fma_dir / song_id[:3] / f"{song_id}.mp3"

def create_or_load_dataset_split(fma_dir: Path, split_path: Path, n_in_db: int = 7000, random_seed: int = 42) -> Dict[str, List[str]]:

    
    if split_path.exists():
        with open(split_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if data.get("n_in_db") != n_in_db or data.get("random_seed") != random_seed:
            raise ValueError(
                f"Partició existent a {split_path} té n_in_db={data.get('n_in_db')}, "
                f"seed={data.get('random_seed')}, però has demanat n_in_db={n_in_db}, seed={random_seed}."
            )
        return data

    # Filtrem els corruptes i qualsevol fitxer il·legible o massa curt (< 10s)
    valid_ids = []
    for p in sorted(fma_dir.glob("*/*.mp3")):
        if p.stem in CORRUPTED_IDS:
            continue
        try:
            if sf.info(str(p)).duration >= 10.0:
                valid_ids.append(p.stem)
        except Exception:
            continue

    rng = np.random.default_rng(random_seed)
    rng.shuffle(valid_ids)

    split_data = {
        "n_in_db": n_in_db,
        "random_seed": random_seed,
        "in_db": sorted(valid_ids[:n_in_db]),
        "out_of_db": sorted(valid_ids[n_in_db:]),
    }

    split_path.parent.mkdir(parents=True, exist_ok=True)
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=2)

    return split_data


def generate_query_samples(
    in_db_ids: List[str],
    out_of_db_ids: List[str],
    fma_dir: Path,
    durations: List[float] = [3.0, 5.0, 10.0],
    conditions: List[Tuple[str, Optional[float]]] = [
        ("clean", None),
        ("white_noise", 10.0),
        ("white_noise", 5.0),
        ("white_noise", 0.0),
    ],
    queries_per_track: int = 1,
    dev_ratio: float = 0.2,
    random_seed: int = 42,
    save_path: Optional[Path] = None,
) -> List[dict]:
    """
    Generate a reproducible, fixed evaluation query list across tracks, durations,
    and noise conditions using decoupled random streams.

    Parameters
    ----------
    in_db_ids : List[str]
        Track IDs (stems) present in the fingerprint index.
    out_of_db_ids : List[str]
        Track IDs excluded from the index (used to measure false positive rate).
    fma_dir : Path
        Root directory of the FMA dataset (containing 000/, 001/, ... subdirectories).
    durations : List[float], default=[3.0, 5.0, 10.0]
        Query snippet durations in seconds.
    conditions : List[Tuple[str, Optional[float]]]
        List of (condition_name, snr_db) pairs applied to each base snippet.
    queries_per_track : int, default=1
        Number of base snippets sampled per track and duration.
    dev_ratio : float, default=0.2
        Exact fraction of tracks assigned to the 'dev' split (applied separately
        to in-db and out-of-db tracks).
    random_seed : int, default=42
        Master seed split into independent streams for splits, offsets, and noise.
    save_path : Optional[Path], default=None
        If provided, saves the resulting query list as JSON.

    Returns
    -------
    query_specs : List[dict]
        List of query dictionaries containing query_id, song_id, ground_truth_id,
        split, start_sec, duration_sec, condition, snr_db, and noise_seed.
    """
    # Generadors independents perquè afegir condicions no alteri grups ni talls
    ss = np.random.SeedSequence(random_seed)
    seed_split, seed_offsets, seed_noise = ss.spawn(3)
    rng_split = np.random.default_rng(seed_split)
    rng_offsets = np.random.default_rng(seed_offsets)
    rng_noise = np.random.default_rng(seed_noise)

    # 1. Assignació exacta de grups ('dev' vs 'test') per separat per a dins i fora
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
        + [(sid, False, "test") for sid in out_shuffled[n_dev_out:]]
    )
    # Ordenem per song_id per mantenir ordre determinista independent del shuffle
    track_records.sort(key=lambda x: x[0])

    # 2. Generació dels talls base (independent de les condicions de soroll)
    base_snippets = []
    for song_id, is_in_db, split in track_records:
        file_path = get_fma_path(fma_dir, song_id)
        try:
            total_dur = sf.info(str(file_path)).duration
        except Exception:
            continue  # Fitxer corrupte o il·legible

        for dur in durations:
            if total_dur < dur:
                continue  # Cançó més curta que la consulta demanada
            for _ in range(queries_per_track):
                start_sec = float(rng_offsets.uniform(0.0, total_dur - dur))
                base_snippets.append((song_id, is_in_db, split, round(start_sec, 4), dur))

    # 3. Expansió de condicions i llavors de soroll sobre cada tall base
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


def evaluate_queries(
    query_specs: List[dict],
    fma_dir: Path,
    index: FingerprintIndex,
    matcher: AudioMatcher,
    hash_fn: callable,
    config: Dict[str, any],
    save_csv_path: Optional[Path] = None,
) -> pd.DataFrame:
    records = []
    cached_id = None
    cached_audio = None
    cached_sr = None

    for q in query_specs:
        # Evitem recarregar el mateix MP3 si les consultes van seguides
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

        # 1. Soroll amb 'seed=' i avís explícit si arriba una condició desconeguda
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

        # 2. Mateix format string ('000002') a l'índex, consultes i resultats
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

def compute_metrics(
    predictions: List[dict],
) -> Dict[str, float]:
    """
    Compute identification accuracy, false positive rate, and mean query latency.

    Parameters
    ----------
    predictions : List[dict]
        List of prediction results with keys:
        - 'ground_truth_id': True song ID (or None if out-of-database query)
        - 'predicted_id': Predicted song ID (or None if rejected)
        - 'latency_ms': Query response time in milliseconds
        - 'score': Match peak vote score

    Returns
    -------
    metrics : Dict[str, float]
        Dictionary containing 'accuracy', 'false_positive_rate', 'mean_latency_ms'.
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

    return {
        "accuracy": accuracy,
        "false_positive_rate": fpr,
        "mean_latency_ms": mean_latency,
        "mean_match_latency_ms": mean_match_latency,
    }


def plot_tradeoff_curve(
    results_df: pd.DataFrame,
    x_metric: str = "index_size_mb",
    y_metric: str = "accuracy",
    group_by: str = "strategy",
    save_path: Optional[str] = None,
) -> None:
    """
    Plot trade-off curve between index size and identification accuracy.

    Parameters
    ----------
    results_df : pd.DataFrame
        DataFrame containing evaluation results for different configurations.
    x_metric : str, default="index_size_mb"
        Metric for x-axis.
    y_metric : str, default="accuracy"
        Metric for y-axis.
    group_by : str, default="strategy"
        Column used to group or color different compression variants.
    save_path : Optional[str], default=None
        Path to save generated figure.
    """
    plt.figure(figsize=(8, 5))

    for name, group in results_df.groupby(group_by):
        group = group.sort_values(x_metric)
        plt.plot(group[x_metric], group[y_metric], marker="o", label=str(name))

    plt.xlabel(x_metric)
    plt.ylabel(y_metric)
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.close()