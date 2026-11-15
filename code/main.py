from audio import load_audio, slice_audio
from constellation import compute_spectrogram, extract_peaks
from collections import Counter
from hashing import generate_hashes
from index import FingerprintIndex
from matcher import AudioMatcher
from pathlib import Path
import tracemalloc
import time
from datetime import datetime
import json





PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIO_DIR = PROJECT_ROOT / "data" 
FMA_SMALL = AUDIO_DIR / "raw" / "fma_small"
INDICES_DIR = AUDIO_DIR / "indices"
REPORTS_DIR = PROJECT_ROOT / "output" / "reports"







CONFIG = {
    "n_fft": 1024,
    "hop_length": 512,
    "neighborhood_size": (20, 20),
    "amp_min_percentile": 75.0,
    "peaks_per_sec": 15.0,
    
    "fan_out": 5,
    "dt_min": 1,
    "dt_max": 50,
    "df_max": None,
    "bits_f": 10,
    "bits_dt": 10,

}



def audio_hash(audio, sr, config):

    spectrogram, _, _= compute_spectrogram(
        audio, 
        sr, 
        n_fft=config["n_fft"], 
        hop_length=config["hop_length"]
    )

    peaks = extract_peaks(
        spectrogram, 
        neighborhood_size=config["neighborhood_size"], 
        amp_min_percentile=config["amp_min_percentile"], 
        peaks_per_sec=config["peaks_per_sec"],
        sr=sr, 
        n_fft=config["n_fft"], 
        hop_length=config["hop_length"]
    )

    hashes = generate_hashes(
        peaks=peaks,
        fan_out=config["fan_out"],
        dt_min=config["dt_min"],
        dt_max=config["dt_max"],
        df_max=config["df_max"],
        bits_f=config["bits_f"],
        bits_dt=config["bits_dt"]
    )

    return hashes, len(peaks)





def main():
    print("1 - Compute index")
    audio_files = sorted(FMA_SMALL.glob("*/*.mp3"))[:20]

    

    tracemalloc.start()

    index = FingerprintIndex()
    t_start = time.perf_counter()

    failed_files = []
    total_duration_sec = 0.0

    
    for file in audio_files:
        try:
            audio, sr = load_audio(str(file))
            duration_sec = len(audio) / sr
            hashes, num_peaks = audio_hash(audio, sr, CONFIG)
            index.add_song(file.stem, hashes, metadata={"duration": duration_sec})
            total_duration_sec += duration_sec
            print(f"{file.name} -> pics: {num_peaks} | hashes: {len(hashes)}")
            
        except Exception as e:
            failed_files.append((file.name, str(e)))
            print(f"[ERROR] {file.name}: {e}")


    elapsed_time = time.perf_counter() - t_start
    ram_bytes, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()
        
    INDICES_DIR.mkdir(parents=True, exist_ok=True)
    index_path = INDICES_DIR / f"index_{len(audio_files)}_songs.pkl"
    index.save(index_path)


    disc_memory = index_path.stat().st_size
    idx_memory = index.get_size_bytes()

    unique_keys = len(index.table)
    total_postings = sum(len(postings) for postings in index.table.values())



    print(f"\n\ndisc_memory: {disc_memory}")
    print(f"idx_memory: {idx_memory}\n")
    print(f"ram usage: {ram_bytes}\n")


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
    report_path = REPORTS_DIR / f"output_{n}.json"

    report_data = {
        "timestamp": timestamp,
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
            "disk_bytes_per_posting": round(disk_bytes_per_posting, 2),
            "disk_mb_per_hour": round(disk_mb_per_hour, 2),
            "mem_bytes_per_posting": round(mem_bytes_per_posting, 2),
            "mem_mb_per_hour": round(mem_mb_per_hour, 2),
        }
    }

    with open(report_path, "x", encoding="utf-8") as f:
        json.dump(report_data, f, indent=4)


    print(f"\nSAVED AT: {report_path}\n\n\n")





    print("\nVERIFICATION 1")
    matcher = AudioMatcher(min_score_threshold=10)

    print("Aligned query")

    audio_in, sr = load_audio(audio_files[0])
    q_aligned = slice_audio(audio_in, sr, start_sec=10.24, duration_sec=5.0)
    hashes_aligned, _ = audio_hash(q_aligned, sr, CONFIG)
    res_aligned = matcher.match(hashes_aligned, index)
    print(f"Real: {audio_files[0].stem}) -> Predicció: {res_aligned.song_id} | Score: {res_aligned.score} | Offset: {res_aligned.offset_frame} | Conf: {res_aligned.confidence:.2f}")

    print("\nNot aligned query")
    q_misaligned = slice_audio(audio_in, sr, start_sec=10.2516, duration_sec=5.0)
    hashes_misaligned, _ = audio_hash(q_misaligned, sr, CONFIG)
    res_misaligned = matcher.match(hashes_misaligned, index)
    print(f"Real: {audio_files[0].stem}) -> Predicció: {res_misaligned.song_id} | Score: {res_misaligned.score} | Offset: {res_misaligned.offset_frame} | Conf: {res_misaligned.confidence:.2f}")


    print("\nNot in DB")

    all_fma_files = sorted(FMA_SMALL.glob("*/*.mp3"))
    out_of_db_file = all_fma_files[-1]  
    audio_out, sr = load_audio(out_of_db_file)
    q_out = slice_audio(audio_out, sr, start_sec=5.0, duration_sec=5.0)
    hashes_out, _ = audio_hash(q_out, sr, CONFIG)
    res_out = matcher.match(hashes_out, index)
    print(f"Real: {out_of_db_file.stem}) -> Predicció: {res_out.song_id} | Score: {res_out.score} | Conf: {res_out.confidence:.2f}")







        
if __name__ == "__main__":
    main()



    

