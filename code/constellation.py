from typing import Tuple, List, Optional
import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter
import matplotlib.pyplot as plt
from audio import load_audio

def compute_spectrogram(audio: np.ndarray, sr: int = 8000, n_fft: int = 1024, hop_length: int = 512, window: str = "hann",) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the Short-Time Fourier Transform (STFT) for spectogram.

    Param
        audio : np.ndarray (1D audio time-series array)
        sr : int, default=8000 (Sampling rate in Hz)
        n_fft : int, default=1024 (FFT window size)
        hop_length : int, default=512 (number of audio samples between STFT columns)
        window : str, default="hann" (Type of window function to apply)

    Ret
        spectrogram : np.ndarray (2D array of shape (n_freq_bins, n_time_frames) representing magnitude)
        freqs : np.ndarray (1D array of frequency bin center frequencies (Hz))
        times : np.ndarray (1D array of time frame center times (seconds))
    """

    hann = np.hanning(n_fft)
    frames = []

    for start in range(0, len(audio) - n_fft + 1, hop_length):
        segment = audio[start : start + n_fft]
        
        windowed = segment * hann
        
        fft_res = np.fft.rfft(windowed)
        
        mag = np.abs(fft_res)
        mag_db = 20 * np.log10(mag + 1e-10)
        
        frames.append(mag_db)

    
    spectrogram = np.column_stack(frames)
    frequencies = np.fft.rfftfreq(n_fft, d=1/sr)

    num_frames = spectrogram.shape[1]
    times = np.arange(num_frames) * (hop_length / sr)

    return spectrogram, frequencies, times


def extract_peaks(spectrogram: np.ndarray, neighborhood_size: Tuple[int, int] = (20, 20), amp_min_db: Optional[float] = -60.0, peaks_per_sec: Optional[float] = None, sr: int = 8000, n_fft: int = 1024, hop_length: int = 512) -> List[Tuple[int, int]]:
    """
    Extract energy peaks from a spectrogram using a maximum filter.

    Param:
        spectrogram : np.ndarray (spectrogram of shape (n_freq_bins, n_time_frames))
        neighborhood_size : Tuple[int, int], default=(20, 20) (size for the local maximum filter)
        amp_min_db : Optional[float], default=-60.0 (absolute minimum amplitude threshold in dB to reject digital silence and near-silence)
        peaks_per_sec : Optional[float], default=None (density control quota per second across all bands)
        sr : int, default=8000 (sampling rate in Hz)
        n_fft : int, default=1024 (FFT window size)
        hop_length : int, default=512 (number of audio samples between STFT columns)

    Ret:
        peaks : List[Tuple[int, int]] (List of (freq_idx, time_idx) coordinates)
    """

    # 1. Bandes en bins (la primera comença a 100 Hz per ignorar DC/brunzits)
    band_edges_hz = [100, 250, 500, 1000, 2000, 4000]
    bins = [int(f * n_fft / sr) for f in band_edges_hz]
    num_bands = len(bins) - 1

    # Quota de pics per cada banda i finestra d'1 segon
    frames_per_sec = max(1, int(round(sr / hop_length)))
    peaks_per_band_win = max(1, int(round(peaks_per_sec / num_bands))) if peaks_per_sec is not None else None
    n_frames = spectrogram.shape[1]

    # 2. Detecció global de màxims locals sobre tot l'espectrograma
    local_max = maximum_filter(spectrogram, neighborhood_size)
    is_local_max = (spectrogram == local_max)
    if amp_min_db is not None:
        is_local_max = is_local_max & (spectrogram >= amp_min_db)

    all_peaks = []

    # 3. Repartiment de la quota per bandes i finestres d'1 segon
    for i in range(num_bands):
        b_start, b_end = bins[i], bins[i + 1]
        band_mask = is_local_max[b_start:b_end, :]
        band_spec = spectrogram[b_start:b_end, :]

        kept_f, kept_t = [], []
        for t_start in range(0, n_frames, frames_per_sec):
            win_mask = band_mask[:, t_start : t_start + frames_per_sec]
            if win_mask.size == 0:
                continue

            w_f, w_t = np.where(win_mask)
            w_t = w_t + t_start  # Recuperar índex temporal global

            # Aplicar quota per finestra si està activada
            if peaks_per_band_win is not None and len(w_f) > peaks_per_band_win:
                amplitudes = band_spec[w_f, w_t]
                top_indices = np.argsort(amplitudes)[::-1][:peaks_per_band_win]
                w_f, w_t = w_f[top_indices], w_t[top_indices]

            kept_f.append(w_f)
            kept_t.append(w_t)

        f_idx = np.concatenate(kept_f) if kept_f else np.array([], dtype=int)
        t_idx = np.concatenate(kept_t) if kept_t else np.array([], dtype=int)

        # Guardar coordenades recuperant la fila original (f_idx + b_start)
        for f, t in zip(f_idx + b_start, t_idx):
            all_peaks.append((int(f), int(t)))

    return all_peaks
    


def plot_constellation(spectrogram: np.ndarray, times: np.ndarray, freqs: np.ndarray, peaks: List[Tuple[int, int]], title: str = "Constellation Map", save_path: Optional[str] = None,) -> None:
    """
    Plot spectrogram and constellation map overlayed.

    Param:
        spectrogram : np.ndarray
        times : np.ndarray (time axis values (seconds))
        freqs : np.ndarray (frequency axis values (Hz))
        peaks : List[Tuple[int, int]] (extracted (freq_idx, time_idx) peak coordinates)
        title : str
        save_path : Optional[str], default=None
    """

    extent = [times[0], times[-1], freqs[0], freqs[-1]]
    plt.imshow(spectrogram, aspect="auto", origin="lower", extent=extent)

    if peaks:
        f_idx, t_idx = zip(*peaks)
        plt.scatter(times[list(t_idx)], freqs[list(f_idx)], c="red", s=20, marker="x")

    plt.title(title)
    plt.xlabel("time (s)")
    plt.ylabel("frequency (Hz)")

    if save_path:
        plt.savefig(save_path)
        # plt.show()
    else:
        plt.show()

    plt.close()



if __name__ == "__main__":
    from pathlib import Path
    from audio import slice_audio

    print("constellation.py")

    ROOT = Path(__file__).resolve().parent.parent
    OUT = ROOT / "output" / "figures"
    OUT.mkdir(parents=True, exist_ok=True)

    audio, sr = load_audio(ROOT / "data/raw/fma_small/000/000002.mp3")
    audio = slice_audio(audio, sr, start_sec=5.0, duration_sec=10.0)

    spectrogram, freqs, times = compute_spectrogram(audio, sr, n_fft=1024, hop_length=512)
    peaks = extract_peaks(spectrogram, neighborhood_size=(20, 20), amp_min_db=-60.0,
                          peaks_per_sec=15.0, sr=sr, n_fft=1024, hop_length=512)
    print(f"Peaks: {len(peaks)} in 10 s")

    fig, ax = plt.subplots(figsize=(3.5, 2.3))

    # Espectrograma amb més contrast i eix de freqüència logarítmic
    vmin, vmax = np.percentile(spectrogram, [5, 99.5])
    ax.pcolormesh(times, freqs, spectrogram, shading="auto", cmap="Greys",
                  vmin=vmin, vmax=vmax, rasterized=True)
    ax.set_yscale("log")
    ax.set_ylim(80, 4000)
    ax.set_yticks([100, 250, 500, 1000, 2000, 4000])
    ax.set_yticklabels(["100", "250", "500", "1k", "2k", "4k"])
    ax.minorticks_off()

    # Pics
    f_idx, t_idx = zip(*peaks)
    ax.scatter(times[list(t_idx)], freqs[list(f_idx)], c="red", s=6, marker="x", linewidths=0.6)

    # Vores de les bandes
    for edge in [100, 250, 500, 1000, 2000]:
        ax.axhline(edge, color="tab:blue", ls="--", lw=0.6)

    ax.set_xlabel("Time (s)", fontsize=8)
    ax.set_ylabel("Frequency (Hz)", fontsize=8)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "constellation.pdf", dpi=300)
    print(f"Saved: {OUT / 'constellation.pdf'}")