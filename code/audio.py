from pathlib import Path
from typing import Tuple, Optional
import numpy as np
import soundfile as sf
import soxr
try:
    import sounddevice as sd
except Exception:
    sd = None



DEFAULT_SAMPLE_RATE: int = 8000


def load_audio(file_path: str | Path, target_sr: int = DEFAULT_SAMPLE_RATE, mono: bool = True,) -> Tuple[np.ndarray, int]:
    """
    1. Load an audio file
    2. convert it to mono
    3. resample to the target sample rate.

    Param:
        file_path : str (Path to the audio file.)
        target_sr : int, default=8000 (Target sample rate in Hz (we want to reduce dimensionality))
        mono : bool, default=True (Whether to convert stereo-channel audio to mono)

    Ret:
        audio : np.ndarray (array of audio samples (normalized between -1.0 and 1.0))
        sr : int (Sample rate of the returned audio (equal to target_sr))
    """


    audio, original_sr = sf.read(file_path)

    if mono and audio.ndim > 1:  # if mono and there's more than 1 audio channel
        audio = np.mean(audio, axis=1)

    audio_resampled = soxr.resample(audio, original_sr, target_sr)  # resampling

    return audio_resampled, target_sr


def slice_audio(audio: np.ndarray, sr: int, start_sec: float, duration_sec: float,) -> np.ndarray:
    """
    Extract a slice of audio given a start time and duration in seconds.

    Param:
        audio : np.ndarray (Audio signal array)
        sr : int (Sample rate in Hz)
        start_sec : float (start offset in seconds).
        duration_sec : float (duration of the snippet in sec)

    Ret:
        np.ndarray

    """

    return audio[int(sr*start_sec):int((sr*start_sec)+(sr*duration_sec))]





def add_noise(audio: np.ndarray, snr_db: float, noise_type: str = "white_noise", seed: Optional[int] = None, noise_audio: Optional[np.ndarray] = None,) -> np.ndarray:
    """
    Add noise to an audio signal at a specified Signal-to-Noise Ratio (SNR).

    Param
        audio : np.ndarray (clean signal audio)    
        snr_db : float (target SNR in db)
        
        noise_type : str, default="white_noise" (Type of noise: "white", "ambient", or "speech")
        seed : Optional[int], default=None (random seed for reproducible noise generation or offset selection)
        noise_audio : Optional[np.ndarray], default=None (background noise track to mix if noise_type is "ambient" or "speech")

    Ret
        noisy_audio : np.ndarray
    """

    p_signal = np.mean(audio ** 2)

    target_p_noise = p_signal / (10 ** (snr_db / 10))


    rng = np.random.default_rng(seed)



    if noise_type == "white_noise":
        noise = rng.standard_normal(len(audio))
    else:
        if noise_audio is None:
            raise Exception("no 'noise_audio' was passed to 'add_noise'")
        else:
            # Si el soroll és més curt que l'àudio, el repetim fins a cobrir la longitud
            if len(noise_audio) < len(audio):
                repeats = int(np.ceil(len(audio) / len(noise_audio)))
                noise_audio = np.tile(noise_audio, repeats)

            # Agafem un tram de la longitud exacta (amb inici aleatori segons la llavor)
            max_start = len(noise_audio) - len(audio)
            start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
            noise = noise_audio[start : start + len(audio)]

    p_noise = np.mean(noise ** 2)



    factor = (target_p_noise / p_noise) ** (1/2)

    return audio + (factor * noise)



if __name__ == "__main__":
    print("audio.py")


    carpeta= Path("/home/oriol/Documents/Computer_based_sound_production_lab/sound_fingerprinting/data/raw/fma_small/000")

    for element in carpeta.iterdir():
        audio, sr = load_audio(element)
        print(f"{element.name}: {audio.shape} - {sr}")

    audio, sr = load_audio("/home/oriol/Documents/Computer_based_sound_production_lab/sound_fingerprinting/data/raw/fma_small/000/000002.mp3")
    print(f"Original audio length: {audio[0].size}")

    audio3 = slice_audio(audio, sr, 0, 3)
    audio5 = slice_audio(audio, sr, 0, 5)
    audio10 = slice_audio(audio, sr, 0, 10)

    print(f"Trimmed audio 3 sec length: {audio3.size}")
    print(f"Trimmed audio 5 sec length: {audio5.size}")
    print(f"Trimmed audio 10 sec length: {audio10.size}")

    audio_noise = add_noise(audio, 10.0, "white_noise")
    sd.play(audio_noise, sr)
    sd.wait()






