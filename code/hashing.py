from typing import List, Tuple, Optional
from dataclasses import dataclass
import numpy as np
from compression_strategies import quantize_frequency_bin


@dataclass(frozen=True)
class Landmark:
    f1: int
    f2: int
    dt: int
    t1: int


def pack_hash(f1: int, f2: int, dt: int, bits_f: int = 10, bits_dt: int = 10) -> int:
    """
    Pack frequency pair (f1, f2) and relative time delta dt into a single integer hash.

    Equation:
        hash = (f1 << (bits_f + bits_dt)) | (f2 << bits_dt) | dt

    Parameters
        f1 : int (anchor peak)
        f2 : int (target peak)
        dt : int (Time frame difference between (t2 - t1))
        bits_f : int, default=10 (Number of bits for each frequency bin)
        bits_dt : int, default=10 (Number of bits for dt)

    Returns
        hash_val : int
    """


    mask_f = (1 << bits_f) - 1
    mask_dt = (1 << bits_dt) - 1


    f1_clean = f1 & mask_f
    f2_clean = f2 & mask_f
    dt_clean = dt & mask_dt


    f1_move = f1_clean << (bits_f + bits_dt)
    f2_move = f2_clean << (bits_dt)

    return f1_move | f2_move | dt_clean











def unpack_hash(hash_val: int, bits_f: int = 10, bits_dt: int = 10) -> Tuple[int, int, int]:
    """
    Unpack an integer hash back into (f1, f2, dt).

    Param
        hash_val : int
        bits_f : int, default=10
        bits_dt : int, default=10
    
    Ret
        (f1, f2, dt) : Tuple[int, int, int]
    """



    mask_f = (1 << bits_f) - 1
    mask_dt = (1 << bits_dt) - 1

    dt = hash_val & mask_dt
    f2 = (hash_val >> bits_dt) & mask_f
    f1 = (hash_val >> (bits_f + bits_dt)) & mask_f

    return (f1, f2, dt)
    


def generate_hashes(peaks: List[Tuple[int, int]], fan_out: int = 5, dt_min: int = 1, dt_max: int = 50, df_max: Optional[int] = None, bits_f: int = 9, bits_dt: int = 6, k: Optional[int] = None) -> List[Tuple[int, int]]:
    """
    Pair each anchor peak with up to `fan_out` subsequent peaks within a target zone,
    and generate bit-packed hashes associated with their anchor time offset.

    Param:
        peaks : List[Tuple[int, int]]
        fan_out : int, default=5
        dt_min : int, default=1
        dt_max : int, default=50
        df_max : Optional[int], default=None
        bits_f : int, default=9
            Number of bits of the original frequency bin.
        bits_dt : int, default=6
            Number of bits for dt.
        k : Optional[int], default=None
            Number of most significant frequency bits to keep and pack into the hash.
            If None, defaults to `bits_f` (no quantization).

    Returns:
        hashes : List[Tuple[int, int]]
    """

    effective_k = bits_f if k is None else k

    sorted_peaks = sorted(peaks, key=lambda p: (p[1], p[0]))
    hashes = []

    for i, (f1, t1) in enumerate(sorted_peaks):
        count = 0
        q_f1 = quantize_frequency_bin(f1, num_bits_kept=effective_k, original_bits=bits_f)

        for f2, t2 in sorted_peaks[i + 1 :]:
            dt = t2 - t1

            if dt < dt_min:
                continue
            if dt > dt_max:
                break
            if df_max is not None and abs(f2 - f1) > df_max:
                continue

            q_f2 = quantize_frequency_bin(f2, num_bits_kept=effective_k, original_bits=bits_f)

            hash_val = pack_hash(q_f1, q_f2, dt, bits_f=effective_k, bits_dt=bits_dt)
            hashes.append((hash_val, t1))

            count += 1
            if count >= fan_out:
                break

    return hashes



if __name__ == "__main__":
    print("hashing.py")

    