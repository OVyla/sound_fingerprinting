"""
compression.py
==============
Fingerprint compression strategies:
1. Coarser frequency quantization (testing hash collision trade-offs).
2. Reduced peak density and fan-out (shortening posting lists).
3. Compact array-based storage (replacing Python dict/list pointer overhead with contiguous arrays).
"""

from typing import List, Tuple, Any, Optional
from pathlib import Path
import numpy as np

from index import FingerprintIndex


def quantize_frequency_bin(freq_bin: int, num_bits_kept: int, original_bits: int = 9) -> int:
    """
    Quantizes a frequency bin by keeping the `num_bits_kept` most significant bits.

    Precondition:
        0 <= freq_bin < (1 << original_bits). Not checked at runtime for
        performance, as this function is called millions of times. If `freq_bin`
        exceeds this range (e.g., 512 with original_bits=9), the output will
        overflow `num_bits_kept` bits (returning >= 2^num_bits_kept).
    

    Parameters
    ----------
    freq_bin : int
        Original frequency bin index.
    num_bits_kept : int
        Number of most significant bits to keep (e.g., 6 or 8 instead of 10).
    original_bits : int, default=9
        Original bit allocation for frequency.

    Returns
    -------
    quantized_bin : int
        Coarser frequency bin representation.
    """
    if num_bits_kept <= 0 or num_bits_kept > original_bits:
        raise ValueError(f"num_bits_kept ({num_bits_kept}) must be >= 1 anmd <= than {original_bits}.")
    
    bits_to_discard = original_bits - num_bits_kept

    if bits_to_discard == 0:
        return freq_bin
        
    return freq_bin >> bits_to_discard


class CompactArrayIndex:
    """
    Array-based inverted index replacement to eliminate Python dictionary
    and object pointer overhead.

    Stores all entries in flat, contiguous NumPy arrays:
    - hashes: np.ndarray (sorted uint32 or uint64)
    - song_ids: np.ndarray (uint32)
    - times: np.ndarray (uint32 or uint16)

    Uses binary search (`np.searchsorted`) or an offset array to locate posting ranges.
    """

    def __init__(self) -> None:
        self.hashes: Optional[np.ndarray] = None
        self.song_ids: Optional[np.ndarray] = None
        self.times: Optional[np.ndarray] = None
        self.song_metadata: dict = {}

    def build_from_entries(
        self,
        entries: List[Tuple[int, int, int]],
        metadata: Optional[dict] = None,
    ) -> None:
        """
        Build contiguous sorted arrays from a list of (hash_val, song_id, time_offset) tuples.

        Parameters
        ----------
        entries : List[Tuple[int, int, int]]
            All database entries.
        metadata : Optional[dict], default=None
            Mapping of song_id to metadata.
        """
        # TODO:
        # 1. Convert entries to structured NumPy array or parallel flat arrays.
        # 2. Sort arrays primarily by hash_val.
        # 3. Store in self.hashes, self.song_ids, self.times.
        raise NotImplementedError("TODO: Implement build_from_entries in compression.py")

    def lookup(self, hash_val: int) -> List[Tuple[int, int]]:
        """
        Look up postings using binary search (np.searchsorted).

        Parameters
        ----------
        hash_val : int
            Hash value to query.

        Returns
        -------
        postings : List[Tuple[int, int]]
            List of (song_id, time_offset) tuples.
        """
        # TODO: Use np.searchsorted to find start and end slice for hash_val
        raise NotImplementedError("TODO: Implement lookup in compression.py")

    def get_size_bytes(self) -> int:
        """
        Calculate the exact memory footprint of the contiguous NumPy arrays.

        Returns
        -------
        size_bytes : int
            Total bytes consumed by the NumPy arrays.
        """
        # TODO: Calculate sum of nbytes of internal arrays
        raise NotImplementedError("TODO: Implement get_size_bytes in compression.py")

    def save(self, file_path: str | Path) -> None:
        """
        Save compact index to disk as a binary .npz file.

        Parameters
        ----------
        file_path : str or Path
            Target file path.
        """
        # TODO: Save using np.savez_compressed or raw binary
        raise NotImplementedError("TODO: Implement save in compression.py")

    @classmethod
    def load(cls, file_path: str | Path) -> "CompactArrayIndex":
        """
        Load compact index from disk.

        Parameters
        ----------
        file_path : str or Path
            Path to .npz or binary index file.

        Returns
        -------
        index : CompactArrayIndex
            Loaded compact index.
        """
        # TODO: Load using np.load
        raise NotImplementedError("TODO: Implement load in compression.py")




if __name__ == "__main__":
    tests = [(100, 9, 100), (100, 6, 12), (103, 6, 12), (104, 6, 13), (164, 6, 20), (511, 6, 63), (511, 4, 15), (12, 4, 0),]

    for freq_bin, k, expected in tests:
        result = quantize_frequency_bin(freq_bin, k, original_bits=9)
        print(result)
        assert result == expected, f"({freq_bin}, {k}): {expected}, {result}"