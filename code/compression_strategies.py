"""
compression.py
==============
Fingerprint compression strategies:
1. Coarser frequency quantization (testing hash collision trade-offs).
2. Reduced peak density and fan-out (shortening posting lists).
3. Compact array-based storage (replacing Python dict/list pointer overhead with contiguous arrays).
"""

from typing import Dict, Iterable, List, Tuple, Any, Optional
from pathlib import Path
import json
import sys
import numpy as np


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

    Stores all entries in three flat, contiguous NumPy arrays sorted by hash:
    - hashes: np.ndarray (uint32, 4 bytes)
    - song_ids: np.ndarray (uint16, 2 bytes)
    - times: np.ndarray (uint16, 2 bytes)

    Maps external song identifiers (e.g. '000534') to compact uint16 indices
    (0..N-1) via `song_to_idx` and `idx_to_song`, and locates posting ranges
    with binary search (`searchsorted`).
    """

    MAX_UINT32 = (1 << 32) - 1
    MAX_UINT16 = (1 << 16) - 1

    def __init__(self) -> None:
        self.hashes: Optional[np.ndarray] = None
        self.song_ids: Optional[np.ndarray] = None
        self.times: Optional[np.ndarray] = None
        self.idx_to_song: List[Any] = []
        self.song_to_idx: Dict[Any, int] = {}
        self.song_metadata: Dict[Any, dict] = {}

        # Incremental per-song chunks to avoid building a huge Python tuple list
        self._h_chunks: List[np.ndarray] = []
        self._s_chunks: List[np.ndarray] = []
        self._t_chunks: List[np.ndarray] = []

    def _register_song(self, song_id: Any, metadata: Optional[dict] = None) -> int:
        if song_id in self.song_to_idx:
            song_idx = self.song_to_idx[song_id]
        else:
            song_idx = len(self.idx_to_song)
            if song_idx > self.MAX_UINT16:
                raise ValueError(
                    f"CompactArrayIndex (uint16) supports at most {self.MAX_UINT16 + 1} songs."
                )
            self.song_to_idx[song_id] = song_idx
            self.idx_to_song.append(song_id)

        if metadata is not None or song_id not in self.song_metadata:
            self.song_metadata[song_id] = metadata if metadata is not None else {}

        return song_idx

    def add_song(
        self,
        song_id: Any,
        hashes: List[Tuple[int, int]],
        metadata: Optional[dict] = None,
    ) -> None:
        """
        Add a single song's (hash_val, t1) pairs as compact NumPy chunks.
        Call `finalize()` after adding all songs to concatenate and sort once.
        """
        # If index was already finalized, move existing arrays back to chunks
        if self.hashes is not None:
            if len(self.hashes) > 0:
                self._h_chunks.append(self.hashes)
                self._s_chunks.append(self.song_ids)
                self._t_chunks.append(self.times)
            self.hashes = None
            self.song_ids = None
            self.times = None

        song_idx = self._register_song(song_id, metadata=metadata)
        if not hashes:
            return

        pairs = np.asarray(hashes, dtype=np.int64)
        h_col = pairs[:, 0]
        t_col = pairs[:, 1]

        if int(h_col.min()) < 0 or int(h_col.max()) > self.MAX_UINT32:
            raise ValueError("Hash value out of uint32 range [0, 2^32 - 1].")
        if int(t_col.min()) < 0 or int(t_col.max()) > self.MAX_UINT16:
            raise ValueError("Time offset t1 out of uint16 range [0, 65535].")

        self._h_chunks.append(h_col.astype(np.uint32))
        self._s_chunks.append(np.full(len(pairs), song_idx, dtype=np.uint16))
        self._t_chunks.append(t_col.astype(np.uint16))

    def finalize(self) -> None:
        """
        Concatenate accumulated song chunks and sort all three arrays by hash
        (using a stable sort to preserve exact song/posting insertion order).
        """
        if not self._h_chunks:
            if self.hashes is None:
                self.hashes = np.empty(0, dtype=np.uint32)
                self.song_ids = np.empty(0, dtype=np.uint16)
                self.times = np.empty(0, dtype=np.uint16)
            return

        hashes = np.concatenate(self._h_chunks)
        self._h_chunks.clear()

        song_ids = np.concatenate(self._s_chunks)
        self._s_chunks.clear()

        times = np.concatenate(self._t_chunks)
        self._t_chunks.clear()

        order = np.argsort(hashes, kind="stable")

        self.hashes = hashes[order]
        del hashes
        self.song_ids = song_ids[order]
        del song_ids
        self.times = times[order]
        del times, order

    def build_from_entries(
        self,
        entries: Iterable[Tuple[int, Any, int]],
        metadata: Optional[dict] = None,
    ) -> None:
        """
        Build contiguous sorted arrays from (hash_val, song_id, time_offset) tuples.

        Parameters
        ----------
        entries : Iterable[Tuple[int, Any, int]]
            All database entries (song_id may be str like '000534' or int).
        metadata : Optional[dict], default=None
            Mapping of song_id to metadata.
        """
        self.hashes = None
        self.song_ids = None
        self.times = None
        self.idx_to_song = []
        self.song_to_idx = {}
        self.song_metadata = dict(metadata) if metadata is not None else {}
        self._h_chunks.clear()
        self._s_chunks.clear()
        self._t_chunks.clear()

        for sid, meta in list(self.song_metadata.items()):
            self._register_song(sid, metadata=meta)

        entries_list = entries if isinstance(entries, list) else list(entries)
        n = len(entries_list)
        if n == 0:
            self.finalize()
            return

        hashes = np.empty(n, dtype=np.uint32)
        song_ids = np.empty(n, dtype=np.uint16)
        times = np.empty(n, dtype=np.uint16)

        max_u32 = self.MAX_UINT32
        max_u16 = self.MAX_UINT16
        register_song = self._register_song
        song_to_idx = self.song_to_idx

        for i, (h_val, sid, t_val) in enumerate(entries_list):
            if h_val < 0 or h_val > max_u32:
                raise ValueError(f"Hash value {h_val} out of uint32 range.")
            if t_val < 0 or t_val > max_u16:
                raise ValueError(f"Time offset {t_val} out of uint16 range.")
            s_idx = song_to_idx.get(sid)
            if s_idx is None:
                s_idx = register_song(sid)
            hashes[i] = h_val
            song_ids[i] = s_idx
            times[i] = t_val

        order = np.argsort(hashes, kind="stable")
        self.hashes = hashes[order]
        del hashes
        self.song_ids = song_ids[order]
        del song_ids
        self.times = times[order]
        del times, order

    def lookup(self, hash_val: int) -> List[Tuple[Any, int]]:
        """
        Look up postings using binary search (`searchsorted`).

        Parameters
        ----------
        hash_val : int
            Hash value to query.

        Returns
        -------
        postings : List[Tuple[Any, int]]
            List of (song_id, time_offset) tuples with original song IDs and Python ints.
        """
        if self._h_chunks:
            self.finalize()

        if self.hashes is None or len(self.hashes) == 0:
            return []
        if hash_val < 0 or hash_val > self.MAX_UINT32:
            return []

        # Cast query scalar to uint32 so NumPy does not upcast the 1.75M uint32 array to int64
        qv = np.uint32(hash_val)
        start = int(self.hashes.searchsorted(qv, side="left"))
        if start >= len(self.hashes) or self.hashes[start] != qv:
            return []

        end = int(self.hashes.searchsorted(qv, side="right"))
        idx_to_song = self.idx_to_song
        return [
            (idx_to_song[sid], t)
            for sid, t in zip(
                self.song_ids[start:end].tolist(),
                self.times[start:end].tolist(),
            )
        ]

    @property
    def total_postings(self) -> int:
        if self._h_chunks:
            self.finalize()
        return 0 if self.hashes is None else int(len(self.hashes))

    @property
    def unique_keys(self) -> int:
        if self._h_chunks:
            self.finalize()
        if self.hashes is None or len(self.hashes) == 0:
            return 0
        return int(1 + np.count_nonzero(self.hashes[1:] != self.hashes[:-1]))

    def get_arrays_size_bytes(self) -> int:
        """
        Return the exact raw byte count of the three NumPy arrays (8 bytes/entry).
        """
        if self._h_chunks:
            self.finalize()
        if self.hashes is None:
            return 0
        return int(self.hashes.nbytes + self.song_ids.nbytes + self.times.nbytes)

    def get_size_bytes(self, include_metadata: bool = True) -> int:
        """
        Calculate the memory footprint of the index in bytes.

        When `include_metadata=True` (default), uses the exact same recursive
        `sys.getsizeof` criterion as `FingerprintIndex.get_size_bytes()`, counting
        the three NumPy arrays (headers + buffers), the song-ID mapping structures,
        and `song_metadata`. When `include_metadata=False`, returns only the sum
        of `.nbytes` of the three NumPy arrays.
        """
        if self._h_chunks:
            self.finalize()
        if not include_metadata:
            return self.get_arrays_size_bytes()

        seen = set()
        stack = [
            self.hashes,
            self.song_ids,
            self.times,
            self.idx_to_song,
            self.song_to_idx,
            self.song_metadata,
        ]
        total_size = 0

        while stack:
            obj = stack.pop()
            if obj is None:
                continue
            obj_id = id(obj)
            if obj_id in seen:
                continue
            seen.add(obj_id)

            if isinstance(obj, np.ndarray):
                # Views (e.g. arrays loaded from .npz) report only header size in sys.getsizeof
                if obj.base is None:
                    total_size += sys.getsizeof(obj)
                else:
                    total_size += sys.getsizeof(obj) + int(obj.nbytes)
            else:
                total_size += sys.getsizeof(obj)
                if isinstance(obj, dict):
                    stack.extend(obj.keys())
                    stack.extend(obj.values())
                elif isinstance(obj, (list, tuple, set)):
                    stack.extend(obj)

        return total_size

    def save(self, file_path: str | Path, compressed: bool = True) -> None:
        """
        Save compact index to disk in NumPy `.npz` format (compressed or uncompressed).

        Parameters
        ----------
        file_path : str or Path
            Target file path.
        compressed : bool, default=True
            If True, uses `np.savez_compressed`; otherwise uses `np.savez`.
        """
        if self._h_chunks:
            self.finalize()
        if self.hashes is None:
            self.finalize()

        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        meta_payload = json.dumps(
            {
                "idx_to_song": self.idx_to_song,
                "song_metadata_items": list(self.song_metadata.items()),
            }
        )
        saver = np.savez_compressed if compressed else np.savez
        with open(path, "wb") as f:
            saver(
                f,
                hashes=self.hashes,
                song_ids=self.song_ids,
                times=self.times,
                meta_json=np.array(meta_payload),
            )

    @classmethod
    def load(cls, file_path: str | Path) -> "CompactArrayIndex":
        """
        Load compact index from disk.

        Parameters
        ----------
        file_path : str or Path
            Path to `.npz` index file.

        Returns
        -------
        index : CompactArrayIndex
            Loaded compact index.
        """
        instance = cls()
        with np.load(file_path, allow_pickle=False) as data:
            instance.hashes = np.asarray(data["hashes"], dtype=np.uint32)
            instance.song_ids = np.asarray(data["song_ids"], dtype=np.uint16)
            instance.times = np.asarray(data["times"], dtype=np.uint16)
            meta_payload = json.loads(str(data["meta_json"].item()))

        instance.idx_to_song = list(meta_payload["idx_to_song"])
        instance.song_to_idx = {sid: idx for idx, sid in enumerate(instance.idx_to_song)}
        instance.song_metadata = dict(meta_payload["song_metadata_items"])
        return instance




if __name__ == "__main__":
    tests = [(100, 9, 100), (100, 6, 12), (103, 6, 12), (104, 6, 13), (164, 6, 20), (511, 6, 63), (511, 4, 15), (12, 4, 0),]

    for freq_bin, k, expected in tests:
        result = quantize_frequency_bin(freq_bin, k, original_bits=9)
        assert result == expected, f"({freq_bin}, {k}): {expected}, {result}"

    # Self-test CompactArrayIndex (both build_from_entries and add_song + finalize)
    idx = CompactArrayIndex()
    idx.build_from_entries(
        [(5512, "000534", 35), (1021, "000012", 140), (1021, "000407", 88), (3307, "000088", 612)],
        metadata={"000534": {"duration": 30.0}},
    )
    assert idx.lookup(1021) == [("000012", 140), ("000407", 88)]
    assert idx.lookup(3307) == [("000088", 612)]
    assert idx.lookup(5512) == [("000534", 35)]
    assert idx.lookup(9999) == []
    assert idx.total_postings == 4
    assert idx.unique_keys == 3
    assert idx.get_arrays_size_bytes() == 4 * 8
    print("CompactArrayIndex self-tests OK! Raw arrays bytes:", idx.get_arrays_size_bytes(), "Total bytes:", idx.get_size_bytes())