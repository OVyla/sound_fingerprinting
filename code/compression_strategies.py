from typing import Dict, List, Tuple, Any, Optional
from pathlib import Path
import json
import sys
import numpy as np


def quantize_frequency_bin(freq_bin: int, num_bits_kept: int, original_bits: int = 9) -> int:
    """
    Quantizes a frequency bin by keeping the `num_bits_kept` most significant bits.


    Param: 
        freq_bin : Original frequency bin index.
        num_bits_kept : Number of most significant bits to keep
        original_bits : Original bit allocation for frequency.

    Ret
    quantized_bin 
    """


    if num_bits_kept <= 0 or num_bits_kept > original_bits:
        raise ValueError(f"num_bits_kept ({num_bits_kept}) must be >= 1 anmd <= than {original_bits}.")
    
    bits_to_discard = original_bits - num_bits_kept

    if bits_to_discard == 0:
        return freq_bin
        
    return freq_bin >> bits_to_discard


class CompactArrayIndex:
    """
    Array replacement to eliminate Python dictionary

    Stores all entries in three NumPy arrays sorted by hash:
    - hashes: np.ndarray (uint32, 4 bytes)
    - song_ids: np.ndarray (uint16, 2 bytes)
    - times: np.ndarray (uint16, 2 bytes)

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

        self._h_chunks: List[np.ndarray] = []
        self._s_chunks: List[np.ndarray] = []
        self._t_chunks: List[np.ndarray] = []

    def _register_song(self, song_id: Any, metadata: Optional[dict] = None) -> int:
        if song_id in self.song_to_idx:
            song_idx = self.song_to_idx[song_id]

        else:
            song_idx = len(self.idx_to_song)
            if song_idx > self.MAX_UINT16:
                raise ValueError(f"Maxim {self.MAX_UINT16 + 1} songs")

            
            self.song_to_idx[song_id] = song_idx
            self.idx_to_song.append(song_id)

        if metadata is not None or song_id not in self.song_metadata:
            self.song_metadata[song_id] = metadata if metadata is not None else {}

        return song_idx

    def add_song(self, song_id: Any, hashes: List[Tuple[int, int]], metadata: Optional[dict] = None) -> None:
        """
        Add a single song (hash_val, t1) pairs as NumPy chunks.
        """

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


        if int(h_col.min()) < 0 or int(h_col.max()) > self.MAX_UINT32:  # check for silent overflows 32 ans 16
            raise ValueError("Hash value out of uint32 range [0, 2^32 - 1].")
        if int(t_col.min()) < 0 or int(t_col.max()) > self.MAX_UINT16:
            raise ValueError("Time offset t1 out of uint16 range [0, 65535].")

        self._h_chunks.append(h_col.astype(np.uint32))
        self._s_chunks.append(np.full(len(pairs), song_idx, dtype=np.uint16))
        self._t_chunks.append(t_col.astype(np.uint16))

    def finalize(self) -> None:
        """
        ADD accumulated song chunks and sort all three arrays by hash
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


    def lookup(self, hash_val: int) -> List[Tuple[Any, int]]:
        """
        Para:
        - hash_val : Hash to query.

        Ret:
        - postings : List of (song_id, time_offset) tuples
        """
        if self._h_chunks:
            self.finalize()


        if self.hashes is None or len(self.hashes) == 0:
            return []
        if hash_val < 0 or hash_val > self.MAX_UINT32:
            return []
        

        qv = np.uint32(hash_val)
        start = int(self.hashes.searchsorted(qv, side="left"))
        if start >= len(self.hashes) or self.hashes[start] != qv:
            return []


        end = int(self.hashes.searchsorted(qv, side="right"))
        idx_to_song = self.idx_to_song


        return [(idx_to_song[sid], t) for sid, t in zip(self.song_ids[start:end].tolist(), self.times[start:end].tolist())]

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
        Calculate the memory of the index in bytes.

        """
        if self._h_chunks:
            self.finalize()
        if not include_metadata:
            return self.get_arrays_size_bytes()

        seen = set()
        stack = [self.hashes, self.song_ids, self.times, self.idx_to_song, self.song_to_idx, self.song_metadata]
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
            saver(f,hashes=self.hashes, song_ids=self.song_ids, times=self.times, meta_json=np.array(meta_payload)          )

    @classmethod
    def load(cls, file_path: str | Path) -> "CompactArrayIndex":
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

    idx = CompactArrayIndex()
    idx.add_song("000534", [(5512, 35)], metadata={"duration": 30.0})
    idx.add_song("000012", [(1021, 140)])
    idx.add_song("000407", [(1021, 88)])
    idx.add_song("000088", [(3307, 612)])
    idx.finalize()
    assert idx.lookup(1021) == [("000012", 140), ("000407", 88)]
    assert idx.lookup(3307) == [("000088", 612)]
    assert idx.lookup(5512) == [("000534", 35)]
    assert idx.lookup(9999) == []
    assert idx.total_postings == 4
    assert idx.unique_keys == 3
    assert idx.get_arrays_size_bytes() == 4 * 8
    print(" arrays bytes:", idx.get_arrays_size_bytes(), "Total bytes:", idx.get_size_bytes())