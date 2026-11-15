from typing import Dict, List, Tuple, Any, Optional
from collections import defaultdict
from pathlib import Path
import sys
import pickle
import numpy as np


class FingerprintIndex:
    """
    Standard Inverted Index for audio fingerprints.

    Maps:
        hash_value -> [(song_id, anchor_time_t1), ...]
    """

    def __init__(self) -> None:
        # Default dictionary storing posting lists: hash -> list of (song_id, t1)
        self.table: Dict[int, List[Tuple[Any, int]]] = defaultdict(list)
        self.song_metadata: Dict[Any, dict] = {}

    def add_song(self, song_id: int, hashes: List[Tuple[int, int]], metadata: Optional[dict] = None) -> None:
        """
        Add a song's fingerprints to the inverted index.

        Param
            song_id : int
            hashes : List[Tuple[int, int]] (list of (hash_value, t1) pairs)
            metadata : Optional[dict], default=None
        """

        self.song_metadata[song_id] = metadata if metadata is not None else {}


        for hash_val, t1 in hashes:
            self.table[hash_val].append((song_id, t1))




        

    def lookup(self, hash_val: int) -> List[Tuple[Any, int]]:
        """
        Get all (song_id, t1) matching a query hash.

        Param:
            hash_val : int (Hash value to query)

        Ret:
            postings : List[Tuple[Any, int]] (list of (song_id, t1) appearances in table)
        """


        return self.table.get(hash_val, [])

    

    def get_size_bytes(self) -> int:
        """
        Calculate the memory footprint of the index in bytes.

        Ret
            size_bytes : int
        """
        seen = set()
        stack = [self.table, self.song_metadata]
        total_size = 0

        while stack:
            obj = stack.pop()
            obj_id = id(obj)
            if obj_id in seen:
                continue
            seen.add(obj_id)

            total_size += sys.getsizeof(obj)
            if isinstance(obj, dict):
                stack.extend(obj.keys())
                stack.extend(obj.values())
            elif isinstance(obj, (list, tuple, set)):
                stack.extend(obj)

        return total_size

    def save(self, file_path: str | Path) -> None:
        """
        Serialize index to disk.

        """
        path = Path(file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "table": dict(self.table),
            "song_metadata": self.song_metadata,
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)

    @classmethod
    def load(cls, file_path: str | Path) -> "FingerprintIndex":
        """
        Load index from disk.
        """
        
        instance = cls()

        with open(file_path, "rb") as f:
            payload = pickle.load(f)

        instance.table = defaultdict(list, payload["table"])
        instance.song_metadata = payload["song_metadata"]


        
        return instance




if __name__ == "__main__":
    index = FingerprintIndex()
    index.add_song("A", [(10, 0), (20, 5), (10, 9)])
    index.add_song("B", [(20, 2)])

    print(index.lookup(10))
    print(index.lookup(20))
    print(index.lookup(99))

    print(len(index.table))

    test_path = Path("data/indices/test.pkl")
    index.save(test_path)
    print()
    print(f"Saved index to {test_path} ({test_path.stat().st_size} serialized bytes)")

    loaded = FingerprintIndex.load(test_path)

    print(loaded.lookup(10))
    print(loaded.lookup(20))
    print(loaded.song_metadata)
    print(loaded.lookup(99))
    print(len(loaded.table))

    loaded.add_song("C", [(30, 1)])
    print(loaded.lookup(30))

    print()
    print(f"{sys.getsizeof(index.table)} bytes")


