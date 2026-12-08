from typing import List, Tuple, Dict, Any, Optional
from collections import defaultdict
from dataclasses import dataclass
import numpy as np

from index import FingerprintIndex


@dataclass
class MatchResult:
    """Identification result for an audio query."""
    song_id: Optional[Any]
    score: int
    offset_frame: Optional[int]
    confidence: float
    all_scores: Dict[Any, int]


class AudioMatcher:

    def __init__(self, min_score_threshold: int = 10, offset_tolerance: int = 0) -> None:
        self.min_score_threshold = min_score_threshold
        self.offset_tolerance = offset_tolerance

    def match(self, query_hashes: List[Tuple[int, int]], index: FingerprintIndex) -> MatchResult:
        """
        Identify the matching audio track from an inverted index using query hashes.

        1. For each (hash_val, t_query) in query_hashes:
           - Look matching postings (song_id, t_ref) in index.
           - Calculate time difference offset: dt = t_ref - t_query.
           - Accumulate vote for (song_id, dt).
        2. For each candidate song, find the peak in its offset histogram.
        3. Rank candidate songs by maximum peak vote count.
        4. Return top match if it exceeds min_score_threshold.

        Param
            query_hashes : List[Tuple[int, int]] (Fingerprint hashes extracted from query audio (hash_value, t_query))
            index : FingerprintIndex
        Ret
            result : MatchResult
        """

        histograms = defaultdict(lambda: defaultdict(int))  # 1
        for hash_val, t_query in query_hashes:
            for song_id, t_ref in index.lookup(hash_val):
                dt = t_ref - t_query

                histograms[song_id][dt] += 1



        if not histograms:
            return MatchResult(None, 0, None, 0.0, {})




        all_scores: Dict[Any, int] = {}  #2
        best_offsets: Dict[Any, int] = {}


        for song_id, dt_counts in histograms.items():
            if self.offset_tolerance > 0:
                best_dt = None
                peak_votes = -1
                for dt in dt_counts:
                    votes = sum(
                        dt_counts.get(dt + d, 0)
                        for d in range(-self.offset_tolerance, self.offset_tolerance + 1)
                    )
                    if votes > peak_votes:
                        peak_votes = votes
                        best_dt = dt
            else:
                best_dt, peak_votes = max(dt_counts.items(), key=lambda x: x[1])

            all_scores[song_id] = peak_votes
            best_offsets[song_id] = best_dt


        ranked = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)  # 3
        top_song_id, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0

        confidence = (top_score - second_score) / top_score if top_score > 0 else 0.0





        if top_score >= self.min_score_threshold:
            return MatchResult(top_song_id, top_score, best_offsets[top_song_id], confidence, all_scores)



        return MatchResult(None, top_score, None, confidence, all_scores)





    def compute_offset_histogram(self, query_hashes: List[Tuple[int, int]], index: FingerprintIndex, target_song_id: Any) -> Tuple[np.ndarray, np.ndarray]:
        """
        Helper to compute the offset histogram for a specific song ID.

        Param:
            query_hashes : List[Tuple[int, int]]
            index : FingerprintIndex
            target_song_id : Any

        Ret.
            counts : np.ndarray
            offsets : np.ndarray (t_ref - t_query)
        """

        dt_counts = defaultdict(int)

        for hash_val, t_query in query_hashes:
            for song_id, t_ref in index.lookup(hash_val):
                if song_id == target_song_id:
                    dt_counts[t_ref - t_query] += 1

        if not dt_counts:
            return np.array([], dtype=int), np.array([], dtype=int)



        offsets = np.array(sorted(dt_counts.keys()), dtype=int)
        counts = np.array([dt_counts[dt] for dt in offsets], dtype=int)



        return counts, offsets