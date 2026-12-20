"""CRAFT's DyGLib negative rule: no same-timestamp destination, no repeats within a row."""

import numpy as np


class SameTimeDestinations:
    """The destinations each source links to at exactly each timestamp of a split."""

    def __init__(self, src: np.ndarray, dst: np.ndarray, ts: np.ndarray, num_nodes: int):
        self._times = np.unique(ts)
        self._num_nodes = int(num_nodes)
        if self._num_nodes ** 2 * len(self._times) >= np.iinfo(np.int64).max:
            raise ValueError("(source, time, destination) keys overflow int64")
        pairs, _ = self._pairs(src, ts)
        self._keys = np.unique(pairs * self._num_nodes + dst)
        self._pair_keys, self._pair_counts = np.unique(self._keys // self._num_nodes,
                                                       return_counts=True)

    def _pairs(self, src: np.ndarray, ts: np.ndarray):
        rank = np.minimum(np.searchsorted(self._times, ts), len(self._times) - 1)
        found = self._times[rank] == ts
        return src.astype(np.int64) * len(self._times) + rank, found

    def contains(self, src: np.ndarray, ts: np.ndarray, dst: np.ndarray) -> np.ndarray:
        """[B, K] bool: dst[i, j] is a destination of src[i] at ts[i]."""
        pairs, found = self._pairs(src, ts)
        keys = pairs[:, None] * self._num_nodes + dst
        i = np.minimum(np.searchsorted(self._keys, keys), len(self._keys) - 1)
        return found[:, None] & (self._keys[i] == keys)

    def count(self, src: np.ndarray, ts: np.ndarray) -> np.ndarray:
        """[B] int: how many destinations src[i] links to at ts[i]."""
        pairs, found = self._pairs(src, ts)
        i = np.minimum(np.searchsorted(self._pair_keys, pairs), len(self._pair_keys) - 1)
        hit = found & (self._pair_keys[i] == pairs)
        return np.where(hit, self._pair_counts[i], 0)


def _repeats(neg: np.ndarray) -> np.ndarray:
    """[B, K] bool: True where an entry equals an earlier entry of its row."""
    order = np.argsort(neg, axis=1, kind="stable")
    ordered = np.take_along_axis(neg, order, axis=1)
    repeat_ordered = np.zeros(neg.shape, dtype=bool)
    repeat_ordered[:, 1:] = ordered[:, 1:] == ordered[:, :-1]
    repeat = np.empty_like(repeat_ordered)
    np.put_along_axis(repeat, order, repeat_ordered, axis=1)
    return repeat


def sample_collision_free(src: np.ndarray, dst: np.ndarray, ts: np.ndarray,
                          dst_pool: np.ndarray, num_neg_per_pos: int,
                          seed: int) -> np.ndarray:
    """[len(src), num_neg_per_pos] negatives for a whole split, drawn once from `dst_pool`."""
    pool = np.asarray(dst_pool, dtype=np.int32)
    rng = np.random.default_rng(seed)
    num_nodes = int(max(pool.max(), src.max(), dst.max())) + 1
    same_time = SameTimeDestinations(src, dst, ts, num_nodes)

    neg = pool[rng.integers(0, len(pool), (len(src), num_neg_per_pos))]
    distinct = len(pool) - same_time.count(src, ts) >= num_neg_per_pos
    rows = np.arange(len(neg))
    while len(rows):
        bad = same_time.contains(src[rows], ts[rows], neg[rows])
        bad |= _repeats(neg[rows]) & distinct[rows, None]
        hit = bad.any(axis=1)
        rows, bad = rows[hit], bad[hit]
        redrawn = neg[rows]
        redrawn[bad] = pool[rng.integers(0, len(pool), int(bad.sum()))]
        neg[rows] = redrawn
    return neg
