"""Replay-buffer construction for the continual-learning experiments."""
import hashlib

import numpy as np


def make_buffer(previous, current, targets, seed, capacity=2000):
    """Only retained old examples and the just-observed task are eligible."""
    candidates = np.concatenate([np.asarray(previous, dtype=int), np.asarray(current, dtype=int)])
    labels = np.unique(targets[candidates])
    shuffled = np.random.default_rng(seed + 90000 + len(labels)).permutation(labels)
    quota = {int(label): capacity // len(labels) + int(i < capacity % len(labels))
             for i, label in enumerate(shuffled)}
    chosen = []
    for label in labels:
        available = candidates[targets[candidates] == label]
        priorities = [int.from_bytes(hashlib.blake2b(f'{seed}/{int(index)}'.encode(), digest_size=8).digest(), 'little')
                      for index in available]
        chosen.extend(available[np.argsort(np.array(priorities, dtype=np.uint64))[:quota[int(label)]]])
    result = np.sort(np.asarray(chosen, dtype=int))
    assert len(result) <= capacity and len(np.unique(result)) == len(result)
    assert set(result).issubset(set(candidates))
    counts = np.bincount(targets[result], minlength=int(labels.max()) + 1)
    assert counts.max() - counts.min() <= 1
    return result
