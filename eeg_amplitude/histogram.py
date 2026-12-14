"""Fixed bins for absolute amplitudes, with a logarithmic tail above 1600 µV."""

import numpy as np

HIST_EDGES = np.r_[np.arange(3200) * 0.5, np.geomspace(1600, 1e12, 1025), np.inf]
HIST_EDGES.setflags(write=False)
# Integer ranks avoid off-by-one errors at exact percentile boundaries.
LEVELS = {"q50": 5000, "q90": 9000, "q95": 9500, "q99": 9900, "q999": 9990, "q9999": 9999}


def accumulate(counts, magnitude):
    small = magnitude < 1600
    counts[:3200] += np.bincount((magnitude[small] * 2).astype(np.intp), minlength=3200)
    if not small.all():
        tail = np.searchsorted(HIST_EDGES[3200:], magnitude[~small], side="right") - 1
        counts[3200:] += np.bincount(tail, minlength=len(counts) - 3200)


def brackets(counts):
    cumulative = counts.cumsum()
    total = int(cumulative[-1])
    result = {}
    for name, level in LEVELS.items():
        low = high = midpoint = None
        if total:
            index = cumulative.searchsorted((total * level + 9999) // 10000)
            low = float(HIST_EDGES[index])
            if index < len(counts) - 1:
                high = float(HIST_EDGES[index + 1])
                midpoint = (low + high) / 2
        result[name] = dict(low=low, high=high, midpoint=midpoint)
    return result
