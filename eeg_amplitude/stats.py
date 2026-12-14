"""Pooled statistics for finite samples. All inputs are in µV."""

from dataclasses import asdict, dataclass
from math import inf, isfinite, sqrt

import numpy as np

from .histogram import HIST_EDGES, accumulate, brackets

THRESHOLDS = (100, 200, 400, 800)


def _thresholds(values):
    levels = sorted(map(float, values))
    if not levels or any(t <= 0 or not isfinite(t) for t in levels):
        raise ValueError("Supply at least one threshold, all positive and finite")
    if len(set(levels)) != len(levels):
        raise ValueError("Duplicate threshold")
    return tuple(int(t) if t.is_integer() else t for t in levels)


def _energy(x):
    return float(np.sum(x * x))


@dataclass
class _Clip:
    count: int = 0
    residual_sum_sq: float = 0.0
    clipped_sum_sq: float = 0.0

    def update(self, x, threshold, peak, energy):
        if peak <= threshold:
            self.clipped_sum_sq += energy
            return
        above = x[x > threshold]
        self.count += int(above.size)
        # Compute both directly to preserve small errors near the threshold.
        self.residual_sum_sq += _energy(above - threshold)
        self.clipped_sum_sq += _energy(np.minimum(x, threshold))

    def merge(self, other):
        self.count += other.count
        self.residual_sum_sq += other.residual_sum_sq
        self.clipped_sum_sq += other.clipped_sum_sq

    def summary(self, threshold, n, energy):
        rms = sqrt(self.clipped_sum_sq / n) if n else None
        return dict(**asdict(self), fraction=self.count / n if n else None,
                    residual_energy_fraction=self.residual_sum_sq / energy if energy else None,
                    clipped_rms=rms, normalized_rms=rms / threshold if n else None)


class AmplitudeStats:
    """Stream arrays in µV. Apply channel/time masks before calling update."""

    def __init__(self, thresholds=THRESHOLDS):
        self.thresholds = _thresholds(thresholds)
        self._clips = {t: _Clip() for t in self.thresholds}
        self._hist = np.zeros(len(HIST_EDGES) - 1, dtype=np.int64)
        self.count = self.finite_count = self.zero_count = 0
        self._min, self._max = inf, -inf
        self._mean = self._m2 = self.sum_sq = 0.0

    @property
    def nonfinite_count(self):
        return self.count - self.finite_count

    def _pool(self, n, mean, m2, lo, hi, energy):
        if not n:
            return
        total = self.finite_count + n
        delta = mean - self._mean
        self._m2 += m2 + delta**2 * (self.finite_count / total) * n
        self._mean += delta * (n / total)
        self.finite_count = total
        self._min, self._max = min(self._min, lo), max(self._max, hi)
        self.sum_sq += energy

    def update(self, values):
        """Pool all axes in bounded blocks, without retaining or changing the input."""
        data = np.asarray(values)
        if data.dtype.kind not in "iuf":
            raise TypeError("Expected a real numeric array in µV")
        for block in np.nditer(data, flags=["external_loop", "buffered", "zerosize_ok"],
                               op_dtypes=[np.float64], buffersize=65536):
            x = block[np.isfinite(block)]
            self.count += int(block.size)
            if not x.size:
                continue
            mean, energy = float(x.mean()), _energy(x)
            lo, hi = float(x.min()), float(x.max())
            self._pool(int(x.size), mean, _energy(x - mean), lo, hi, energy)
            self.zero_count += int(x.size - np.count_nonzero(x))
            magnitude = np.abs(x, out=x)
            accumulate(self._hist, magnitude)
            for t, clip in self._clips.items():
                clip.update(magnitude, t, max(-lo, hi), energy)

    def merge(self, other):
        """Combine disjoint sample populations with identical thresholds."""
        if self.thresholds != other.thresholds:
            raise ValueError("Cannot merge different thresholds")
        self._pool(other.finite_count, other._mean, other._m2,
                   other._min, other._max, other.sum_sq)
        self.count += other.count
        self.zero_count += other.zero_count
        self._hist += other._hist
        for t, clip in self._clips.items():
            clip.merge(other._clips[t])

    def _base(self):
        n = self.finite_count
        return dict(count=self.count, finite_count=n, nonfinite_count=self.nonfinite_count,
                    zero_count=self.zero_count, sum_sq=self.sum_sq, mean=self._mean if n else None,
                    min=self._min if n else None, max=self._max if n else None)

    def summary(self, include_histogram=False, quantiles=True):
        """Return a JSON-ready summary. Undefined ratios are None."""
        n = self.finite_count
        result = dict(self._base(), max_abs=max(-self._min, self._max) if n else None,
                      rms=sqrt(self.sum_sq / n) if n else None,
                      std=sqrt(self._m2 / n) if n else None,
                      thresholds={str(t): c.summary(t, n, self.sum_sq)
                                  for t, c in self._clips.items()})
        if quantiles:
            result["abs_quantiles"] = brackets(self._hist)
        if include_histogram:
            result["histogram"] = dict(counts=self._hist.tolist(), edges=HIST_EDGES[:-1].tolist() + [None])
        return result

    def to_state(self):
        """Snapshot the counters for resuming a scan or merging worker results."""
        return dict(self._base(), version=1 if self.thresholds == THRESHOLDS else 2,
                    m2=self._m2, histogram_counts=self._hist.tolist(),
                    thresholds={str(t): asdict(c) for t, c in self._clips.items()})

    @classmethod
    def from_state(cls, state):
        """Restore a JSON snapshot, including the original fixed-threshold format."""
        if state["version"] not in (1, 2):
            raise ValueError("Unknown state version")
        obj = cls(state["thresholds"])
        obj.count, obj.zero_count = state["count"], state["zero_count"]
        obj._pool(state["finite_count"], state["mean"], state["m2"],
                  state["min"], state["max"], state["sum_sq"])
        hist = np.array(state["histogram_counts"], dtype=np.int64)
        if hist.shape != obj._hist.shape or hist.sum() != obj.finite_count or (hist < 0).any():
            raise ValueError("Invalid histogram")
        obj._hist = hist
        obj._clips = {t: _Clip(**state["thresholds"][str(t)]) for t in obj.thresholds}
        return obj
