# EEG Amplitude Analyzer

Compare amplitude thresholds before clipping EEG. Stream arrays in microvolts
through NumPy and get a Markdown report, a JSON summary and an optional figure.

In this [simulated recording](example/report.md), clipping at ±200 µV changes
only **208 of 96,000 samples** (0.217%). Yet the squared error is **27.7%**
of the input energy. A few large transients explain the difference.

![Simulated EEG amplitude distribution and relative squared clipping error](example/amplitude.png)

## Quick start

From the project root, with Python 3.10 or newer, run

```bash
python -m pip install ".[plot]"
eeg-amplitude --demo --plot --out demo-report
```

For a real recording, pass a numeric NumPy array saved in µV. The command
memory-maps the file and pools all channels and time points.

```bash
eeg-amplitude recording.npy --thresholds 50 100 200 400 --out report
```

Use a new output directory for each run. Open `report.md` for the comparison
or load `summary.json` for full precision. Add `--plot` for `amplitude.png`.
The demo uses a fixed random seed, eight channels, a 10 Hz rhythm, noise and
four synthetic transients. Its thresholds illustrate the calculation.

## Stream from Python

Install with `python -m pip install .` for the NumPy-only version. Pass
unclipped samples in µV. If your reader returns volts, multiply by 1e6 first.
Apply channel and time masks before updating so padding does not count as EEG.

```python
import json
import numpy as np
from eeg_amplitude import AmplitudeStats

stats = AmplitudeStats(thresholds=[100, 200, 400, 800])
stats.update(np.array([10., -50., 200., 350.]))
print(stats.summary()["thresholds"]["200"]["fraction"])  # 0.25

snapshot = json.dumps(stats.to_state())
resumed = AmplitudeStats.from_state(json.loads(snapshot))
resumed.update(np.array([20., 30.]))
```

To pool disjoint recordings, use `stats.merge(other)` with matching thresholds.
Each finite sample has equal weight. Overlapping windows count repeated samples
again. The accumulator retains a fixed histogram and counters per threshold.

## Reading the results

- **Share clipped** counts finite samples with `abs(x) > T`. NaN and infinity
  are counted separately. Zero is a valid sample.
- **Relative squared error** is `sum((x - clip(x, -T, T))²) / sum(x²)`.
  It is undefined when the input has zero energy.
- **Normalized RMS** is the RMS after clipping and dividing by T.
  Population standard deviation uses all finite values with `ddof=0`.
- **Percentiles** are nearest-rank intervals for absolute amplitude. Bins
  are 0.5 µV wide below 1,600 µV and logarithmic above. The graph shows
  the fraction at or above each bin edge. Clipping metrics use exact comparisons.

The report quantifies distortion. Choosing a threshold for a model also
requires evaluating how that model performs on the task.

## Tests

```bash
python -m pip install ".[test,plot]"
python -m pytest -q
```
