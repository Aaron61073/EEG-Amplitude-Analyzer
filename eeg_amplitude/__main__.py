"""Command line interface for one NumPy array or a reproducible demo."""

import argparse

import numpy as np

from .report import write_report
from .stats import THRESHOLDS, AmplitudeStats


def simulated_eeg():
    """Eight 60 s channels at 200 Hz, with a rhythm, noise and rare transients."""
    rng = np.random.default_rng(42)
    time = np.arange(12000) / 200
    phase = rng.uniform(0, 2 * np.pi, (8, 1))
    x = 25 * np.sin(2 * np.pi * 10 * time + phase) + rng.normal(0, 12, (8, time.size))
    for channel, start, peak in [(0, 800, 150), (2, 4200, -310), (5, 9200, 620), (7, 7000, -980)]:
        x[channel, start:start + 120] += peak * np.hanning(120)
    return x


def main():
    parser = argparse.ArgumentParser(description="Compare clipping thresholds for EEG in µV.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("input", nargs="?", help="Real numeric .npy array in µV")
    source.add_argument("--demo", action="store_true", help="Use simulated EEG")
    parser.add_argument("--thresholds", nargs="+", type=float, default=THRESHOLDS, metavar="T")
    parser.add_argument("--plot", action="store_true", help="Include a PNG figure")
    parser.add_argument("--out", default="report", help="New output directory")
    args = parser.parse_args()
    try:
        stats = AmplitudeStats(args.thresholds)
        values = simulated_eeg() if args.demo else np.load(args.input, mmap_mode="r", allow_pickle=False)
        if not isinstance(values, np.ndarray):
            parser.error("Expected a single .npy array")
        stats.update(values)
        write_report(stats, args.out, demo=args.demo, plot=args.plot)
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        parser.error("Install matplotlib to use --plot")
    except (ValueError, TypeError, OSError, EOFError) as exc:
        parser.error(str(exc))
    print(f"Saved {args.out}/report.md and {args.out}/summary.json")


if __name__ == "__main__":
    main()
