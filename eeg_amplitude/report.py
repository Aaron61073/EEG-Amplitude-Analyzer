"""Render a summary without reading the signal again."""

import json
from pathlib import Path


def _number(value, spec=".5g"):
    return "—" if value is None else format(value, spec)


def markdown(s, *, demo=False, plot=False):
    title = "EEG amplitude analysis" + (" · simulated data" if demo else "")
    lines = [
        f"# {title}", "",
        f"**{s['finite_count']:,}** finite samples pooled across all axes. "
        f"Excluded {s['nonfinite_count']:,} nonfinite values. "
        f"Found {s['zero_count']:,} zeros.", "",
        "| Mean (µV) | Population SD (µV) | RMS (µV) | Peak absolute value (µV) |",
        "| ---: | ---: | ---: | ---: |",
        "| " + " | ".join(_number(s[k]) for k in ("mean", "std", "rms", "max_abs")) + " |",
        "", "## Clipping comparison", "",
        "Each row simulates clipping at ±T. Samples exactly at T or −T stay unchanged.", "",
        "| T (µV) | Points clipped | Share clipped | Relative squared error | Clipped RMS (µV) | RMS after ÷T |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for t, c in s["thresholds"].items():
        lines.append(f"| {t} | {c['count']:,} | {_number(c['fraction'], '.5%')} | "
                     f"{_number(c['residual_energy_fraction'], '.5%')} | "
                     f"{_number(c['clipped_rms'])} | {_number(c['normalized_rms'])} |")
    lines += ["", "Relative squared error divides the squared clipping residuals by "
              "the sum of squared input values. A dash marks an undefined quantity.", ""]
    if plot:
        lines += ["![Amplitude distribution and clipping error](amplitude.png)", ""]
    lines += ["## Absolute amplitude percentiles", "",
              "Each nearest-rank percentile lies in the reported histogram interval.", "",
              "| Percentile | Interval (µV) |", "| --- | ---: |"]
    for name, b in s["abs_quantiles"].items():
        level = float("0." + name[1:]) * 100
        interval = "—" if b["low"] is None else f"[{b['low']}, {b['high'] or '∞'})"
        lines.append(f"| P{level:g} | {interval} |")
    return "\n".join(lines) + "\n"


def write_report(stats, output, *, demo=False, plot=False):
    """Write into a new directory. No source paths or waveform samples are exported."""
    s = stats.summary(include_histogram=plot)
    if plot:
        from .plot import draw
        figure = draw(s, demo=demo)
    path = Path(output)
    path.mkdir(parents=True, exist_ok=False)
    if plot:
        figure.savefig(path / "amplitude.png", dpi=150)
        del s["histogram"]
    payload = dict(unit="µV", simulated=demo, **s)
    (path / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (path / "report.md").write_text(markdown(s, demo=demo, plot=plot), encoding="utf-8")
