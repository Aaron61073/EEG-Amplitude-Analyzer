# EEG amplitude analysis · simulated data

**96,000** finite samples pooled across all axes. Excluded 0 nonfinite values. Found 0 zeros.

| Mean (µV) | Population SD (µV) | RMS (µV) | Peak absolute value (µV) |
| ---: | ---: | ---: | ---: |
| -0.36194 | 33.77 | 33.772 | 1023.1 |

## Clipping comparison

Each row simulates clipping at ±T. Samples exactly at T or −T stay unchanged.

| T (µV) | Points clipped | Share clipped | Relative squared error | Clipped RMS (µV) | RMS after ÷T |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 303 | 0.31563% | 41.09886% | 22.17 | 0.2217 |
| 200 | 208 | 0.21667% | 27.66085% | 23.784 | 0.11892 |
| 400 | 112 | 0.11667% | 11.27635% | 27.438 | 0.068595 |
| 800 | 35 | 0.03646% | 0.54114% | 32.687 | 0.040858 |

Relative squared error divides the squared clipping residuals by the sum of squared input values. A dash marks an undefined quantity.

![Amplitude distribution and clipping error](amplitude.png)

## Absolute amplitude percentiles

Each nearest-rank percentile lies in the reported histogram interval.

| Percentile | Interval (µV) |
| --- | ---: |
| P50 | [16.5, 17.0) |
| P90 | [34.0, 34.5) |
| P95 | [39.5, 40.0) |
| P99 | [50.0, 50.5) |
| P99.9 | [469.5, 470.0) |
| P99.99 | [969.5, 970.0) |
