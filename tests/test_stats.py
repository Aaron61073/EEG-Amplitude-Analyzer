import json

import numpy as np
import pytest

from eeg_amplitude import AmplitudeStats


def test_stream_merge_resume_matches_direct_calculation():
    rng = np.random.default_rng(7)
    x = rng.normal(0, 120, (6, 80001)).astype(np.float32)[:, ::-2]
    x[0, :4] = [0, np.nan, np.inf, -np.inf]
    original = x.copy()
    levels = [200, 52.5, 400]
    stats = AmplitudeStats(levels)
    stats.update(x[:2])
    stats = AmplitudeStats.from_state(json.loads(json.dumps(stats.to_state(), allow_nan=False)))
    part = AmplitudeStats(reversed(levels))
    part.update(x[2:5])
    stats.merge(part)
    stats.update(x[5])
    np.testing.assert_equal(x, original)
    s = stats.summary()
    valid = x[np.isfinite(x)].astype(float)
    assert s["nonfinite_count"] == 3
    assert s["std"] == pytest.approx(valid.std())
    assert s["rms"] == pytest.approx(np.sqrt(np.mean(valid**2)))
    for t in levels:
        clipped = np.clip(valid, -t, t)
        c = s["thresholds"][str(t)]
        assert c["fraction"] == pytest.approx((np.abs(valid) > t).mean())
        expected = np.sum((clipped - valid)**2) / np.sum(valid**2)
        assert c["residual_energy_fraction"] == pytest.approx(expected)
        assert c["normalized_rms"] == pytest.approx(np.sqrt(np.mean((clipped / t)**2)))
    for name, interval in s["abs_quantiles"].items():
        q = np.quantile(np.abs(valid), float("0." + name[1:]), method="inverted_cdf")
        assert interval["low"] <= q < interval["high"]


def test_strict_boundary_and_small_residual():
    above = np.nextafter(100., np.inf)
    stats = AmplitudeStats()
    stats.update([-above, -100., 0., 100., above])
    c = stats.summary()["thresholds"]["100"]
    assert c["count"] == 2
    assert c["residual_sum_sq"] == 2 * (above - 100.)**2


@pytest.mark.parametrize("data", [[], [np.nan, np.inf], [0, 0]])
def test_undefined_ratios_are_json_null(data):
    stats = AmplitudeStats()
    stats.update(data)
    s = stats.summary(include_histogram=True)
    json.dumps(s, allow_nan=False)
    c = s["thresholds"]["200"]
    assert c["residual_energy_fraction"] is None
    assert c["fraction"] == (0 if s["finite_count"] else None)


@pytest.mark.parametrize("levels", [[], [0], [-1], [np.nan], [np.inf], [50, 50.]])
def test_invalid_thresholds(levels):
    with pytest.raises(ValueError):
        AmplitudeStats(levels)


def test_incompatible_merge_leaves_state_unchanged():
    stats = AmplitudeStats()
    stats.update([120., 175.])
    before = stats.to_state()
    with pytest.raises(ValueError):
        stats.merge(AmplitudeStats([175]))
    assert stats.to_state() == before
