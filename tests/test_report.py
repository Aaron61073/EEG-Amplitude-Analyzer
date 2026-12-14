import json
import sys

import numpy as np
import pytest

from eeg_amplitude import AmplitudeStats
from eeg_amplitude.__main__ import main
from eeg_amplitude.report import write_report


def test_file_report_without_source_path_or_overwrite(tmp_path, monkeypatch):
    source = tmp_path / "recording.npy"
    np.save(source, np.array([[0, 50, -51, np.nan]]))
    out = tmp_path / "summary"
    monkeypatch.setattr(sys, "argv", ["eeg-amplitude", str(source), "--thresholds", "50", "--out", str(out)])
    main()
    result = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert result["thresholds"]["50"]["fraction"] == 1 / 3
    assert result["simulated"] is False
    for file in out.iterdir():
        assert source.name not in file.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        write_report(AmplitudeStats(), out)


@pytest.mark.parametrize("data", [[np.nan], [0, 0], [1, -2, 302]])
def test_optional_figure_link(tmp_path, data):
    pytest.importorskip("matplotlib")
    stats = AmplitudeStats()
    stats.update(data)
    out = tmp_path / "example"
    write_report(stats, out, demo=True, plot=True)
    assert (out / "amplitude.png").read_bytes().startswith(b"\x89PNG")
    assert "(amplitude.png)" in (out / "report.md").read_text(encoding="utf-8")
