"""Sample vs reference rf.yml comparison and trimming to a shared depth (power_spectrum_mtm.acquisition)."""
from types import SimpleNamespace

import numpy as np
import pytest

from quantus.seg_loading.power_spectrum_mtm.acquisition import (
    compare_acquisitions, read_rf_yml, trim_to_common_depth,
)

YML = """# raw data parameters

software version: 13.0.0-13049d
probe:
  version: hd3
  elements: 192
frames: 1
transmit frequency: {fc} MHz
imaging depth: {depth} mm
focal depth: {focus} mm
tgc:
  - {{ 0.00mm, 0.00dB }}
  - {{ 80.00mm, 35.00dB }}
size: {{samples per line: {n},number of lines: 192,sample size: 2 bytes}}
sampling rate: 20 MHz
delay samples: {delay}
"""


def _write(tmp_path, name, **kw):
    raw = tmp_path / f"{name}_rf.raw"
    raw.write_bytes(b"")
    raw.with_suffix(".yml").write_text(YML.format(**kw))
    return raw


def _image(tmp_path, n_smp, n_ref, delay_ref=0):
    s = _write(tmp_path, "s", fc=4.07, depth=99.6, focus=49.78, n=n_smp, delay=0)
    r = _write(tmp_path, "r", fc=4.06, depth=100.2, focus=50.09, n=n_ref, delay=delay_ref)
    return SimpleNamespace(rf_data=np.zeros((2, n_smp, 192)), scan_path=str(s), phantom_paths=[str(r)],
                           axial_res=99.6 / n_smp,
                           get_phantom_frames=lambda: np.zeros((5, n_ref, 192)))


def test_read_rf_yml(tmp_path):
    s = read_rf_yml(_write(tmp_path, "a", fc=4.07, depth=99.6, focus=49.78, n=2592, delay=0).with_suffix(".yml"))
    assert (s.imaging_depth_mm, s.focal_depth_mm, s.transmit_mhz, s.sampling_mhz) == (99.6, 49.78, 4.07, 20.0)
    assert (s.samples_per_line, s.n_lines, s.delay_samples) == (2592, 192, 0)
    assert s.tgc == ((0.0, 0.0), (80.0, 35.0))
    assert (s.probe, s.software) == ("hd3", "13.0.0-13049d")


def test_compare_trim_possible(tmp_path):
    c = compare_acquisitions(_image(tmp_path, 2592, 2608))
    flagged = {r.name for r in c.rows if r.differs}
    assert flagged == {"Imaging depth", "RF size (samples x lines)"}   # focus 0.31 mm < 1 mm tolerance
    assert c.can_trim and c.common_samples == 2592 and c.deeper == "reference"
    assert "16 samples" in c.trim_summary()


def test_compare_trim_blocked_by_delay(tmp_path):
    c = compare_acquisitions(_image(tmp_path, 2592, 2608, delay_ref=10))
    assert not c.can_trim and "delay" in c.trim_reason


def test_trim_to_common_depth():
    ref, smp = trim_to_common_depth(np.arange(5 * 10 * 3).reshape(5, 10, 3), np.ones((8, 3)))
    assert ref.shape == (5, 8, 3) and smp.shape == (8, 3)
    with pytest.raises(ValueError):
        trim_to_common_depth(np.ones((1, 10, 3)), np.ones((8, 4)))
