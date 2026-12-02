"""Reference vs sample checks: a reference smaller than the sample, or taken with other acquisition settings, is
logged as warnings (refused with strict_reference_check); the analysis skips windows outside a smaller reference.
Synthetic RF, plus synthetic Clarius rf.yml files for the settings comparison.
"""

import numpy as np
import pytest

from quantus.analysis.paramap.framework import ParamapAnalysis
from quantus.data_objs.image import ReferenceMismatchError, check_reference
from quantus.image_loading.utc_loaders.clarius_rf.parser import clarius_settings_mismatches

from test_phantom_window import _make_inputs


def test_matching_reference_passes():
    image, _, _ = _make_inputs(n_lat_phantom=64)
    assert check_reference(image) == []


def test_larger_reference_passes():
    image, _, _ = _make_inputs(n_lat_phantom=96)
    assert check_reference(image) == []


def test_shallower_reference_refused_unless_allowed():
    image, _, _ = _make_inputs(n_lat_phantom=64)
    image.phantom_rf_data = image.phantom_rf_data[:300]
    with pytest.raises(ReferenceMismatchError, match="fewer depth samples"):
        check_reference(image, allow_mismatch=False)              # strict
    assert len(check_reference(image)) == 1                       # default: a warning, loaded


def test_narrower_reference_refused_unless_allowed():
    image, _, _ = _make_inputs(n_lat_phantom=40)
    with pytest.raises(ReferenceMismatchError, match="fewer A-lines"):
        check_reference(image, allow_mismatch=False)


def test_analysis_skips_windows_outside_reference():
    image, seg, config = _make_inputs(n_lat_phantom=64)
    image.phantom_rf_data = image.phantom_rf_data[:300]
    analysis = ParamapAnalysis(image, config, seg, ["compute_power_spectra"], n_fft=256)
    analysis.compute_paramaps()
    assert analysis.n_windows_outside_reference > 0
    assert all(w.ax_max < 300 for w in analysis.windows)
    for w in analysis.windows:
        assert np.all(np.isfinite(w.results.r_ps))


def test_analysis_refuses_when_no_window_inside_reference():
    image, seg, config = _make_inputs(n_lat_phantom=64)
    image.phantom_rf_data = image.phantom_rf_data[:90]   # ROI starts at row 100
    analysis = ParamapAnalysis(image, config, seg, ["compute_power_spectra"], n_fft=256)
    with pytest.raises(ValueError, match="outside the reference"):
        analysis.compute_paramaps()


def test_matching_reference_skips_nothing():
    image, seg, config = _make_inputs(n_lat_phantom=64)
    analysis = ParamapAnalysis(image, config, seg, ["compute_power_spectra"], n_fft=256)
    analysis.generate_seg_windows()
    assert analysis.n_windows_outside_reference == 0


_YML = """software version: 13.1.0-90
iso time/date: {time}
probe:
  version: v3
  elements: 192
  pitch: 300.00
  radius: 45.00
frames: 1
frame rate: {rate} Hz
transmit frequency: {tx} MHz
transmit pulse: +-
imaging depth: {depth} mm
focal depth: 75.00 mm
auto gain: off
mla: 1
tgc:
  - {{ 0.00mm, 20.00dB }}
size: {{samples per line: 2928,number of lines: 192,sample size: 2 bytes}}
type: RF
compression: none
sampling rate: 15 MHz
delay samples: 0
"""


def _capture(folder, time="t0", rate="10.95", tx="3.50", depth="150.00"):
    folder.mkdir(parents=True)
    (folder / "x_rf.yml").write_text(_YML.format(time=time, rate=rate, tx=tx, depth=depth))
    raw = folder / "x_rf.raw"
    raw.write_bytes(b"")
    return str(raw)


def test_clarius_settings_ignore_time_and_frame_rate(tmp_path):
    scan = _capture(tmp_path / "scan")
    refs = [_capture(tmp_path / f"capture_{i}", time=f"t{i}", rate="18.05") for i in range(2)]
    assert clarius_settings_mismatches(scan, refs) == []


def test_clarius_settings_report_differences_grouped(tmp_path):
    scan = _capture(tmp_path / "scan")
    refs = [_capture(tmp_path / "capture_1", depth="120.00"),
            _capture(tmp_path / "capture_2", depth="120.00", tx="5.00"),
            _capture(tmp_path / "capture_3")]
    out = clarius_settings_mismatches(scan, refs)
    assert len(out) == 2
    depth = next(m for m in out if m.startswith("imaging depth"))
    assert "sample 150.00 mm" in depth and "reference 120.00 mm" in depth and "2 of 3" in depth
    assert any(m.startswith("transmit frequency") and "capture_2" in m for m in out)



def test_lateral_windows_kept_when_no_method_needs_the_reference_lines():
    """A reference with fewer A-lines: windows past its last line are dropped for compute_power_spectra (it reads
    the reference at the window's lines), kept for attenuation_coef (central lines) and nakagami (no reference)."""
    image, seg, config = _make_inputs(n_lat_phantom=40)               # seg covers A-lines 10-53
    spectra = ParamapAnalysis(image, config, seg, ["compute_power_spectra"], n_fft=256)
    spectra.generate_seg_windows()
    assert spectra.n_windows_outside_reference > 0 and all(w.lat_max < 40 for w in spectra.windows)
    for funcs in (["attenuation_coef"], ["nakagami_params"]):
        a = ParamapAnalysis(image, config, seg, funcs, n_fft=256)
        a.generate_seg_windows()
        assert a.n_windows_outside_reference == 0 and any(w.lat_max >= 40 for w in a.windows)
