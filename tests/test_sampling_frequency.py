"""The scan file's sampling frequency is the truth (e.g. Clarius rf.yml 'sampling rate').

ParamapAnalysis fills it into a config that has none and rejects a config that disagrees;
clarius_sampling_frequency reads it from a capture's rf.yml without loading the data.
"""

import numpy as np
import pytest

from quantus.analysis.paramap.framework import ParamapAnalysis
from quantus.image_loading.utc_loaders.clarius_rf.parser import clarius_sampling_frequency

from test_phantom_window import _make_inputs


def test_config_without_fs_takes_the_scan_files():
    image, seg, config = _make_inputs()
    image.sampling_frequency = 30e6
    config.sampling_frequency = None
    ParamapAnalysis(image, config, seg, [])
    assert config.sampling_frequency == 30e6


def test_config_fs_must_match_the_scan_files():
    image, seg, config = _make_inputs()
    image.sampling_frequency = 20e6
    config.sampling_frequency = 30e6
    with pytest.raises(ValueError, match="does not match the scan file's 20 MHz"):
        ParamapAnalysis(image, config, seg, [])
    config.sampling_frequency = 20e6
    ParamapAnalysis(image, config, seg, [])  # matching value is fine


def test_loader_without_fs_uses_config():
    image, seg, config = _make_inputs()
    image.sampling_frequency = None
    config.sampling_frequency = 30e6
    ParamapAnalysis(image, config, seg, [])
    config.sampling_frequency = None
    with pytest.raises(ValueError, match="Sampling frequency unknown"):
        ParamapAnalysis(image, config, seg, [])


def test_clarius_sampling_frequency_from_rf_yml(tmp_path):
    capture = tmp_path / "capture_1"
    capture.mkdir()
    (capture / "t_rf.raw").write_bytes(b"")
    (capture / "t_rf.yml").write_text("frames: 1\ntransmit frequency: 4.00 MHz\nsampling rate: 20 MHz\n")
    assert clarius_sampling_frequency(str(capture / "t_rf.raw")) == 20e6
    assert clarius_sampling_frequency(str(capture)) == 20e6
    tar_dir = tmp_path / "scan_extracted"
    tar_dir.mkdir()
    (tar_dir / "s_rf.yml").write_text("sampling rate: 15 MHz\n")
    assert clarius_sampling_frequency(str(tmp_path / "scan.tar")) == 15e6
    with pytest.raises(FileNotFoundError):
        clarius_sampling_frequency(str(tmp_path / "missing" / "x_rf.raw"))


def test_clarius_sampling_frequency_reads_only_the_scans_folder(tmp_path):
    # reference captures in subfolders of the scan's folder must not count as more rf.yml files
    (tmp_path / "t_rf.raw").write_bytes(b"")
    (tmp_path / "t_rf.yml").write_text("sampling rate: 60 MHz\n")
    ref = tmp_path / "reference" / "capture_1"
    ref.mkdir(parents=True)
    (ref / "r_rf.yml").write_text("sampling rate: 20 MHz\n")
    assert clarius_sampling_frequency(str(tmp_path / "t_rf.raw")) == 60e6


def test_preset_without_rf_yml_leaves_fs_to_the_scan_file(tmp_path):
    from quantus.analysis_config.utc_config.config_loaders.clarius_L20_config import clarius_L20_config
    config = clarius_L20_config("", scan_path=str(tmp_path / "missing" / "x_rf.raw"))
    assert config.sampling_frequency is None and config.transducer_freq_band is None
    image, seg, _ = _make_inputs()
    image.sampling_frequency = 60e6
    config.window_thresh = 0.95                         # windows of the synthetic segmentation
    ParamapAnalysis(image, config, seg, [])
    assert config.sampling_frequency == 60e6 and config.transducer_freq_band == [0, 30e6]


def test_precomputed_spectra_are_not_used_for_3d():
    import numpy as np
    from quantus.analysis.paramap.precomputed import PrecomputedSpectra
    image, seg, config = _make_inputs()
    config.precomputed_spectra = PrecomputedSpectra(estimate=None, frames=[0])
    analysis = ParamapAnalysis(image, config, seg, [])
    analysis.seg_data.seg_mask = np.zeros((4, 4, 4), dtype=bool)   # a 3D segmentation
    analysis.generate_seg_windows_3d = lambda: None                 # only the precomputed switch is tested
    analysis.generate_seg_windows()
    assert config.precomputed_spectra.active is False


class _FakeGrid:
    """A 2 x 3 grid of 120-row x 12-line windows (what PrecomputedSpectra reads from an estimate's grid)."""
    def __init__(self):
        rows, cols = np.meshgrid([150, 250], [12, 24, 36], indexing="ij")
        self.start_ax, self.end_ax = rows, rows + 119
        self.start_lat, self.end_lat = cols, cols + 11
        self.shape = rows.shape


class _FakeEstimate:
    def __init__(self):
        self.grid = _FakeGrid()
        self.frames = [0]
        self.frame_masks = [np.ones(self.grid.shape, bool)]
        self.freq = np.linspace(0, 15, 301)                       # MHz
        flat = np.ones(self.grid.shape + (self.freq.size,))
        self.sample_spectra, self.reference_spectra = flat, flat

    def frame_spectrum(self, k, i, j):
        return self.sample_spectra[i, j]


def test_attenuation_runs_on_the_precomputed_grid_windows():
    from quantus.analysis.paramap.precomputed import PrecomputedSpectra
    from quantus.reference_phantoms import expand_reference_phantom_kwargs
    image, seg, config = _make_inputs()
    config.precomputed_spectra = PrecomputedSpectra(estimate=_FakeEstimate(), frames=[0])
    kw = expand_reference_phantom_kwargs({"reference_phantom": "ucsd_l1_s4", "n_secs": 5, "sec_overlap": 0.5,
                                          "n_fft": 64})
    analysis = ParamapAnalysis(image, config, seg, ["attenuation_coef"], **kw)
    analysis.compute_paramaps()
    assert config.precomputed_spectra.active is True                  # the grid was not switched off
    got = sorted((w.ax_min, w.ax_max, w.lat_min, w.lat_max) for w in analysis.windows)
    want = sorted((a, a + 119, l, l + 11) for a in (150, 250) for l in (12, 24, 36))
    assert got == want                                                # windows = the grid's windows
    assert all(np.isfinite(w.results.att_coef) for w in analysis.windows)


def test_bsc_transmission_compensation_still_uses_config_windows():
    from quantus.analysis.paramap.precomputed import PrecomputedSpectra
    image, seg, config = _make_inputs()
    config.precomputed_spectra = PrecomputedSpectra(estimate=_FakeEstimate(), frames=[0])
    analysis = ParamapAnalysis(image, config, seg, ["bsc_transmission_compensation"])
    analysis.generate_seg_windows()
    assert config.precomputed_spectra.active is False
