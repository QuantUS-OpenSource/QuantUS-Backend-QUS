"""attenuation_block: attenuation depth profile from overlapping depth blocks of each column. Synthetic precomputed
grid whose sample spectra are the reference attenuated by a known amount."""

import numpy as np
import pytest

from quantus.analysis.paramap.analysis_aggregators.attenuation_block import column_blocks
from quantus.analysis.paramap.framework import ParamapAnalysis
from quantus.analysis.paramap.precomputed import PrecomputedSpectra

from test_phantom_window import _make_inputs

N_AX, N_LAT, STEP, LEN, DELTA_AX_MM = 13, 3, 30, 120, 0.05     # rows start 100, 130, ... 460
REF = dict(ref_atten=0.5, ref_atten_exp=1.0, ref_atten_offset=0.0, att_wanted_freq_mhz=0.0)
STARTS = 100 + STEP * np.arange(N_AX)


class _Grid:
    def __init__(self):
        self.start_ax = np.repeat(STARTS[:, None], N_LAT, axis=1)
        self.end_ax = self.start_ax + LEN - 1
        self.position_row = self.start_ax + LEN // 2
        self.start_lat = np.repeat((12 + 12 * np.arange(N_LAT))[None, :], N_AX, axis=0)
        self.end_lat = self.start_lat + 11
        self.delta_ax = DELTA_AX_MM
        self.shape = (N_AX, N_LAT)


class _Estimate:
    """Sample = reference attenuated by an extra 0.3 f dB/cm."""
    def __init__(self):
        self.grid = _Grid()
        self.frames = [0]
        self.frame_masks = [np.ones(self.grid.shape, bool)]
        self.freq = np.linspace(0, 10, 201)
        depth_cm = self.grid.position_row * DELTA_AX_MM / 10
        self.reference_spectra = np.ones(self.grid.shape + (self.freq.size,)) * 1e3
        loss = np.exp(-4 * 0.3 * self.freq[None, None, :] * depth_cm[:, :, None] / 8.686)
        self.sample_spectra = self.reference_spectra * loss

    def frame_spectrum(self, k, i, j):
        return self.sample_spectra[i, j]


def _analyse(**kw):
    image, seg, config = _make_inputs()
    config.analysis_freq_band = [2e6, 6e6]
    config.center_frequency = 4e6
    config.precomputed_spectra = PrecomputedSpectra(estimate=_Estimate(), frames=[0])
    a = ParamapAnalysis(image, config, seg, ["attenuation_block"], **{**REF, **kw})
    a.compute_paramaps()
    return a


def _blocks(overlap, min_span=0, n=N_AX):
    starts = STARTS[:n]
    return [list(b) for b in column_blocks(np.arange(n), starts, starts + LEN - 1, min_span, overlap)]


def test_overlap_sets_the_step():
    """1-window-length blocks span 4 rows (120 samples at 30 per row); the next starts (1 - overlap) of that lower."""
    assert [b[0] for b in _blocks(100)] == list(range(9))          # 100 %: a block at every row
    assert [b[0] for b in _blocks(75)] == list(range(9))           # 25 % of 4 rows = 1 row
    assert [b[0] for b in _blocks(50)] == [0, 2, 4, 6, 8]
    assert [b[0] for b in _blocks(0)] == [0, 4, 8]
    assert all(len(b) == 5 for b in _blocks(50))


def test_a_block_is_added_at_the_bottom():
    assert _blocks(0, n=12) == [[0, 1, 2, 3, 4], [4, 5, 6, 7, 8], [7, 8, 9, 10, 11]]


def test_blocks_need_five_windows():
    starts = np.array([0, 60, 120, 180])                      # window 100 samples: 2 windows reach a block
    assert column_blocks(np.arange(4), starts, starts + 99, 0) == []


def test_block_depth_from_wavelengths():
    """35 wavelengths at 4 MHz (1540 m/s) = 13.475 mm = 269.5 samples at 0.05 mm: rows 0-9 (270 samples)."""
    assert _blocks(100, min_span=269.5)[0] == list(range(10))
    assert _analyse(att_block_wavelengths=35).aggregate_results.att_blk_min_depth_mm == pytest.approx(13.475)


def test_known_attenuation_on_every_window():
    a = _analyse(att_block_wavelengths=0, att_block_overlap=100)
    agg = a.aggregate_results
    assert agg.att_blk_n_blocks == 9 * N_LAT
    assert agg.att_blk_median_slope == pytest.approx(0.8, abs=1e-6)            # 0.5 reference + 0.3 extra
    assert agg.att_blk_median_ac == pytest.approx(3.2, abs=1e-6)
    assert all(w.results.att_blk_ac == pytest.approx(3.2, abs=1e-6) for w in a.windows)


def test_default_block_is_50_wavelengths():
    """50 wavelengths = 19.25 mm = 385 samples: deeper than this 13-row column, so no block."""
    agg = _analyse().aggregate_results
    assert agg.att_blk_min_depth_mm == pytest.approx(19.25) and agg.att_blk_n_blocks == 0


def test_bad_settings_refused():
    with pytest.raises(ValueError, match="att_block_wavelengths"):
        _analyse(att_block_wavelengths=-1)
    with pytest.raises(ValueError, match="att_block_overlap"):
        _analyse(att_block_overlap=120)
