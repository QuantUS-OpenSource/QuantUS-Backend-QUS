"""attenuation_column: spectral difference attenuation along each column of windows, one estimate per column.
Precomputed (Measured from the Data) grid: synthetic grid whose sample spectra are the reference attenuated by a
known amount. Without precomputed spectra: the analysis's own windows and spectra."""

import numpy as np
import pytest

from quantus.analysis.paramap.analysis_aggregators.attenuation_column import attenuation_columns, power_law_fit
from quantus.analysis.paramap.framework import ParamapAnalysis
from quantus.analysis.paramap.precomputed import PrecomputedSpectra

from test_phantom_window import _make_inputs

N_AX, N_LAT, STEP, LEN, DELTA_AX_MM = 8, 3, 40, 120, 0.05
EXTRA_DB_PER_CM_MHZ = 0.3          # sample attenuation - reference attenuation
REF = dict(ref_atten=0.5, ref_atten_exp=1.0, ref_atten_offset=0.0, att_wanted_freq_mhz=0.0)


class _Grid:
    def __init__(self):
        rows = 100 + STEP * np.arange(N_AX)
        self.start_ax = np.repeat(rows[:, None], N_LAT, axis=1)
        self.end_ax = self.start_ax + LEN - 1
        self.position_row = self.start_ax + LEN // 2
        self.start_lat = np.repeat((12 + 12 * np.arange(N_LAT))[None, :], N_AX, axis=0)
        self.end_lat = self.start_lat + 11
        self.delta_ax = DELTA_AX_MM
        self.shape = (N_AX, N_LAT)


class _Estimate:
    def __init__(self, mask=None, extra_db_per_cm=None):
        self.grid = _Grid()
        self.frames = [0]
        self.frame_masks = [np.ones(self.grid.shape, bool) if mask is None else mask]
        self.freq = np.linspace(0, 10, 201)                                        # MHz
        depth_cm = self.grid.position_row * DELTA_AX_MM / 10
        self.reference_spectra = np.ones(self.grid.shape + (self.freq.size,)) * 1e3
        # power falls as exp(-4 alpha z), alpha in Np/cm = dB/cm / 8.686
        extra = (extra_db_per_cm or (lambda f: EXTRA_DB_PER_CM_MHZ * f))(self.freq)        # dB/cm at each f
        loss = np.exp(-4 * extra[None, None, :] * depth_cm[:, :, None] / 8.686)
        self.sample_spectra = self.reference_spectra * loss

    def frame_spectrum(self, k, i, j):
        return self.sample_spectra[i, j] if self.frame_masks[k][i, j] else None


def _analyse(estimate=None, **kw):
    image, seg, config = _make_inputs()
    config.analysis_freq_band = [2e6, 6e6]
    config.center_frequency = 4e6
    if estimate is not None:
        config.precomputed_spectra = PrecomputedSpectra(estimate=estimate, frames=[0])
    analysis = ParamapAnalysis(image, config, seg, ["attenuation_column"], **{**REF, "n_fft": 256, **kw})
    analysis.compute_paramaps()
    return analysis


def test_known_attenuation_is_recovered_on_the_precomputed_grid():
    a = _analyse(_Estimate())
    agg = a.aggregate_results
    assert agg.att_col_n_columns == N_LAT
    assert agg.att_col_mean_slope == pytest.approx(0.8, abs=1e-6)          # 0.5 reference + 0.3 extra
    assert agg.att_col_mean_ac == pytest.approx(0.8 * 4, abs=1e-6)          # at the centre frequency, 4 MHz
    assert agg.att_col_mean_specific == pytest.approx(0.8, abs=1e-6)
    np.testing.assert_allclose(agg.att_col_curves, np.tile(0.8 * agg.att_col_freq, (N_LAT, 1)), atol=1e-6)
    assert all(w.results.att_col_slope == pytest.approx(0.8, abs=1e-6) for w in a.windows)


def test_wanted_frequency_kwarg():
    agg = _analyse(_Estimate(), att_wanted_freq_mhz=5.0).aggregate_results
    assert agg.att_col_wanted_freq == 5.0 and agg.att_col_mean_ac == pytest.approx(4.0, abs=1e-6)


def test_short_columns_are_left_out_and_mapped_as_nan():
    mask = np.ones((N_AX, N_LAT), bool)
    mask[4:, 1] = False                                   # column 1: only 4 windows
    a = _analyse(_Estimate(mask))
    assert a.aggregate_results.att_col_n_columns == N_LAT - 1
    col1 = [w for w in a.windows if w.grid_ij[1] == 1]
    assert col1 and all(np.isnan(w.results.att_col_ac) for w in col1)


def test_column_rule_needs_more_than_one_window_length():
    start = np.array([0, 10, 20, 30, 40])[:, None]       # 5 windows, all overlapping the top one
    assert not attenuation_columns(np.ones((5, 1), bool), start, start + 99).any()
    start = np.array([0, 30, 60, 90, 120])[:, None]      # the last ones no longer overlap it
    assert attenuation_columns(np.ones((5, 1), bool), start, start + 99).all()


def test_without_precomputed_spectra_uses_the_analysis_windows():
    """Sample RF = reference RF: no attenuation difference, so the result is the reference attenuation."""
    image, seg, config = _make_inputs(n_lat_phantom=64)
    image.phantom_rf_data = image.rf_data.copy()
    config.analysis_freq_band = [2e6, 6e6]
    config.center_frequency = 4e6
    a = ParamapAnalysis(image, config, seg, ["attenuation_column"], **REF, n_fft=256)
    a.compute_paramaps()
    agg = a.aggregate_results
    n_cols = len({w.lat_min for w in a.windows})
    assert agg.att_col_n_columns == n_cols > 1                         # one estimate per lateral position
    assert agg.att_col_mean_slope == pytest.approx(0.5, abs=1e-6)
    assert agg.att_col_mean_ac == pytest.approx(2.0, abs=1e-6)
    assert all(np.isfinite(w.results.att_col_ac) for w in a.windows)


def test_power_law_is_recovered():
    """Reference without attenuation, sample attenuated by 0.5 f^1.3 dB/cm: the power law is a = 0.5, b = 1.3."""
    a = _analyse(_Estimate(extra_db_per_cm=lambda f: 0.5 * f ** 1.3), ref_atten=0.0)
    agg = a.aggregate_results
    assert agg.att_col_median_pl_a == pytest.approx(0.5, abs=1e-4)
    assert agg.att_col_median_pl_b == pytest.approx(1.3, abs=1e-4)
    assert (agg.att_col_curve_pl_a, agg.att_col_curve_pl_b) == pytest.approx((0.5, 1.3), abs=1e-4)
    assert all(w.results.att_col_pl_b == pytest.approx(1.3, abs=1e-4) for w in a.windows)


def test_power_law_fit_failure_gives_nan():
    a, b = power_law_fit(np.linspace(2, 6, 20), np.full(20, np.nan))
    assert np.isnan(a) and np.isnan(b)


def test_a_split_column_is_fitted_piece_by_piece():
    """Rows 0-6 and 9-15 of one column (a gap at 7-8, e.g. a vessel left out of the ROI): two pieces, each its own
    estimate; the windows of the gap are not used."""
    from quantus.analysis.paramap.analysis_aggregators.attenuation_column import column_pieces, contiguous_pieces
    assert [list(p) for p in contiguous_pieces([0, 1, 2, 5, 6, 9])] == [[0, 1, 2], [5, 6], [9]]
    include = np.ones((16, 1), bool)
    include[7:9, 0] = False
    start = 30 * np.arange(16)                  # 120-sample windows, 30 apart: a piece of 7 spans 180 > 120
    pieces = column_pieces(include, start, start + 119)
    assert [list(r) for _, r in pieces] == [list(range(7)), list(range(9, 16))]
    include[11:13, 0] = False                   # the second piece now 9-10 and 13-15: too short, left out
    assert [list(r) for _, r in column_pieces(include, start, start + 119)] == [list(range(7))]


def test_split_columns_on_the_grid_each_give_the_known_attenuation():
    mask = np.ones((N_AX, N_LAT), bool)
    mask[1, :] = False                          # every column split: pieces 0 (too short) and 2-7 (6 windows)
    a = _analyse(_Estimate(mask))
    agg = a.aggregate_results
    assert agg.att_col_n_columns == N_LAT        # one usable piece per column
    assert agg.att_col_median_slope == pytest.approx(0.8, abs=1e-6)
    assert all(np.isnan(w.results.att_col_ac) for w in a.windows if w.grid_ij[0] == 0)    # the short piece
    assert all(np.isfinite(w.results.att_col_ac) for w in a.windows if w.grid_ij[0] >= 2)
