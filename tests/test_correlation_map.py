"""Correlation-length maps (correlation_map.py)."""

import numpy as np
import pytest

from quantus.seg_loading.correlation_length.correlation import correlation_lengths
from quantus.seg_loading.correlation_length.correlation_map import correlation_length_map


def _positions(n_samples, n_lines, d_ax=0.05, d_lat=0.3, ax0=0.0):
    axial = np.repeat(ax0 + np.arange(n_samples)[:, None] * d_ax, n_lines, axis=1)
    lateral = np.repeat((np.arange(n_lines) - n_lines / 2)[None] * d_lat, n_samples, axis=0)
    return axial, lateral


def _mid(n_lines):
    return int(np.sign(n_lines / 2) * np.floor(abs(n_lines / 2) + 0.5)) - 1


def test_map_centre_column_equals_the_depth_profile():
    rng = np.random.default_rng(2)
    n_samples, n_lines = 500, 60
    rf = rng.normal(size=(2, n_samples, n_lines))
    axial, lateral = _positions(n_samples, n_lines)
    prof = correlation_lengths(rf, axial, lateral, 3.0, 4.0, 5.0, 20.0, 4)
    m = correlation_length_map(rf, axial, lateral, 3.0, 4.0, 5.0, 20.0, 4, lat_step_lines=5)
    centre = int(np.nonzero(m.cols == _mid(n_lines))[0][0])
    np.testing.assert_allclose(m.depth_mm[:, centre], prof.depths_mm)
    np.testing.assert_allclose(m.ax_corr_mm[:, centre], prof.ax_corr_mm)
    np.testing.assert_allclose(m.lat_corr_mm[:, centre], prof.lat_corr_mm)
    assert np.all(np.diff(m.cols) == 5)
    # columns whose full window doesn't fit are NaN; the edges of a 4 mm (13-line) window
    half = (m.window_lines[0] - 1) // 2
    fits = (m.cols - half >= 0) & (m.cols + half < n_lines)
    assert np.all(np.isnan(m.lat_mean_lines[:, ~fits])) and np.all(np.isfinite(m.lat_mean_lines[:, fits]))
    w = m.recommended_window()
    assert w["lat_window_lines"] == np.nanmax(m.recommended_lat_window_lines)
    assert len(m.to_table()) == fits.sum() * len(m.rows)


def test_map_region_limits_the_recommended_window():
    rng = np.random.default_rng(3)
    n_samples, n_lines = 500, 60
    rf = rng.normal(size=(1, n_samples, n_lines))
    axial, lateral = _positions(n_samples, n_lines)
    m = correlation_length_map(rf, axial, lateral, 3.0, 4.0, lat_step_lines=5)
    i, j = np.unravel_index(int(np.nanargmax(m.recommended_lat_window_lines)), m.depth_mm.shape)
    m.lat_corr_mm[i, j] *= 50  # an artefact (wall / reverberation) in one window
    whole = m.recommended_window()
    assert (whole["lat_at_depth_mm"], whole["lat_at_lateral_mm"]) == (m.depth_mm[i, j], m.lateral_mm[i, j])
    d = m.depth_mm[i, j]
    region = m.recommended_window(depth_range_mm=(d + 0.5, None))  # excludes that row
    assert region["lat_window_lines"] < whole["lat_window_lines"]
    assert region["depth_range_mm"][0] > d
    with pytest.raises(ValueError, match="No measured windows"):
        m.recommended_window(depth_range_mm=(1000, 2000))


def test_map_with_a_lateral_fraction_measures_only_inside_the_region():
    from quantus.seg_loading.correlation_length.correlation import _central_region
    rng = np.random.default_rng(8)
    n_samples, n_lines, n_frames = 500, 80, 2
    rf = rng.normal(size=(n_frames, n_samples, n_lines))
    axial, lateral = _positions(n_samples, n_lines)
    first, last = _central_region(n_lines, _mid(n_lines), 0.5)
    m = correlation_length_map(rf, axial, lateral, 3.0, 3.0, 5.0, 20.0, 4, lateral_fraction=0.5)
    measured = np.isfinite(m.lat_mean_lines).any(axis=0)
    assert np.all(m.cols[measured] - 5 >= first) and np.all(m.cols[measured] + 5 <= last)
