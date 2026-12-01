"""Interactive ROI helpers for the power check."""

import pickle
from types import SimpleNamespace

import numpy as np
import pytest

from quantus.seg_loading.correlation_length.roi import (
    rf_outline_points, roi_spline_for_pkl, save_roi_pkl, sector_roi_from_box, shape_roi,
)


def _linear(n_samples=400, n_lines=60, d_ax=0.05, pitch=0.2):
    axial = np.repeat(np.arange(n_samples)[:, None] * d_ax, n_lines, axis=1)
    lateral = np.repeat(((np.arange(n_lines) - (n_lines - 1) / 2) * pitch)[None], n_samples, axis=0)
    return axial, lateral


def _sector(n_samples=500, n_lines=81, r0=20.0, d_r=0.1, width_deg=60.0):
    r = r0 + np.arange(n_samples) * d_r
    th = np.deg2rad(width_deg * (np.arange(n_lines) / (n_lines - 1) - 0.5))
    return r[:, None] * np.cos(th)[None] - r0, r[:, None] * np.sin(th)[None]


def test_box_on_a_linear_probe_is_the_rf_rectangle():
    axial, lateral = _linear()
    roi = sector_roi_from_box(axial, lateral, -2.0, 2.0, 5.0, 10.0)
    assert roi.rows == (100, 200)
    assert roi.lines == tuple(np.nonzero(np.abs(lateral[0]) <= 2.0)[0][[0, -1]])
    assert roi.depth_range_mm == pytest.approx((5.0, 10.0))
    m = roi.mask(*axial.shape)
    assert m.sum() == 101 * (roi.lines[1] - roi.lines[0] + 1)   # rows 100..200
    # box drawn upside down / right to left gives the same ROI
    assert sector_roi_from_box(axial, lateral, 2.0, -2.0, 10.0, 5.0).rows == roi.rows


def test_box_on_a_sector_follows_the_beam_lines():
    axial, lateral = _sector()
    roi = sector_roi_from_box(axial, lateral, -5.0, 5.0, 10.0, 30.0)
    (r1, r2), (l1, l2) = roi.rows, roi.lines
    rm = int(np.floor((r1 + r2) / 2 + 0.5))
    assert np.all(np.abs(lateral[rm, l1:l2 + 1]) <= 5.0)               # lines inside the box at mid depth
    assert abs(lateral[rm, l1 - 1]) > 5.0 and abs(lateral[rm, l2 + 1]) > 5.0
    # outline: top row, last line, bottom row, first line -> an annular sector, wider at the bottom
    assert np.ptp(roi.x_mm[roi.z_mm > 25]) > np.ptp(roi.x_mm[roi.z_mm < 12])
    # a box between lines snaps to the nearest one
    narrow = sector_roi_from_box(axial, lateral, 0.01, 0.02, 10.0, 30.0)
    assert narrow.lines[0] == narrow.lines[1]


def test_outline_points_and_pkl_round_trip_without_scan_conversion(tmp_path):
    axial, lateral = _linear()
    roi = sector_roi_from_box(axial, lateral, -2.0, 2.0, 5.0, 10.0)
    x, y = rf_outline_points(roi, max_per_side=20)
    assert x.min() == roi.lines[0] and x.max() == roi.lines[1] and y.min() == roi.rows[0] and y.max() == roi.rows[1]
    assert x.size <= 4 * 20
    image = SimpleNamespace(sc_bmode=None, scan_name="scan", phantom_name="phantom", rf_data=np.zeros(axial.shape))
    sx, sy = roi_spline_for_pkl(image, roi)
    np.testing.assert_array_equal(sx, rf_outline_points(roi)[0])
    path = save_roi_pkl(tmp_path / "roi.pkl", image, roi, frame=0, extra={"Note": 1})
    info = pickle.load(open(path, "rb"))
    assert {"Spline X", "Spline Y", "Scan Name", "Phantom Name", "Frame", "RF Rows", "RF Lines", "Note"} <= set(info)
    assert info["RF Rows"] == roi.rows and info["Frame"] == 0
    # what pkl_roi does without scan conversion: polygon of the spline in (line, sample) space
    from PIL import Image, ImageDraw
    mask = Image.new("L", (axial.shape[1], axial.shape[0]), 0)
    ImageDraw.Draw(mask).polygon(list(zip(info["Spline X"], info["Spline Y"])), outline=1, fill=1)
    np.testing.assert_array_equal(np.array(mask).astype(bool), roi.mask(*axial.shape))
    # the ROI in RF indices: outline + mask cropped to its bounding box
    assert info["RF Mask Frame Shape (samples, A-lines)"] == axial.shape
    assert info["RF Mask Origin (sample, A-line)"] == (roi.rows[0], roi.lines[0])
    assert info["RF Mask"].all()
    assert info["RF Mask"].shape == (roi.rows[1] - roi.rows[0] + 1, roi.lines[1] - roi.lines[0] + 1)
    np.testing.assert_array_equal(info["RF Spline A-lines"], rf_outline_points(roi)[0])


def test_pkl_roi_uses_the_saved_rf_mask_and_ignores_a_different_rf_size(tmp_path):
    from quantus.seg_loading.seg_loaders.pkl_roi import pkl_roi as _entry
    pkl_roi = _entry["func"]                                # @extensions wraps the loader in a dict
    axial, lateral = _linear()
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    roi = shape_roi(axial, lateral, 1.5 * np.cos(t), 8.0 + 2.0 * np.sin(t))
    image = SimpleNamespace(sc_bmode=None, scan_name="scan", phantom_name="phantom", rf_data=np.zeros(axial.shape),
                            axial=axial[:, 0], lateral=lateral[0], axial_res=0.05, lateral_res=0.2)
    path = save_roi_pkl(tmp_path / "shape.pkl", image, roi)
    np.testing.assert_array_equal(pkl_roi(image, str(path)).seg_mask.astype(bool), roi.rf_mask)
    # RF size differs from the one the mask was saved for: falls back to the outline
    other = SimpleNamespace(sc_bmode=None, rf_data=np.zeros((axial.shape[0] + 10, axial.shape[1])))
    seg = pkl_roi(other, str(path))
    assert seg.seg_mask.shape == other.rf_data.shape and seg.seg_mask.any()


def test_rf_spline_from_sc_interpolates_inside_the_sector():
    from quantus.seg_loading.seg_loaders.pkl_roi import rf_spline_from_sc
    yy, xx = np.mgrid[0:50, 0:40]
    sc = np.ones((50, 40)); sc[:, :5] = 0                    # left strip outside the sector (maps to 0)
    image = SimpleNamespace(sc_bmode=sc, xmap=np.where(sc > 0, xx // 2, 0), ymap=np.where(sc > 0, 3 * yy, 0))
    lines, samples = rf_spline_from_sc(image, [10.5, 20.0], [4.5, 10.0])
    np.testing.assert_allclose(samples, [13.5, 30.0])
    np.testing.assert_allclose(lines, [5.0, 10.0])
    # an edge point next to the outside strip is not pulled towards line 0
    lines, _ = rf_spline_from_sc(image, [4.6], [10.0])
    assert lines[0] >= 2.0


def test_scan_converted_spline_maps_back_to_the_roi_lines_and_samples():
    # toy scan conversion: sc pixel (y, x) -> RF line = x // 2, sample = 3 * y
    n_sc_y, n_sc_x = 200, 120
    yy, xx = np.mgrid[0:n_sc_y, 0:n_sc_x]
    image = SimpleNamespace(sc_bmode=np.ones((n_sc_y, n_sc_x)), xmap=xx // 2, ymap=3 * yy,
                            axial_res=0.05, sc_axial_res=0.15, scan_name="s", phantom_name="p")
    axial, lateral = _linear(n_samples=600, n_lines=60)
    roi = sector_roi_from_box(axial, lateral, -2.0, 2.0, 5.0, 20.0)
    sx, sy = roi_spline_for_pkl(image, roi)
    lines = image.xmap[sy.astype(int), sx.astype(int)]
    samples = image.ymap[sy.astype(int), sx.astype(int)]
    assert lines.min() == roi.lines[0] and lines.max() == roi.lines[1]
    assert abs(samples.min() - roi.rows[0]) <= 2 and abs(samples.max() - roi.rows[1]) <= 2  # 3 samples per sc pixel


def test_save_roi_pkl_also_writes_a_matlab_roi_struct_with_1_based_indices(tmp_path):
    from scipy.io import loadmat
    axial, lateral = _linear()
    roi = sector_roi_from_box(axial, lateral, -2.0, 2.0, 5.0, 10.0)
    image = SimpleNamespace(sc_bmode=None, scan_name="scan", phantom_name="phantom", rf_data=np.zeros(axial.shape))
    path = save_roi_pkl(tmp_path / "roi.pkl", image, roi, frame=2, extra={"Frames": [2, 3]})
    m = loadmat(str(path.with_suffix(".mat")), squeeze_me=True, struct_as_record=False)["ROI"]
    assert m.mask.shape == axial.shape and m.mask.sum() == roi.mask(*axial.shape).sum()
    np.testing.assert_array_equal(m.sample_range, np.array(roi.rows) + 1)
    np.testing.assert_array_equal(m.line_range, np.array(roi.lines) + 1)
    assert m.frame == 3 and list(m.frames) == [3, 4] and m.shape == "sector_or_rectangle"


def test_cine_roi_saves_a_mask_per_frame_in_pkl_and_mat(tmp_path):
    from scipy.io import loadmat
    from quantus.seg_loading.seg_loaders.pkl_roi import pkl_roi as _entry
    axial, lateral = _linear()
    main = sector_roi_from_box(axial, lateral, -2.0, 2.0, 5.0, 10.0)
    own = (-1.0, 3.0, 6.0, 12.0)                              # frame 4's own box (mm)
    image = SimpleNamespace(sc_bmode=None, scan_name="s", phantom_name="p", rf_data=np.zeros((5,) + axial.shape),
                            axial=axial[:, 0], lateral=lateral[0], axial_res=0.05, lateral_res=0.2)
    path = save_roi_pkl(tmp_path / "cine.pkl", image, main, frame=1,
                        extra={"Frames": [1, 4], "Frame ROIs": {4: {"box_mm": own}}})
    seg = _entry["func"](image, str(path))
    expected4 = sector_roi_from_box(axial, lateral, *own)
    np.testing.assert_array_equal(seg.frame_masks[1].astype(bool), main.mask(*axial.shape))
    np.testing.assert_array_equal(seg.frame_masks[4].astype(bool), expected4.mask(*axial.shape))
    m = loadmat(str(path.with_suffix(".mat")), squeeze_me=True, struct_as_record=False)["ROI"]
    assert m.frame_masks.shape == axial.shape + (2,) and list(m.frames) == [2, 5]
    np.testing.assert_array_equal(m.frame_sample_ranges[1], np.array(expected4.rows) + 1)
    np.testing.assert_array_equal(m.frame_line_ranges[1], np.array(expected4.lines) + 1)
