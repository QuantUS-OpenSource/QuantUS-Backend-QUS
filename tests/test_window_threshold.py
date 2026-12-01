"""Window inclusion threshold (framework.generate_seg_windows): a window is kept if more than window_thresh of it
lies inside the segmentation, or if it lies fully inside it (so window_thresh = 1.0 means "fully inside").
Synthetic data: windows of exactly 100 samples x 10 lines (2.5 mm / 0.025 mm, 3.0 mm / 0.3 mm)."""

import numpy as np
import pytest

from quantus.analysis.paramap.framework import ParamapAnalysis
from quantus.data_objs.analysis_config import RfAnalysisConfig, WIN_SIZE_UNITS_MM
from quantus.data_objs.image import UltrasoundRfImage
from quantus.data_objs.seg import BmodeSeg

N_AX, N_LAT = 600, 64


def _windows(mask: np.ndarray, window_thresh: float):
    image = UltrasoundRfImage("scan.raw", "phantom.raw")
    image.rf_data = np.zeros((N_AX, N_LAT))
    image.phantom_rf_data = np.zeros((N_AX, N_LAT))
    image.axial_res, image.lateral_res = 0.025, 0.3     # mm per sample / per line
    image.spatial_dims = 2
    seg = BmodeSeg()
    seg.seg_mask, seg.splines, seg.frame = mask, [], 0
    config = RfAnalysisConfig()
    config.transducer_freq_band, config.analysis_freq_band = [1e6, 9e6], [3e6, 7e6]
    config.center_frequency, config.sampling_frequency, config.speed_of_sound = 5e6, 30e6, 1540.
    config.ax_win_size, config.lat_win_size = 2.5, 3.0  # 100 samples x 10 lines
    config.ax_win_size_units = config.lat_win_size_units = WIN_SIZE_UNITS_MM
    config.window_thresh = window_thresh
    config.axial_overlap = config.lateral_overlap = 0.5
    config.cor_win_size = None
    analysis = ParamapAnalysis(image, config, seg, [])
    analysis.generate_seg_windows()
    return [(w.ax_min, w.ax_max, w.lat_min, w.lat_max) for w in analysis.windows]


def _box(ax0, ax1, lat0, lat1):
    mask = np.zeros((N_AX, N_LAT), dtype=bool)
    mask[ax0:ax1, lat0:lat1] = True
    return mask


def test_threshold_1_keeps_a_window_fully_inside():
    # the segmentation is exactly one window: that window is fully inside (the old "> 1.0" kept none)
    assert _windows(_box(100, 200, 10, 20), 1.0) == [(100, 199, 10, 19)]


def test_threshold_1_drops_a_window_one_pixel_outside():
    mask = _box(100, 200, 10, 20)
    mask[199, 19] = False                               # 999 of the window's 1000 pixels inside
    assert _windows(mask, 1.0) == []


@pytest.mark.parametrize("thresh, kept", [(0.5, False), (0.49, True)])
def test_window_exactly_at_the_threshold_is_dropped_as_before(thresh, kept):
    # the window at (100, 10) is exactly half inside (rows 100-149 of 100-199): kept only above the threshold
    windows = _windows(_box(100, 150, 10, 20), thresh)
    assert ((100, 199, 10, 19) in windows) is kept
