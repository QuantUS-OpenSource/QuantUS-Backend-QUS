"""Parametric map display: "average" (default) = each pixel is the mean of the windows covering it; "window" = the
old drawing (one window's value per pixel)."""

import numpy as np
import pytest

from quantus.analysis.paramap.framework import ParamapAnalysis
from quantus.data_objs.analysis import Window
from quantus.visualizations.paramap.framework import ParamapVisualizations

from test_phantom_window import _make_inputs


def _analysis(values):
    image, seg, config = _make_inputs()
    analysis = ParamapAnalysis(image, config, seg, [])
    analysis.windows = []
    for (a0, a1, l0, l1), v in values:
        w = Window()
        w.ax_min, w.ax_max, w.lat_min, w.lat_max = a0, a1, l0, l1
        w.results.val = v
        analysis.windows.append(w)
    return analysis


def _vis(analysis, tmp_path, **kw):
    return ParamapVisualizations(analysis, [], paramap_folder_path=str(tmp_path), **kw)


def test_overlap_is_averaged(tmp_path):
    a = _analysis([((100, 199, 10, 19), 1.0), ((150, 249, 10, 19), 3.0), ((300, 399, 30, 39), np.nan)])
    vis = _vis(a, tmp_path)
    _, _, num, mask = vis.draw_paramap("val", vis.cmaps[0])
    assert num[120, 15] == 1.0 and num[175, 15] == 2.0 and num[220, 15] == 3.0
    assert np.isnan(num[350, 35]) and not mask[350, 35]          # NaN window adds nothing
    assert np.isnan(num[50, 15]) and not mask[50, 15]            # outside every window


def test_window_display_keeps_the_old_drawing(tmp_path):
    a = _analysis([((100, 199, 10, 19), 1.0), ((150, 249, 10, 19), 3.0)])
    vis = _vis(a, tmp_path, paramap_display="window")
    _, _, num, _ = vis.draw_paramap("val", vis.cmaps[0])
    assert num[175, 15] == 3.0                                    # the last window drawn


def test_unknown_display_refused(tmp_path):
    vis = _vis(_analysis([((100, 199, 10, 19), 1.0)]), tmp_path, paramap_display="blend")
    with pytest.raises(ValueError, match="paramap_display"):
        vis.draw_paramap("val", vis.cmaps[0])
