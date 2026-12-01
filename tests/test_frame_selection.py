"""Cine frame selection: quick quality checks and subsetting (quantus.image_loading.frame_selection)."""
from types import SimpleNamespace

import numpy as np
import pytest

from quantus.image_loading.frame_selection import cine_frame_indices, frame_quality, subset_frames


def _cine(n=20, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((200, 32))
    rf = np.stack([base + 0.05 * rng.standard_normal(base.shape) for _ in range(n)]).astype(np.float32)
    bm = np.log10(np.abs(rf) + 1e-3)
    sc = np.stack([np.full((10, 12), k, dtype=float) for k in range(n)])
    return SimpleNamespace(rf_data=rf, bmode=bm, sc_bmode=sc, phantom_rf_data=np.ones((200, 32)),
                           frame_indices=None)


def test_clean_cine_has_no_flags():
    q = frame_quality(_cine())
    assert q.flagged == []
    assert np.all(q.motion < 0.15)
    assert np.allclose(np.median(q.level_db), 0)


def test_flags_motion_and_level():
    img = _cine()
    rng = np.random.default_rng(5)
    img.rf_data[4] = rng.standard_normal(img.rf_data[4].shape)          # unrelated frame: motion
    img.bmode[4] = np.log10(np.abs(img.rf_data[4]) + 1e-3)
    img.rf_data[9] *= 0.3                                                # 10 dB weaker: echo level
    img.bmode[9] = np.log10(np.abs(img.rf_data[9]) + 1e-3)
    q = frame_quality(img)
    assert "motion" in q.flags[4]
    assert "echo level" in q.flags[9]
    assert q.reasons(9) == "echo level"
    assert set(q.flagged) >= {4, 9}
    assert all(set(f) <= {"motion", "echo level"} for f in q.flags)      # (no clipping check any more)


def test_subset_keeps_three_dims_and_original_indices():
    img = _cine(10)
    sub = subset_frames(img, [7, 2, 5])
    assert sub.rf_data.shape == (3, 200, 32) and sub.bmode.shape[0] == 3 and sub.sc_bmode.shape[0] == 3
    assert list(sub.frame_indices) == [2, 5, 7]
    assert np.array_equal(sub.sc_bmode[:, 0, 0], [2, 5, 7])
    assert sub.phantom_rf_data is img.phantom_rf_data                    # reference shared, not subset
    one = subset_frames(sub, [1])                                        # composes, stays 3D
    assert one.rf_data.ndim == 3 and list(one.frame_indices) == [5]
    assert list(cine_frame_indices(img)) == list(range(10))
    assert img.rf_data.shape[0] == 10                                    # original untouched


def test_subset_rejects_bad_frames():
    with pytest.raises(ValueError):
        subset_frames(_cine(5), [])
    with pytest.raises(ValueError):
        subset_frames(_cine(5), [5])


def test_roi_frames_round_trip_through_cine_numbers():
    from quantus.image_loading.frame_selection import roi_frames_to_cine, roi_frames_to_positions
    full = _cine(10)
    sub = subset_frames(full, [1, 3, 4, 8])                      # positions 0..3 -> cine 1, 3, 4, 8
    info = {"Frame": 2, "Frame Range": (0, 3), "Frames": [0, 2, 3], "Accepted Frames": [2],
            "Frame Checks": {0: {"ok": True}, 3: {"ok": False}}, "Frame ROIs": {2: {"box": 1}}}
    saved = roi_frames_to_cine(sub, info)
    assert saved["Frame"] == 4 and saved["Frames"] == [1, 4, 8] and saved["Frame Range"] == (1, 8)
    assert saved["Cine Frames"] == [1, 3, 4, 8] and set(saved["Frame Checks"]) == {1, 8}
    assert roi_frames_to_positions(sub, saved) == {**info, "Frame Numbering": "cine", "Cine Frames": [1, 3, 4, 8]}
    on_full = roi_frames_to_positions(full, saved)               # loaded with every frame: cine positions
    assert on_full["Frame"] == 4 and on_full["Frames"] == [1, 4, 8] and on_full["Frame Range"] == (1, 8)
    other = subset_frames(full, [4, 8, 9])                       # frame 1 excluded now: dropped from lists
    moved = roi_frames_to_positions(other, saved)
    assert moved["Frame"] == 0 and moved["Frames"] == [0, 1] and set(moved["Frame ROIs"]) == {0}
    with pytest.raises(ValueError):
        roi_frames_to_positions(subset_frames(full, [1, 8]), saved)   # the ROI's own frame excluded
    legacy = {"Frame": 3}
    assert roi_frames_to_positions(sub, legacy) is legacy
