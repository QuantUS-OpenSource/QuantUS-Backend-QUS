"""analysis_step_frames: a cine ROI analysed frame by frame, each frame with its own mask."""
import copy

import numpy as np

from quantus.entrypoints import analysis_frames, analysis_step, analysis_step_frames
from test_phantom_window import _make_inputs

KW = dict(ref_atten=0.7, ref_atten_exp=1., ref_atten_offset=0., n_secs=5, sec_overlap=0.5, n_fft=256)


def _cine(n_frames=3):
    image, seg, config = _make_inputs()
    rng = np.random.default_rng(1)
    image.rf_data = rng.normal(size=(n_frames,) + image.rf_data.shape)
    image.bmode = np.abs(image.rf_data)
    seg.frame_masks = {}
    for f in range(n_frames):
        m = np.zeros(seg.seg_mask.shape, bool)
        m[100 + 20 * f:500, 10:54 - 4 * f] = True
        seg.frame_masks[f] = m
    return image, seg, config


def test_frames_are_the_cine_rois_frames():
    image, seg, _ = _cine()
    assert analysis_frames(image, seg) == [0, 1, 2]
    seg.frame_masks = {}
    assert analysis_frames(image, seg) == [seg.frame]


def test_each_frame_matches_a_single_frame_run_with_its_own_mask():
    image, seg, config = _cine()
    done = []
    res = analysis_step_frames("paramap", image, config, seg, ["attenuation_coef", "nakagami_params"],
                               on_frame_done=lambda f, n, total: done.append((f, n, total)), **KW)
    assert list(res) == [0, 1, 2] and [d[1:] for d in done] == [(1, 3), (2, 3), (3, 3)]
    for f, obj in res.items():
        one = copy.copy(seg)
        one.frame, one.seg_mask = f, seg.frame_masks[f]
        ref = analysis_step("paramap", image, config, one, ["attenuation_coef", "nakagami_params"], **KW)
        assert len(obj.windows) == len(ref.windows)
        for p in ("att_coef", "nak_u"):
            assert np.allclose([getattr(w.results, p) for w in obj.windows],
                               [getattr(w.results, p) for w in ref.windows], equal_nan=True)
    assert len({len(o.windows) for o in res.values()}) > 1          # the masks differ, so do the windows


def test_parallel_gives_the_same_results():
    image, seg, config = _cine()
    seq = analysis_step_frames("paramap", image, config, seg, ["nakagami_params"], n_workers=1)
    par = analysis_step_frames("paramap", image, config, seg, ["nakagami_params"], n_workers=3)
    for f in seq:
        assert np.allclose([w.results.nak_u for w in seq[f].windows], [w.results.nak_u for w in par[f].windows])
        assert callable(par[f].ordered_funcs[0])
