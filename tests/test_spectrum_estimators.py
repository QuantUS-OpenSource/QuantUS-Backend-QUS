"""Spectrum estimators on the window grid (power_spectrum_mtm.estimators): same contract and scale."""
import numpy as np
import pytest

from quantus.seg_loading.power_spectrum_mtm import METHODS, make_estimator
from quantus.seg_loading.power_spectrum_mtm.multitaper import (
    define_power_spectrum_locations, dpss_tapers, grid_power_spectra, mtm_freq_axis, power_spectrum_mtf,
)

FS = 30.0      # MHz
NFFT = 1024


@pytest.mark.parametrize("method", METHODS)
def test_white_noise_scale_is_the_same_for_every_method(method):
    rng = np.random.default_rng(0)
    x = rng.standard_normal((160, 400)) * 3.0              # variance 9
    s = make_estimator(method, 160, nw=3)(x, FS, NFFT)
    assert s.shape == (NFFT // 2 + 1, 400)
    interior = s[20:-20].mean()
    assert interior == pytest.approx(2 * 9, rel=0.1)        # one-sided: 2 s^2 per bin


@pytest.mark.parametrize("method", METHODS)
def test_sinusoid_peak_at_its_frequency(method):
    t = np.arange(160) / FS
    x = np.sin(2 * np.pi * 5.0 * t)[:, None] + 0.01 * np.random.default_rng(1).standard_normal((160, 3))
    s = make_estimator(method, 160, nw=3)(x, FS, NFFT)
    f = mtm_freq_axis(FS, NFFT)
    res = make_estimator(method, 160, nw=3).resolution_mhz(FS)
    # within its resolution (the multitaper's tone is flat over +/- W, so its top bin can be anywhere there)
    assert f[np.argmax(s[:, 0])] == pytest.approx(5.0, abs=max(0.15, res))


def test_multitaper_estimator_is_the_adaptive_mtm():
    x = np.random.default_rng(2).standard_normal((120, 5))
    a = make_estimator("multitaper", 120, nw=2.5)(x, FS, NFFT)
    b = power_spectrum_mtf(x, dpss_tapers(120, 2.5), FS, NFFT)
    assert np.allclose(a, b)


def test_resolution_orders_and_grid_accepts_any_method():
    e = {m: make_estimator(m, 160, nw=3) for m in METHODS}
    r = {m: e[m].resolution_mhz(FS) for m in METHODS}
    assert r["rectangular"] < r["hann"] < r["welch"]
    assert r["multitaper"] == pytest.approx(3 / (160 / FS))
    rng = np.random.default_rng(3)
    axial = np.repeat(np.arange(600)[:, None] * 0.05, 64, axis=1)
    lateral = np.repeat(np.arange(64)[None] * 0.3, 600, axis=0)
    grid = define_power_spectrum_locations(axial, lateral, 8.0, 20.0, 10, 50, 4.0, 3.0, 3.0)
    rf = rng.standard_normal((600, 64))
    mtm = grid_power_spectra(rf, grid, FS, NFFT)                                       # DPSS tapers (default)
    mtm2 = grid_power_spectra(rf, grid, FS, NFFT, tapers=make_estimator("multitaper", int(grid.ax_lengths[0]), 3.0))
    assert np.allclose(mtm, mtm2)
    for m in ("hann", "welch", "rectangular"):
        ps = grid_power_spectra(rf, grid, FS, NFFT, tapers=make_estimator(m, int(grid.ax_lengths[0]), 3.0))
        assert ps.shape == mtm.shape and np.all(np.isfinite(ps))
        assert ps[..., 30:-30].mean() == pytest.approx(mtm[..., 30:-30].mean(), rel=0.15)   # same scale
