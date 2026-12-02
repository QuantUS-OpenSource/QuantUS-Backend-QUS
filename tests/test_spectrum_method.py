"""compute_power_spectra spectrum_method: QuantUS's zoom-FFT Hann spectra (default) or the Measured from the Data
estimators, for spectra computed in the analysis; and declared defaults filled in by analysis_step."""

import numpy as np
import pytest

from quantus.analysis.paramap.framework import ParamapAnalysis
from quantus.entrypoints import analysis_step

from test_phantom_window import _make_inputs


def _spectra(method, same_as_reference=False, **kw):
    image, seg, config = _make_inputs(n_lat_phantom=64)
    if same_as_reference:
        image.phantom_rf_data = image.rf_data.copy()
    a = ParamapAnalysis(image, config, seg, ["compute_power_spectra"], n_fft=256, spectrum_method=method, **kw)
    a.compute_paramaps()
    return a, config


@pytest.mark.parametrize("method", ["multitaper", "hann", "welch", "rectangular"])
def test_estimators_on_the_measured_from_the_data_grid(method):
    a, config = _spectra(method)
    f = a.windows[0].results.f
    assert np.allclose(np.diff(f), config.sampling_frequency / 1024)                # 1024-point FFT bins
    assert f[0] >= config.transducer_freq_band[0] - 1 and f[-1] <= config.transducer_freq_band[1] + 1
    for w in a.windows:
        assert np.all(np.isfinite(w.results.ps)) and np.allclose(w.results.nps, w.results.ps - w.results.r_ps)


@pytest.mark.parametrize("method", ["zoom_hann", "multitaper", "welch"])
def test_same_sample_and_reference_gives_zero_nps(method):
    a, _ = _spectra(method, same_as_reference=True)
    assert all(np.allclose(w.results.nps, 0, atol=1e-9) for w in a.windows)


def test_default_is_the_original_zoom_hann():
    image, seg, config = _make_inputs(n_lat_phantom=64)
    a = ParamapAnalysis(image, config, seg, ["compute_power_spectra"], n_fft=256)
    a.compute_paramaps()
    b, _ = _spectra("zoom_hann")
    np.testing.assert_allclose(a.windows[0].results.ps, b.windows[0].results.ps)
    assert len(a.windows[0].results.f) == 256


def test_unknown_method_refused():
    with pytest.raises(ValueError, match="spectrum_method"):
        _spectra("periodogram")


def test_analysis_step_fills_declared_defaults():
    image, seg, config = _make_inputs(n_lat_phantom=64)
    a = analysis_step("paramap", image, config, seg, ["compute_power_spectra"])     # no n_fft / spectrum_method
    assert a.analysis_kwargs["n_fft"] == 8192 and a.analysis_kwargs["spectrum_method"] == "zoom_hann"
