"""central_freq_shift: centre frequency of sample and reference spectra within the analysis band (gaussian /
centroid / peak). Synthetic spectra written straight into window.results (as compute_power_spectra would)."""

import numpy as np
import pytest

from quantus.analysis.paramap.analysis_methods.central_freq_shift import central_freq_shift
from quantus.data_objs.analysis import Window
from quantus.data_objs.analysis_config import RfAnalysisConfig


def _run(scan_mhz=4.0, ref_mhz=5.0, band=(2e6, 8e6), dc_db=None, **kwargs):
    f = np.linspace(0, 15e6, 3001)
    def db(centre):
        p = np.exp(-((f - centre * 1e6) ** 2) / (2 * (1.2e6) ** 2)) + 1e-6
        if dc_db is not None:
            p[f < 0.3e6] = 10 ** (dc_db / 10)     # strong DC / low-frequency offset
        return 10 * np.log10(p)
    w = Window()
    w.results.f, w.results.ps, w.results.r_ps = f, db(scan_mhz), db(ref_mhz)
    config = RfAnalysisConfig()
    config.analysis_freq_band = list(band)
    central_freq_shift(None, None, w, config, None, **kwargs)
    return w.results


@pytest.mark.parametrize("method", ["gaussian", "centroid", "peak"])
def test_methods_find_the_centre(method):
    r = _run(CF_method=method)
    tol = 0.15e6 if method == "centroid" else 0.01e6   # centroid is pulled toward the band middle a little
    assert abs(r.central_freq_scan - 4e6) < tol
    assert abs(r.central_freq_ref - 5e6) < tol
    assert r.central_freq_shift == pytest.approx(r.central_freq_scan - r.central_freq_ref)


def test_default_is_gaussian():
    assert _run().central_freq_scan == pytest.approx(_run(CF_method="gaussian").central_freq_scan)


def test_dc_outside_the_band_is_ignored():
    r = _run(CF_method="peak", dc_db=20)
    assert abs(r.central_freq_scan - 4e6) < 0.01e6


def test_old_gaussian_flag_still_works():
    assert _run(CF_gaussian_fit=False).central_freq_scan == pytest.approx(_run(CF_method="peak").central_freq_scan)


def test_unknown_method_refused():
    with pytest.raises(ValueError, match="CF_method"):
        _run(CF_method="median")


def test_band_with_too_few_frequencies_refused():
    with pytest.raises(ValueError, match="analysis band"):
        _run(band=(4.0e6, 4.001e6))


@pytest.mark.parametrize("version, band", [("13.0.0-13049d", [8.5e6, 13.5e6]), ("13.1.0-90", [6.5e6, 12.5e6])])
def test_l20_preset_band_follows_software_version(tmp_path, version, band):
    from quantus.analysis_config.utc_config.config_loaders.clarius_L20_config import clarius_L20_config
    (tmp_path / "x_rf.yml").write_text(f"software version: {version}\nsampling rate: 60 MHz\n")
    (tmp_path / "x_rf.raw").write_bytes(b"")
    cfg = clarius_L20_config("", scan_path=str(tmp_path / "x_rf.raw"))
    assert cfg.analysis_freq_band == band
    assert cfg.sampling_frequency == 60e6
