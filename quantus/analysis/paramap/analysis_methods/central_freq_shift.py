import numpy as np
from scipy.optimize import curve_fit

from ..decorators import *
from ....data_objs.analysis_config import RfAnalysisConfig
from ....data_objs.analysis import Window
from ....data_objs.image import UltrasoundRfImage

CF_METHODS = ("gaussian", "centroid", "peak")


def _gaussian(x, a, x0, sigma):
    return a * np.exp(-((x - x0) ** 2) / (2 * sigma ** 2))


def _peak(f: np.ndarray, p: np.ndarray) -> float:
    return float(f[np.argmax(p)])


def _centroid(f: np.ndarray, p: np.ndarray) -> float:
    return float(np.sum(f * p) / np.sum(p))


def _gaussian_centre(f: np.ndarray, p: np.ndarray) -> float:
    """Centre of a Gaussian fitted to linear power over f. Falls back to the peak if the fit fails or its centre is
    more than half the band width outside the band (an extrapolation, not a centre)."""
    lo, hi = float(f[0]), float(f[-1])
    width = hi - lo
    try:
        popt, _ = curve_fit(_gaussian, f, p, p0=[float(np.max(p)), _peak(f, p), width / 4], maxfev=2000)
        centre, sigma = float(popt[1]), abs(float(popt[2]))
        if np.isfinite(centre) and sigma > 0 and lo - width / 2 <= centre <= hi + width / 2:
            return centre
    except (RuntimeError, ValueError):
        pass
    return _peak(f, p)


@supported_spatial_dims(2, 3)
@output_vars("central_freq_shift", "central_freq_scan", "central_freq_ref")
@dependencies("compute_power_spectra")
@required_kwargs("CF_method")
@default_kwarg_vals("gaussian")
@phantom_window("none")   # does not read the reference RF
def central_freq_shift(scan_rf_window: np.ndarray, phantom_rf_window: np.ndarray,
                    window: Window, config: RfAnalysisConfig,
                    image_data: UltrasoundRfImage, **kwargs) -> None:
    """
    Centre frequency of the sample and reference power spectra in the analysis band, and the shift between them
    (sample - reference, Hz; negative = the sample is shifted down, e.g. by attenuation).

    Only frequencies in config.analysis_freq_band are used, so DC and out-of-band noise cannot win.

    Kwargs:
        CF_method (str): "gaussian" (default): centre of a Gaussian fitted to the linear power spectrum (the peak if
            the fit fails); "centroid": power-weighted mean frequency (first moment); "peak": frequency of the
            highest bin.
        CF_gaussian_fit (bool, optional, old configs): False -> "peak", True -> "gaussian"; when given it decides
            (CF_method is always present: missing settings are filled with their defaults).
    """
    if "CF_gaussian_fit" in kwargs:
        method = "gaussian" if kwargs["CF_gaussian_fit"] else "peak"
    else:
        method = kwargs.get("CF_method") or "gaussian"
    method = str(method).strip().lower()
    if method not in CF_METHODS:
        raise ValueError(f"central_freq_shift: CF_method must be one of {', '.join(CF_METHODS)}, got '{method}'")

    f = np.asarray(window.results.f, float)
    lo, hi = config.analysis_freq_band
    keep = (f >= lo) & (f <= hi)
    if np.count_nonzero(keep) < 3:
        raise ValueError(f"central_freq_shift: fewer than 3 spectrum frequencies in the analysis band "
                         f"{lo / 1e6:g}-{hi / 1e6:g} MHz")
    f = f[keep]
    scan_ps = 10 ** (np.asarray(window.results.ps, float)[keep] / 10)   # dB -> linear power
    ref_ps = 10 ** (np.asarray(window.results.r_ps, float)[keep] / 10)

    estimate = {"gaussian": _gaussian_centre, "centroid": _centroid, "peak": _peak}[method]
    central_freq_scan = estimate(f, scan_ps)
    central_freq_ref = estimate(f, ref_ps)

    window.results.central_freq_scan = central_freq_scan    # Hz
    window.results.central_freq_ref = central_freq_ref      # Hz
    window.results.central_freq_shift = central_freq_scan - central_freq_ref   # Hz
