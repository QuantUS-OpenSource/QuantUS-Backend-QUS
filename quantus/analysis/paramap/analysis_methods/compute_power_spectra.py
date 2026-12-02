import numpy as np

from ..transforms import compute_power_spec
from ..decorators import *
from ....data_objs.analysis_config import RfAnalysisConfig
from ....data_objs.analysis import Window
from ....data_objs.image import UltrasoundRfImage

# spectrum_method: "zoom_hann" = QuantUS's original spectra (Hann window, zoom FFT of n_fft points over the transducer
# band); the others are the estimators of Measured from the Data (power_spectrum_mtm.estimators: detrended lines,
# unit-energy tapers, one-sided |FFT|^2 of MTM_NFFT points), so in-run spectra can be compared with those
SPECTRUM_METHODS = ("zoom_hann", "multitaper", "hann", "welch", "rectangular")
MTM_NFFT = 1024          # as Measured from the Data (raised to the next power of two for longer windows)
MTM_KAPPA = 0.2          # multitaper NW = kappa * analysis band width * window duration, as Measured from the Data


def _estimator_spectrum(rf: np.ndarray, method: str, band_mhz, fs_hz: float):
    """(f Hz, power) of an RF window (samples x lines), averaged over its lines, with a Measured from the Data
    estimator."""
    from ....seg_loading.power_spectrum_mtm.estimators import make_estimator
    from ....seg_loading.power_spectrum_mtm.multitaper import mtm_freq_axis
    from ....seg_loading.power_spectrum_mtm.parameters import NW_MIN

    x = np.asarray(rf, float).reshape(rf.shape[0], -1)
    n = x.shape[0]
    fs_mhz = fs_hz / 1e6
    nfft = max(MTM_NFFT, 1 << (n - 1).bit_length())
    nw = 3.0
    if method == "multitaper":
        b = float(band_mhz[1] - band_mhz[0])
        nw = max(NW_MIN, np.floor(2 * MTM_KAPPA * b * n / fs_mhz + 0.5) / 2)   # nearest 0.5, as the page does
    ps = make_estimator(method, n, nw)(x, fs_mhz, nfft).mean(axis=1)
    return mtm_freq_axis(fs_mhz, nfft) * 1e6, ps


@supported_spatial_dims(2, 3)
@phantom_window("matched_all_frames")  # reference PS averaged over lines of every reference frame
@output_vars("f", "nps", "r_ps", "ps")
@required_kwargs("n_fft", "spectrum_method")
@default_kwarg_vals(8192, "zoom_hann")
def compute_power_spectra(scan_rf_window: np.ndarray, phantom_rf_window: np.ndarray,
                    window: Window, config: RfAnalysisConfig,
                    image_data: UltrasoundRfImage, **kwargs) -> None:
    """Compute power spectra for a single window (or, with spectra computed before the analysis -- Measured
    from the Data, config.precomputed_spectra -- take them: the window's grid spectra, or for the whole-ROI
    window the mean of the frame's window spectra; nothing is recomputed).

    Kwargs (spectra computed here only):
        n_fft (int): zoom_hann: frequency samples over the transducer band.
        spectrum_method (str): "zoom_hann" (default, QuantUS's original), or a Measured from the Data estimator:
            "multitaper" (NW = 0.2 x analysis band width x window duration, nearest 0.5), "hann", "welch",
            "rectangular" (power_spectrum_mtm.estimators; 1024-point FFT).
    Writes f (Hz), ps, r_ps (dB, 10 log10 of power) and nps = ps - r_ps (dB).
    """
    from ..precomputed import precomputed_of
    pre = precomputed_of(config)
    if pre is not None and getattr(pre, "active", True):     # inactive: this run computes the spectra (as before)
        ij = getattr(window, "grid_ij", None)
        f, ps, rPs, nps = (pre.window_spectra(*ij, band_hz=config.transducer_freq_band) if ij is not None
                           else pre.mean_spectra(band_hz=config.transducer_freq_band))
        window.results.nps = nps  # dB
        window.results.f = f      # Hz
        window.results.ps = ps    # dB
        window.results.r_ps = rPs # dB
        return
    method = str(kwargs.get('spectrum_method', 'zoom_hann')).strip().lower()
    if method not in SPECTRUM_METHODS:
        raise ValueError(f"compute_power_spectra: spectrum_method must be one of {', '.join(SPECTRUM_METHODS)}, "
                         f"got '{method}'")
    if method != "zoom_hann":
        band_mhz = np.asarray(config.analysis_freq_band, float) / 1e6
        f, ps = _estimator_spectrum(scan_rf_window, method, band_mhz, config.sampling_frequency)
        _, rPs = _estimator_spectrum(phantom_rf_window, method, band_mhz, config.sampling_frequency)
        lo, hi = config.transducer_freq_band
        keep = (f >= lo - 1e-6) & (f <= hi + 1e-6)
        floor = 1e-12 * max(float(np.max(ps)), float(np.max(rPs)), 1e-300)   # DC is ~0 after detrending
        f = f[keep]
        ps = 10 * np.log10(np.maximum(ps[keep], floor))
        rPs = 10 * np.log10(np.maximum(rPs[keep], floor))
        window.results.nps = ps - rPs  # dB
        window.results.f = f            # Hz
        window.results.ps = ps          # dB
        window.results.r_ps = rPs       # dB
        return
    n_fft = kwargs['n_fft']
    f, ps = compute_power_spec(
        scan_rf_window, config.transducer_freq_band[0],
        config.transducer_freq_band[1], config.sampling_frequency,
        n_fft
    )
    ps = 10 * np.log10(ps)  # power -> dB
    f, rPs = compute_power_spec(
        phantom_rf_window, config.transducer_freq_band[0],
        config.transducer_freq_band[1], config.sampling_frequency,
        n_fft
    )
    rPs = 10 * np.log10(rPs)
    nps = np.asarray(ps) - np.asarray(rPs)
    # Fill in attributes defined in ResultsClass above
    window.results.nps = nps # dB
    window.results.f = f # Hz
    window.results.ps = ps # dB
    window.results.r_ps = rPs # dB
