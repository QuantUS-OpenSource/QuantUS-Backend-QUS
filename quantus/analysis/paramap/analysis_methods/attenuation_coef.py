import numpy as np

from ..transforms import compute_power_spec
from ..decorators import *
from ....data_objs.analysis_config import RfAnalysisConfig
from ....data_objs.analysis import Window
from ....data_objs.image import UltrasoundRfImage

@supported_spatial_dims(2, 3)
@output_vars("att_coef", "att_coefs", "att_subf", "ac_slope", "ac_intercept")
@required_kwargs("ref_atten", "ref_atten_exp", "ref_atten_offset", "n_secs", "sec_overlap", "n_fft")
@default_kwarg_vals(0.7, 1., 0., 5, 0.50, 8192)
@phantom_window("central_lines")  # reference spectrum averaged over central phantom lines (MATLAB-matched)
def attenuation_coef(scan_rf_window: np.ndarray, phantom_rf_window: np.ndarray,
                    window: Window, config: RfAnalysisConfig,
                    image_data: UltrasoundRfImage, **kwargs) -> None:
    """Compute the window-level attenuation coefficient using the Spectral Difference
    Method for Local Attenuation Estimation. The window is split into n_secs overlapping
    axial sections, and the spectral ratio vs. depth is fit at every frequency in the
    analysis band.

    For scan-level AC estimates (computed from every window's curve at once), also run
    the "ac_scan_stats" aggregate function.

    Kwargs:
        ref_atten (float): Reference phantom attenuation (dB/cm/MHz^ref_atten_exp).
        ref_atten_exp (float): Frequency exponent of the reference attenuation.
        ref_atten_offset (float): Frequency-independent reference attenuation (dB/cm).
        n_secs (int): Number of axial sections per window.
        sec_overlap (float): Fractional overlap between axial sections.
        n_fft (int): Number of frequency samples in the analysis band.

    Writes:
        att_coef: Window-level AC (dB/cm/MHz), mean of att_coefs / att_subf. Scalar,
            so it's drawn as a parametric map and summarized by descr_vals.
        att_coefs: Window-level AC vs. frequency (dB/cm), one value per att_subf.
        att_subf: Frequencies of att_coefs (MHz).
        ac_slope: Slope of a linear fit of att_coefs vs. att_subf (dB/cm/MHz) -- the
            attenuation coefficient slope (ACS). Scalar, so also drawn as a parametric map.
        ac_intercept: Intercept of that fit (dB/cm). Scalar, so also drawn as a parametric map.
    """
    if phantom_rf_window.ndim == 3:
        assert scan_rf_window.ndim == 2, "AC only supported for 2D data"
        # print("3D Phantom with shape", phantom_rf_window.shape)
        phantom_rf_window = phantom_rf_window[:,:,0]
        
    n_secs = kwargs['n_secs']
    sec_overlap = kwargs['sec_overlap']
    ref_atten = kwargs['ref_atten']
    ref_atten_exp = kwargs['ref_atten_exp']
    ref_atten_offset = kwargs['ref_atten_offset']
    n_fft = kwargs['n_fft']
    
    roi_len = (scan_rf_window.shape[0]-1) * image_data.axial_res
    start_depth = window.ax_min * image_data.axial_res
    sec_len = roi_len / ((1-sec_overlap)*(n_secs-1) + 1)

    sec_start_indices = []; sec_end_indices = []
    for i in range(n_secs):
        sec_start_depth = start_depth + i*(1-sec_overlap)*sec_len
        sec_end_depth = start_depth + i*(1-sec_overlap)*sec_len + sec_len
        sec_start_indices.append(np.ceil(sec_start_depth/image_data.axial_res)-window.ax_min)
        sec_end_indices.append(np.floor(sec_end_depth/image_data.axial_res)-window.ax_min)
    sec_start_indices = np.array(sec_start_indices).astype(int)
    sec_end_indices = np.array(sec_end_indices).astype(int)

    sampling_frequency = config.sampling_frequency
    start_frequency = config.analysis_freq_band[0]
    end_frequency = config.analysis_freq_band[1]

    # Initialize arrays for storing intensities (log of power spectrum for each frequency)
    ps_sample = np.zeros((n_secs, n_fft))  # ROI power spectra
    ps_ref = np.zeros((n_secs, n_fft))     # Phantom power spectra

    # reference spectra cache for this run, kept on the analysed image (analysis_step works on its own copy)
    cache = image_data.__dict__.setdefault("_attenuation_ref_ps_cache", {})
    ref_policy = getattr(attenuation_coef, "phantom_window", ("central_lines",))[0]

    sec_start_depths = []
    for i, (sec_start_ix, sec_end_ix) in enumerate(zip(sec_start_indices, sec_end_indices)):
        sub_window_rf = scan_rf_window[sec_start_ix:sec_end_ix+1]
        f, ps = compute_power_spec(sub_window_rf, start_frequency, end_frequency, sampling_frequency, n_fft, use_hanning=False)
        ps_sample[i] = ps
        
        # With the "central_lines" reference the slice depends only on the depth rows, so windows in the same rows
        # share its spectra: computed once per section rows and reused (identical results; most of the run time
        # otherwise). Any other reference slice depends on the window's A-lines too, so they are part of the key.
        key = (window.ax_min + sec_start_ix, window.ax_min + sec_end_ix, phantom_rf_window.shape[1],
               start_frequency, end_frequency, sampling_frequency, n_fft,
               None if ref_policy == "central_lines" and np.asarray(image_data.bmode).ndim == 2   # 3D: matched
               else (window.lat_min, window.lat_max, getattr(window, "cor_min", None)))
        ref_ps = cache.get(key)
        if ref_ps is None:
            ref_sub_window_rf = phantom_rf_window[sec_start_ix:sec_end_ix+1]
            _, ref_ps = compute_power_spec(ref_sub_window_rf, start_frequency, end_frequency, sampling_frequency,
                                           n_fft, use_hanning=False)
            cache[key] = ref_ps
        ps_ref[i] = ref_ps
        
        start_depth = (sec_start_ix + window.ax_min)*image_data.axial_res
        sec_start_depths.append(start_depth)
        
    half_sec_len = (sec_end_indices[0] - sec_start_indices[0])*image_data.axial_res/2
    depths = (sec_start_depths + half_sec_len)/10
    with np.errstate(divide="ignore", invalid="ignore"):
        spectral_ratios = np.log(ps_sample/ps_ref)

    # slope of the spectral ratio vs depth at every frequency in one least-squares fit (columns = frequencies;
    # same result as fitting each frequency on its own). A section with no power (0/0 or x/0: NaN / ±inf) is left
    # out of that frequency's fit; it used to be set to 0 / ±1.8e308 (np.nan_to_num(x, 1) passes 1 as copy=, not as
    # the fill value), which bent or wrecked the slope. A frequency with < 2 finite sections gets NaN.
    nepers_to_db = 8.686
    finite = np.isfinite(spectral_ratios)
    if finite.all():
        slopes = np.polyfit(depths, spectral_ratios, 1)[0]
    else:
        slopes = np.full(spectral_ratios.shape[1], np.nan)
        whole = finite.all(axis=0)
        if whole.any():
            slopes[whole] = np.polyfit(depths, spectral_ratios[:, whole], 1)[0]
        for j in np.flatnonzero(~whole):
            ok = finite[:, j]
            if ok.sum() >= 2:
                slopes[j] = np.polyfit(np.asarray(depths)[ok], spectral_ratios[ok, j], 1)[0]
    att_temp = nepers_to_db * slopes / -4
        
    att_ref = ref_atten*np.pow(f/1e6, ref_atten_exp) + ref_atten_offset
    att = att_temp + att_ref

    subf = f*1e-6 # MHz
    window.results.att_coefs = att   # db/cm
    window.results.att_subf = subf   # MHz
    # Scalar reductions for the parametric maps: the paramap visualizer only colors scalar
    # per-window results, not arrays, so att_coefs/att_subf alone never produce a map (see
    # ParamapVisualizations.export_visualizations, which skips array-valued results).

    # Division-based AC: mean of att/f. Skip 0 Hz in case the analysis band starts there.
    pos = (subf > 0) & np.isfinite(att)   # frequencies without a slope (no power) are left out
    window.results.att_coef = np.mean(att[pos] / subf[pos]) if pos.any() else np.nan  # dB/cm/MHz

    # The slope of attenuation vs. frequency is the standard clinical "attenuation
    # coefficient slope" (ACS) biomarker, so it doubles as a meaningful single-valued map.
    fin = np.isfinite(att)
    ac_slope, ac_intercept = np.polyfit(subf[fin], att[fin], 1) if fin.sum() >= 2 else (np.nan, np.nan)
    window.results.ac_slope = ac_slope          # dB/cm/MHz
    window.results.ac_intercept = ac_intercept  # dB/cm
