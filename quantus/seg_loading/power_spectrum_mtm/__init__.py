"""Power spectra over an ROI's window grid: multitaper by default, or Hann, Welch or rectangular; the
analysis band shared by sample and reference, per window and per cine frame."""
from .acquisition import (
    AcquisitionComparison, AcquisitionSettings, compare_acquisitions, find_rf_yml, read_rf_yml, trim_to_common_depth,
)
from .bandwidth import (
    ROIBandwidth, bandwidth_from_bands, bw_options, combine_frame_bandwidths, matlab_prctile, roi_bandwidth,
    roi_window_mask, window_bands,
)
from .multitaper import (
    SpectrumGrid, create_dpss, define_power_spectrum_locations, dpss_tapers, grid_power_spectra, mtm_freq_axis,
    n_tapers, power_spectrum_mtf,
)
from .parameters import (
    KAPPA, MTMCheck, SpectralParameters, check_mtm_parameters, determine_spectral_parameters, round_band_inward,
    window_samples,
)
from .estimators import METHOD_LABELS, METHODS, SpectrumEstimator, make_estimator
from .pipeline import (
    PowerSpectralEstimate, add_frames, add_frames_from_image, frame_window_mask, power_spectral_estimation,
    power_spectral_estimation_from_image, recombine_frames, union_roi,
)

__all__ = [
    "AcquisitionComparison", "AcquisitionSettings", "compare_acquisitions", "find_rf_yml", "read_rf_yml",
    "trim_to_common_depth",
    "ROIBandwidth", "bandwidth_from_bands", "bw_options", "combine_frame_bandwidths", "matlab_prctile",
    "roi_bandwidth", "roi_window_mask", "window_bands",
    "SpectrumGrid", "create_dpss", "define_power_spectrum_locations", "dpss_tapers", "grid_power_spectra",
    "mtm_freq_axis", "n_tapers", "power_spectrum_mtf",
    "KAPPA", "MTMCheck", "SpectralParameters", "check_mtm_parameters", "determine_spectral_parameters",
    "round_band_inward", "window_samples",
    "METHOD_LABELS", "METHODS", "SpectrumEstimator", "make_estimator",
    "PowerSpectralEstimate", "add_frames", "add_frames_from_image", "frame_window_mask",
    "power_spectral_estimation", "power_spectral_estimation_from_image", "recombine_frames", "union_roi",
]
