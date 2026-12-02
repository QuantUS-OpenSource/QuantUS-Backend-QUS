import logging

from ..decorators import *
from ....image_loading.utc_loaders.clarius_rf.parser import clarius_sampling_frequency, clarius_software_version
from ....data_objs.analysis_config import RfAnalysisConfig, WIN_SIZE_UNITS_MM

# Analysis band by acquisition (measured 2026-12-01 on sample + reference spectra, -6 dB band shared by both):
#   software 13.0.x: deep null at ~7.5 MHz (firmware issue) -> band above it, 8.5-13.5 MHz
#   other software (QUS preset data, 13.1): smooth spectrum peaking ~9.5-10 MHz -> 6.5-12.5 MHz
#   rf.yml unreadable: 8.5-12.5 MHz, which avoids the null and lies inside both bands
L20_BANDS = {
    "13.0": ([8.5e6, 13.5e6], 11e6),
    "default": ([6.5e6, 12.5e6], 9.5e6),
    "unknown": ([8.5e6, 12.5e6], 10.5e6),
}


def l20_band_for(scan_path) -> tuple:
    """(analysis band [Hz, Hz], centre frequency Hz, which: '13.0' / 'default' / 'unknown') from the scan's rf.yml."""
    try:
        version = clarius_software_version(scan_path)
    except Exception as e:
        logging.warning(f"clarius_L20_config: could not read the software version from rf.yml ({e}); "
                        f"using {L20_BANDS['unknown'][0][0] / 1e6:g}-{L20_BANDS['unknown'][0][1] / 1e6:g} MHz")
        return (*L20_BANDS["unknown"], "unknown")
    which = "13.0" if version.startswith("13.0.") or version == "13.0" else "default"
    return (*L20_BANDS[which], which)


@extensions()
def clarius_L20_config(analysis_path: str, **kwargs) -> RfAnalysisConfig:
    """Function to load RF analysis configuration data for Clarius ultrasound data.
    
    Kwargs:
        assert_scan (bool): If True, assert that the scan file name matches the analysis config file name.
        assert_phantom (bool): If True, assert that the phantom file name matches the analysis config file name.
    """
    out = RfAnalysisConfig()

    # Frequency parameters: band chosen from the scan's software version (see L20_BANDS)
    band, centre, _ = l20_band_for(kwargs.get("scan_path"))
    out.analysis_freq_band = list(band)  # [lower, upper] (Hz)
    out.center_frequency = centre  # Hz
    # Sampling frequency from the scan's rf.yml (fallback 60e6 Hz if it can't be read),
    # and the transducer band up to Nyquist.
    try:
        out.sampling_frequency = clarius_sampling_frequency(kwargs["scan_path"])
        out.transducer_freq_band = [0, out.sampling_frequency / 2]  # [min, max] (Hz)
    except Exception as e:  # e.g. called without a scan_path, or no single rf.yml next to the scan
        # left empty: the analysis takes the sampling frequency (and the band up to Nyquist) from the scan file
        logging.warning(f"clarius_L20_config: could not read the sampling frequency from rf.yml ({e}); "
                        "the analysis will use the scan file's")
        out.sampling_frequency = None
        out.transducer_freq_band = None
    out.speed_of_sound = 1540.0  # m/s, standard soft-tissue assumption

    # Windowing parameters
    out.ax_win_size = 2  # axial length per window (mm)
    out.ax_win_size_units = WIN_SIZE_UNITS_MM
    out.lat_win_size = 2  # lateral length per window (mm)
    out.lat_win_size_units = WIN_SIZE_UNITS_MM
    out.window_thresh = 1.0  # fraction of window area required inside the ROI
    out.axial_overlap = 0.75  # fraction of window overlap in axial direction
    out.lateral_overlap = 0.75  # fraction of window overlap in lateral direction

    # 3D scan parameters
    out.cor_win_size = None  # coronal length per window (mm)
    out.coronal_overlap = None  # % of window overlap in coronal direction

    return out