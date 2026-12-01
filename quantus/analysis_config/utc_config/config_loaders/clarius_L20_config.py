import logging

from ..decorators import *
from ....image_loading.utc_loaders.clarius_rf.parser import clarius_sampling_frequency
from ....data_objs.analysis_config import RfAnalysisConfig, WIN_SIZE_UNITS_MM

@extensions()
def clarius_L20_config(analysis_path: str, **kwargs) -> RfAnalysisConfig:
    """Function to load RF analysis configuration data for Clarius ultrasound data.
    
    Kwargs:
        assert_scan (bool): If True, assert that the scan file name matches the analysis config file name.
        assert_phantom (bool): If True, assert that the phantom file name matches the analysis config file name.
    """
    out = RfAnalysisConfig()

    # Frequency parameters
    out.analysis_freq_band = [8e6, 12e6]  # [lower, upper] (Hz), typical analysis range
    out.center_frequency = 10e6  # Hz, typical center frequency for Clarius probes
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
    # Band sits above the ~7.5 MHz null of L20 firmware 13.0.0 and inside the 13.1.0 band.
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