"""How each parametric map is shown: plain-English name, unit, fixed colour range and colormap.

A fixed range makes the same value the same colour in every image, so maps can be compared by eye; values outside
the range get the end colours. range=None: the map's own lowest to highest value (parameters whose scale depends on
the scanner gain, e.g. Nakagami omega, or that are not tuned yet). Attenuation at the reported frequency scales its
range with that frequency (specific-attenuation range x f), so it stays comparable across probes.

Edit PARAM_DISPLAY to change a name or range; an unlisted parameter gets its code name and its own range.
"""
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Union

COLORMAP = "viridis"     # one perceptually uniform, colour-blind-safe colormap for every QUS parametric map
PARAMAP_ALPHA = 0.65     # opacity of the map over the B-mode (the B-mode shows through)
ROI_OUTLINE = "yellow"   # outline of the ROI (segmentation) on every map image, so a freehand shape stays visible

Range = Optional[Union[Tuple[float, float], Callable[[object], Tuple[float, float]]]]


@dataclass(frozen=True)
class ParamDisplay:
    label: str
    unit: str = ""
    range: Range = None


def _att_at_f(lo_per_mhz: float, hi_per_mhz: float, attr: str):
    """Range of an attenuation at the reported frequency: (lo, hi) dB/cm/MHz x that frequency."""
    def rng(analysis_obj):
        f = getattr(getattr(analysis_obj, "aggregate_results", None), attr, None)
        if not f:
            f = analysis_obj.config.center_frequency / 1e6
        return lo_per_mhz * f, hi_per_mhz * f
    return rng


SPECIFIC_RANGE = (0.0, 1.5)      # dB/cm/MHz
SLOPE_RANGE = (0.0, 2.0)         # dB/cm/MHz
INTERCEPT_RANGE = (-3.0, 3.0)    # dB/cm
PL_A_RANGE = (0.0, 1.5)          # dB/cm/MHz^b
PL_B_RANGE = (0.5, 2.0)

PARAM_DISPLAY = {
    # attenuation: whole column / depth profile
    "att_col_ac": ParamDisplay("Attenuation at {f} MHz (Whole Column)", "dB/cm",
                               _att_at_f(*SPECIFIC_RANGE, "att_col_wanted_freq")),
    "att_col_specific": ParamDisplay("Specific Attenuation (Whole Column)", "dB/cm/MHz", SPECIFIC_RANGE),
    "att_col_slope": ParamDisplay("Attenuation Slope (Whole Column)", "dB/cm/MHz", SLOPE_RANGE),
    "att_col_intercept": ParamDisplay("Attenuation Intercept (Whole Column)", "dB/cm", INTERCEPT_RANGE),
    "att_col_pl_a": ParamDisplay("Attenuation Power-Law Coefficient (Whole Column)", "dB/cm/MHz^b", PL_A_RANGE),
    "att_col_pl_b": ParamDisplay("Attenuation Power-Law Exponent (Whole Column)", "", PL_B_RANGE),
    "att_blk_ac": ParamDisplay("Attenuation at {f} MHz (Depth Profile)", "dB/cm",
                               _att_at_f(*SPECIFIC_RANGE, "att_blk_wanted_freq")),
    "att_blk_specific": ParamDisplay("Specific Attenuation (Depth Profile)", "dB/cm/MHz", SPECIFIC_RANGE),
    "att_blk_slope": ParamDisplay("Attenuation Slope (Depth Profile)", "dB/cm/MHz", SLOPE_RANGE),
    "att_blk_intercept": ParamDisplay("Attenuation Intercept (Depth Profile)", "dB/cm", INTERCEPT_RANGE),
    "att_blk_pl_a": ParamDisplay("Attenuation Power-Law Coefficient (Depth Profile)", "dB/cm/MHz^b", PL_A_RANGE),
    "att_blk_pl_b": ParamDisplay("Attenuation Power-Law Exponent (Depth Profile)", "", PL_B_RANGE),
    # attenuation within each window
    "att_coef": ParamDisplay("Attenuation Coefficient (Within Each Window)", "dB/cm/MHz", SPECIFIC_RANGE),
    "ac_slope": ParamDisplay("Attenuation Slope (Within Each Window)", "dB/cm/MHz", SLOPE_RANGE),
    "ac_intercept": ParamDisplay("Attenuation Intercept (Within Each Window)", "dB/cm", INTERCEPT_RANGE),
    # backscatter (ranges after the BSC review)
    "bsc": ParamDisplay("Backscatter Coefficient", "1/cm-sr"),
    "bsc_single_freq": ParamDisplay("Backscatter Coefficient (Single Frequency)", "1/cm-sr"),
    # envelope statistics
    # moments: m about 1.3-2.5 (per depth row across a window's few lines, biased high)
    "nak_u": ParamDisplay("Nakagami Shape (m) (moments)", "", (0.0, 3.0)),
    "nak_w": ParamDisplay("Nakagami Scale (omega) (moments)", ""),
    "nak_m_mle": ParamDisplay("Nakagami Shape (m) (MLE)", "", (0.0, 3.0)),
    "nak_omega_mle": ParamDisplay("Nakagami Scale (omega) (MLE)", ""),
    "hk_k": ParamDisplay("Homodyned-K k", ""),
    "hk_mu": ParamDisplay("Homodyned-K mu", ""),
    "hk_err": ParamDisplay("Homodyned-K Fit Error", ""),
    # spectral (hidden in the GUI)
    "mbf": ParamDisplay("Midband Fit", "dB"),
    "ss": ParamDisplay("Spectral Slope", "dB/MHz"),
    "si": ParamDisplay("Spectral Intercept", "dB"),
    "central_freq_shift": ParamDisplay("Centre Frequency Shift", "Hz"),
    "central_freq_scan": ParamDisplay("Sample Centre Frequency", "Hz"),
    "central_freq_ref": ParamDisplay("Reference Centre Frequency", "Hz"),
    # B-mode
    "bmode_mean": ParamDisplay("Mean B-mode Intensity", "dB"),
    "snr": ParamDisplay("B-mode SNR", ""),
}


# GUI buttons: (group, short name) of each map
SHORT = {
    "att_col_ac": ("Attenuation: Whole Column", "At {f} MHz"),
    "att_col_specific": ("Attenuation: Whole Column", "Specific"),
    "att_col_slope": ("Attenuation: Whole Column", "Slope"),
    "att_col_intercept": ("Attenuation: Whole Column", "Intercept"),
    "att_col_pl_a": ("Attenuation: Whole Column", "Power Law Coeff"),
    "att_col_pl_b": ("Attenuation: Whole Column", "Power Law Power"),
    "att_blk_ac": ("Attenuation: Depth Profile", "At {f} MHz"),
    "att_blk_specific": ("Attenuation: Depth Profile", "Specific"),
    "att_blk_slope": ("Attenuation: Depth Profile", "Slope"),
    "att_blk_intercept": ("Attenuation: Depth Profile", "Intercept"),
    "att_blk_pl_a": ("Attenuation: Depth Profile", "Power Law Coeff"),
    "att_blk_pl_b": ("Attenuation: Depth Profile", "Power Law Power"),
    "att_coef": ("Attenuation: Within Window", "Coefficient"),
    "ac_slope": ("Attenuation: Within Window", "Slope"),
    "ac_intercept": ("Attenuation: Within Window", "Intercept"),
    "bsc": ("Backscatter", "BSC"),
    "bsc_single_freq": ("Backscatter", "BSC, One Frequency"),
    "nak_u": ("Nakagami (moments)", "Shape m"),
    "nak_w": ("Nakagami (moments)", "Scale omega"),
    "nak_m_mle": ("Nakagami (MLE)", "Shape m"),
    "nak_omega_mle": ("Nakagami (MLE)", "Scale omega"),
    "hk_k": ("Homodyned K", "k"),
    "hk_mu": ("Homodyned K", "mu"),
    "hk_err": ("Homodyned K", "Fit Error"),
    "mbf": ("Spectral", "Midband Fit"),
    "ss": ("Spectral", "Slope"),
    "si": ("Spectral", "Intercept"),
    "central_freq_shift": ("Centre Frequency", "Shift"),
    "central_freq_scan": ("Centre Frequency", "Sample"),
    "central_freq_ref": ("Centre Frequency", "Reference"),
    "bmode_mean": ("B-mode", "Mean Intensity"),
    "snr": ("B-mode", "SNR"),
}


# other images of a run (visualization functions' plots): file stem -> button name
PLOT_LABELS = {"nps_plot": "Normalized Spectra"}


# the frequency an attenuation map is reported at: aggregate result holding it, per parameter
REPORT_FREQ_ATTR = {"att_col_ac": "att_col_wanted_freq", "att_blk_ac": "att_blk_wanted_freq"}


def _fill(text: str, param: str, analysis_obj=None) -> str:
    """Put the reported frequency in place of {f} (the run's, else the config's centre frequency, else
    'report')."""
    if "{f}" not in text:
        return text
    f = None
    if analysis_obj is not None:
        f = getattr(getattr(analysis_obj, "aggregate_results", None), REPORT_FREQ_ATTR.get(param, ""), None)
        if not f:
            try:
                f = analysis_obj.config.center_frequency / 1e6
            except AttributeError:
                f = None
    return text.replace("{f} MHz", f"{f:.1f} MHz" if f else "report frequency")


def group_and_short(param: str, analysis_obj=None) -> Tuple[str, str]:
    """(group, short name) for the GUI; unlisted parameters: ('Other', their code name)."""
    group, short = SHORT.get(param, ("Other", param))
    return group, _fill(short, param, analysis_obj)


def order(param: str) -> int:
    """Position of a parameter in PARAM_DISPLAY (lists follow it: by measurement), unlisted ones last."""
    keys = list(PARAM_DISPLAY)
    return keys.index(param) if param in keys else len(keys)


def format_value(param: str, value) -> str:
    """A value as the GUI shows it: attenuation results to two decimals, others to three significant figures."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if param.startswith(("att_col_", "att_blk_")) or param in ("att_coef", "ac_slope", "ac_intercept"):
        return f"{v:.2f}"
    return f"{v:.3g}"


def display_for(param: str) -> ParamDisplay:
    return PARAM_DISPLAY.get(param, ParamDisplay(param))


def title(param: str, analysis_obj=None) -> str:
    """Plain-English name with its unit, e.g. 'Specific attenuation (whole column) [dB/cm/MHz]'."""
    d = display_for(param)
    label = _fill(d.label, param, analysis_obj)
    return f"{label} [{d.unit}]" if d.unit else label


def value_range(param: str, analysis_obj, values) -> Tuple[float, float]:
    """Colour range of a map: the parameter's fixed range, else the finite values' own range."""
    import numpy as np
    rng = display_for(param).range
    if callable(rng):
        try:
            return tuple(float(v) for v in rng(analysis_obj))
        except (AttributeError, TypeError, ValueError, ZeroDivisionError):
            rng = None
    if rng is not None:
        return float(rng[0]), float(rng[1])
    vals = np.asarray([v for v in values if v is not None and np.isfinite(v)], float)
    return (float(vals.min()), float(vals.max())) if vals.size else (0.0, 0.0)
