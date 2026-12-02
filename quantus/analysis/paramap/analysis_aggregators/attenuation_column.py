"""Attenuation by the spectral difference method along each column of analysis windows: one estimate per column,
fitted across the windows' depths (no depth sub-windows inside a window; compare attenuation_coef, which fits
across sub-windows inside every window).

For every column with enough windows in the ROI, the log of the normalised power spectrum (sample / reference
spectrum of each window) is fitted against window depth at every frequency in the analysis band; the slope gives
the attenuation difference to the reference, and the reference phantom's attenuation is added back:

    att(f) = -slope(f) * 8.686 / 4 + ref_atten * f^ref_atten_exp + ref_atten_offset      [dB/cm]

att(f) is then fitted linearly against frequency (slope = attenuation coefficient slope, dB/cm/MHz; intercept,
dB/cm); the fitted attenuation at the wanted frequency (dB/cm) and that divided by the frequency (specific
attenuation, dB/cm/MHz) are reported too. att(f) is also fitted with a power law a * f^b (nonlinear least squares
on att(f) itself, so curves dipping below zero are fine; a in dB/cm/MHz^b). The exponent b needs a band wide
enough to show the curvature: on a narrow, low band (e.g. C3 1.5-3.5 MHz) the measured curve is nearly straight
and b comes out near 1. Each column's values are written on every window of that column (so
they are drawn as parametric maps), and their mean / median over the columns on the aggregate results.

A column is used when it has at least MIN_COLUMN_WINDOWS windows and they span more than one window length (at
least one of them does not overlap the column's top window). A column that the ROI splits into separate pieces (a
freehand outline drawn around a vessel, say) is fitted piece by piece, each piece being a column of its own under
the same rule, so tissue left out of the ROI between the pieces never enters an estimate (the spectral difference
slope between two depths measures everything between them).

Spectra and columns:
  - power spectra computed before the analysis (Measured from the Data): the windows and spectra of that grid
    (multitaper by default), columns = the grid's columns;
  - otherwise: the analysis's own windows (window sizes and overlaps of the config) and spectra
    (compute_power_spectra: Hann window, reference from the same depth rows and A-lines), columns = windows at the
    same lateral position.
"""
from typing import List, Tuple

import numpy as np
from scipy.optimize import curve_fit

from ..decorators import *
from ..precomputed import precomputed_of
from ....data_objs.analysis import Window, BlankResults
from ....data_objs.analysis_config import RfAnalysisConfig
from ....data_objs.image import UltrasoundRfImage

NEPERS_TO_DB = 8.686
MIN_COLUMN_WINDOWS = 5
WINDOW_OUTPUTS = ("att_col_ac", "att_col_slope", "att_col_intercept", "att_col_specific", "att_col_pl_a",
                  "att_col_pl_b")


def _power_law(f, a, b):
    return a * f ** b


def power_law_fit(freq_mhz: np.ndarray, curve: np.ndarray) -> Tuple[float, float]:
    """(a, b) of curve = a * f^b by nonlinear least squares; (NaN, NaN) if the fit does not converge."""
    try:
        (a, b), _ = curve_fit(_power_law, freq_mhz, curve, p0=[max(float(np.mean(curve / freq_mhz)), 1e-3), 1.0],
                              maxfev=5000)
        return (float(a), float(b)) if np.isfinite(a) and np.isfinite(b) else (np.nan, np.nan)
    except (RuntimeError, ValueError):
        return np.nan, np.nan


def contiguous_pieces(rows: np.ndarray):
    """Runs of consecutive row indices (the pieces of a column the ROI may split)."""
    rows = np.asarray(rows)
    if rows.size == 0:
        return []
    return np.split(rows, np.flatnonzero(np.diff(rows) > 1) + 1)


def column_pieces(include: np.ndarray, start_ax: np.ndarray, end_ax: np.ndarray):
    """[(column j, row indices)] of every contiguous piece of a column that has at least MIN_COLUMN_WINDOWS windows
    spanning more than one window length (a window that does not overlap the piece's top window).
    start_ax / end_ax: (n_ax,) or (n_ax, n_lat) first / last sample of each window (inclusive)."""
    include = np.asarray(include, bool)
    n_ax, n_lat = include.shape
    start_ax = np.broadcast_to(np.asarray(start_ax).reshape(n_ax, -1), (n_ax, n_lat))
    end_ax = np.broadcast_to(np.asarray(end_ax).reshape(n_ax, -1), (n_ax, n_lat))
    out = []
    for j in range(n_lat):
        for rows in contiguous_pieces(np.flatnonzero(include[:, j])):
            if rows.size < MIN_COLUMN_WINDOWS:
                continue
            top_start, top_end = start_ax[rows[0], j], end_ax[rows[0], j]
            overlaps = (start_ax[rows[1:], j] <= top_end) & (end_ax[rows[1:], j] >= top_start)
            if not np.all(overlaps):
                out.append((j, rows))
    return out


def attenuation_columns(include: np.ndarray, start_ax: np.ndarray, end_ax: np.ndarray) -> np.ndarray:
    """(n_ax, n_lat) bool: the windows of the column pieces used (column_pieces)."""
    out = np.zeros(np.asarray(include).shape, bool)
    for j, rows in column_pieces(include, start_ax, end_ax):
        out[rows, j] = True
    return out


def column_fit(log_ratio: np.ndarray, depth_cm: np.ndarray, freq_mhz: np.ndarray, ref_att_db: np.ndarray,
               wanted_freq_mhz: float) -> dict:
    """One column. log_ratio: (n_windows, n_freq) ln(sample / reference power) in the band; depth_cm: (n_windows,);
    ref_att_db: (n_freq,) reference attenuation (dB/cm). Returns the attenuation curve, its R^2 per frequency and
    the linear-fit values."""
    p = np.polyfit(depth_cm, log_ratio, 1)                          # every frequency in one fit
    curve = -p[0] * NEPERS_TO_DB / 4 + ref_att_db                   # dB/cm
    fitted = np.outer(depth_cm, p[0]) + p[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.array([np.corrcoef(log_ratio[:, k], fitted[:, k])[0, 1] for k in range(log_ratio.shape[1])])
    slope, intercept = np.polyfit(freq_mhz, curve, 1)
    ac = slope * wanted_freq_mhz + intercept
    pl_a, pl_b = power_law_fit(freq_mhz, curve)
    return {"curve": curve, "r_squared": r ** 2, "slope": slope, "intercept": intercept, "ac": ac,
            "specific": ac / wanted_freq_mhz, "pl_a": pl_a, "pl_b": pl_b}


def _window_layout(windows: List[Window], config, image_data) -> Tuple[dict, np.ndarray, np.ndarray, np.ndarray,
                                                                         np.ndarray]:
    """(window of each (row, column) cell, include mask, start_ax, end_ax, depth_cm per cell) of the windows:
    the precomputed grid's rows / columns when the run uses it, else rows = distinct axial starts and columns =
    distinct lateral starts of the analysis's own windows."""
    pre = precomputed_of(config)
    if pre is not None and getattr(pre, "active", True) and all(getattr(w, "grid_ij", None) is not None
                                                               for w in windows):
        g = pre.estimate.grid
        cells = {tuple(int(v) for v in w.grid_ij): w for w in windows}
        include = np.zeros(g.shape, bool)
        for i, j in cells:
            include[i, j] = True
        depth_cm = np.asarray(g.position_row, float) * g.delta_ax / 10
        return cells, include, np.asarray(g.start_ax), np.asarray(g.end_ax), depth_cm
    rows = sorted({w.ax_min for w in windows})
    cols = sorted({w.lat_min for w in windows})
    ri, ci = {v: k for k, v in enumerate(rows)}, {v: k for k, v in enumerate(cols)}
    cells = {(ri[w.ax_min], ci[w.lat_min]): w for w in windows}
    include = np.zeros((len(rows), len(cols)), bool)
    start = np.zeros(include.shape, int)
    end = np.zeros(include.shape, int)
    depth_cm = np.zeros(include.shape)
    for (i, j), w in cells.items():
        include[i, j] = True
        start[i, j], end[i, j] = w.ax_min, w.ax_max
        depth_cm[i, j] = (w.ax_min + w.ax_max) / 2 * image_data.axial_res / 10
    return cells, include, start, end, depth_cm


@supported_spatial_dims(2)
@output_vars("att_col_mean_ac", "att_col_median_ac", "att_col_mean_slope", "att_col_median_slope",
             "att_col_mean_specific", "att_col_median_specific", "att_col_n_columns", "att_col_freq",
             "att_col_curves", "att_col_wanted_freq", "att_col_mean_pl_a", "att_col_median_pl_a",
             "att_col_mean_pl_b", "att_col_median_pl_b", "att_col_curve_pl_a", "att_col_curve_pl_b")
@required_kwargs("ref_atten", "ref_atten_exp", "ref_atten_offset", "att_wanted_freq_mhz")
@default_kwarg_vals(0.7, 1., 0., 0.)
@dependencies("compute_power_spectra")
@location("aggregate")
def attenuation_column(windows: List[Window], aggregate_results: BlankResults, config: RfAnalysisConfig,
                       image_data: UltrasoundRfImage, **kwargs) -> None:
    """Attenuation by the spectral difference method along each column of windows, one estimate per column (module
    docstring). Uses the Measured from the Data spectra and grid when the config has them, otherwise the
    analysis's own windows and spectra.

    Kwargs:
        ref_atten, ref_atten_exp, ref_atten_offset: reference attenuation ref_atten * f^ref_atten_exp + offset
            (dB/cm, f in MHz); filled by reference_phantom.
        att_wanted_freq_mhz (float): frequency of the reported attenuation (MHz); 0 = config.center_frequency.

    Writes on every window: att_col_ac (attenuation at the wanted frequency, dB/cm), att_col_slope (dB/cm/MHz),
    att_col_intercept (dB/cm), att_col_specific (dB/cm/MHz), att_col_pl_a (dB/cm/MHz^b) and att_col_pl_b (power
    law a * f^b) -- its column's values, NaN outside the columns used (and for a power law that did not converge).
    Writes on the aggregate results: mean and median of those over the columns (NaN-omitting for the power law),
    the number of columns, the band frequencies (MHz), every column's attenuation curve (dB/cm), the wanted
    frequency (MHz), and the power law fitted to the mean of the column curves (att_col_curve_pl_a / _b).
    """
    wanted = float(kwargs.get("att_wanted_freq_mhz") or 0) or config.center_frequency / 1e6
    lo, hi = np.asarray(config.analysis_freq_band, float) / 1e6
    freq = np.asarray(windows[0].results.f, float) / 1e6            # compute_power_spectra: Hz
    band = (freq >= lo) & (freq <= hi)                              # band edges included
    if np.count_nonzero(band) < 2:
        raise ValueError(f"attenuation_column: fewer than 2 spectrum frequencies in the analysis band "
                         f"{lo:g}-{hi:g} MHz")
    f_band = freq[band]
    ref_att = kwargs["ref_atten"] * f_band ** kwargs["ref_atten_exp"] + kwargs["ref_atten_offset"]

    cells, include, start_ax, end_ax, depth_cm = _window_layout(windows, config, image_data)
    pieces = column_pieces(include, start_ax, end_ax)          # a split column: each piece on its own

    for w in windows:                                               # NaN unless its column is used
        for name in WINDOW_OUTPUTS:
            setattr(w.results, name, np.nan)

    results, curves = [], []
    for j, rows in pieces:
        col_windows = [cells[(int(i), int(j))] for i in rows]
        # nps = 10 log10(sample / reference power) -> natural log of the power ratio
        log_ratio = np.array([np.asarray(w.results.nps, float)[band] for w in col_windows]) * np.log(10) / 10
        col = column_fit(log_ratio, depth_cm[rows, j], f_band, ref_att, wanted)
        results.append(col)
        curves.append(col["curve"])
        for w in col_windows:
            w.results.att_col_ac, w.results.att_col_slope = col["ac"], col["slope"]
            w.results.att_col_intercept, w.results.att_col_specific = col["intercept"], col["specific"]
            w.results.att_col_pl_a, w.results.att_col_pl_b = col["pl_a"], col["pl_b"]

    agg = aggregate_results
    agg.att_col_n_columns = len(results)
    agg.att_col_freq = f_band
    agg.att_col_wanted_freq = wanted
    agg.att_col_curves = np.asarray(curves) if curves else np.empty((0, f_band.size))
    for key in ("ac", "slope", "specific", "pl_a", "pl_b"):
        vals = np.array([r[key] for r in results], float)
        vals = vals[np.isfinite(vals)]                              # a power law that did not converge is NaN
        setattr(agg, f"att_col_mean_{key}", float(np.mean(vals)) if vals.size else np.nan)
        setattr(agg, f"att_col_median_{key}", float(np.median(vals)) if vals.size else np.nan)
    agg.att_col_curve_pl_a, agg.att_col_curve_pl_b = (power_law_fit(f_band, agg.att_col_curves.mean(axis=0))
                                                      if curves else (np.nan, np.nan))
