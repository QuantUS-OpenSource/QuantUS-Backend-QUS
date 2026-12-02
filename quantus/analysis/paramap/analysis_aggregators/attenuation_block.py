"""Attenuation depth profile: the spectral difference method in overlapping depth blocks of each column of analysis
windows, between attenuation_column (one estimate per column) and attenuation_coef (one per window, from
sub-windows).

Block size: the distance from a block's top window to its bottom window is at least att_block_wavelengths
wavelengths at the centre frequency, and at least one window length (so the bottom window no longer overlaps the
top one: an independent window at each end). The precision of a block follows this depth. On the S1 phantom, with
50 wavelengths (about 2.7 cm on C3, 1.5 cm on L15, 0.8 cm on L20) 81-93% of the blocks and 92-98% of the mapped
windows were within +-10% of the phantom's attenuation; with 35 wavelengths only 59-68% of the blocks. A block also
needs at least MIN_BLOCK_WINDOWS windows, so a column needs to be about two blocks deep for a profile.
A column the ROI splits into separate pieces (a freehand outline around a vessel, say) is handled piece by piece:
blocks never cross a gap, so tissue left out of the ROI never enters an estimate.

Blocks overlap by att_block_overlap percent of the block (the next block starts the rest of the block further down,
at least one row; 100 = a block at every row), plus one block ending at the column's last window if the others
stop short of it. Every window gets the mean of the estimates of the blocks containing it. Consecutive blocks share
most of their windows, so a column of depth D holds about D / (block depth) independent estimates however many
blocks it has.

In each block the fit is the one of attenuation_column (attenuation_column.column_fit): ln(sample / reference
power) against window depth at every frequency of the analysis band, the reference attenuation added back, then a
linear and a power-law fit of the attenuation curve against frequency. Spectra and columns as attenuation_column:
the Measured from the Data grid and spectra when the config has them, otherwise the analysis's own windows and
spectra (compute_power_spectra).
"""
from typing import List

import numpy as np

from ..decorators import *
from ..precomputed import precomputed_of
from ....data_objs.analysis import Window, BlankResults
from ....data_objs.analysis_config import RfAnalysisConfig
from ....data_objs.image import UltrasoundRfImage
from .attenuation_column import _window_layout, column_fit, contiguous_pieces

MIN_BLOCK_WINDOWS = 5
WINDOW_OUTPUTS = ("att_blk_ac", "att_blk_slope", "att_blk_intercept", "att_blk_specific", "att_blk_pl_a",
                  "att_blk_pl_b")
VALUE_KEYS = ("ac", "slope", "intercept", "specific", "pl_a", "pl_b")


def _need(start_ax, end_ax, top: int, min_span: float) -> float:
    """Samples a block starting at `top` must span (top window start to bottom window start): at least one window
    length and at least min_span."""
    return max(float(end_ax[top] - start_ax[top] + 1), float(min_span))


def _min_block_end(start_ax: np.ndarray, end_ax: np.ndarray, top: int, min_span: float) -> int:
    """Index of the last window of the minimum-size block starting at `top`, -1 if the column is too short."""
    below = np.flatnonzero(start_ax[top:] >= start_ax[top] + _need(start_ax, end_ax, top, min_span))
    return top + int(below[0]) if below.size else -1


def _block_ok(start_ax, end_ax, first: int, last: int, min_span: float) -> bool:
    return (last - first + 1 >= MIN_BLOCK_WINDOWS
            and start_ax[last] >= start_ax[first] + _need(start_ax, end_ax, first, min_span))


def column_blocks(rows: np.ndarray, start_ax: np.ndarray, end_ax: np.ndarray, min_span: float,
                  overlap_pct: float = 75.0) -> List[np.ndarray]:
    """Overlapping blocks (arrays of row indices) of one column, top down (module docstring). rows: the column's
    window rows (ascending); start_ax / end_ax: first / last sample of each of those rows' windows; min_span: the
    minimum distance (samples) from a block's top window to its bottom one, besides one window length."""
    blocks, top = [], 0
    while top < len(rows):
        last = _min_block_end(start_ax, end_ax, top, min_span)
        if last < 0:
            break
        if last - top + 1 >= MIN_BLOCK_WINDOWS:
            blocks.append(np.arange(top, last + 1))
        step = (1 - overlap_pct / 100) * (start_ax[last] - start_ax[top])     # samples to the next block
        nxt = np.flatnonzero(start_ax[top + 1:] >= start_ax[top] + step)
        if nxt.size == 0:
            break
        top = top + 1 + int(nxt[0])
    end = len(rows) - 1
    if blocks and blocks[-1][-1] < end:          # one block ending at the column's last window
        tops = [t for t in range(end, -1, -1) if _block_ok(start_ax, end_ax, t, end, min_span)]
        if tops:
            blocks.append(np.arange(tops[0], end + 1))
    return [np.asarray(rows[b]) for b in blocks]


def _sample_spacing_mm(windows: List[Window], config, image_data) -> float:
    """Depth per RF sample (mm) of the windows' sample indices (as attenuation_column._window_layout)."""
    pre = precomputed_of(config)
    if pre is not None and getattr(pre, "active", True) and all(getattr(w, "grid_ij", None) is not None
                                                               for w in windows):
        return float(pre.estimate.grid.delta_ax)
    return float(image_data.axial_res)


@supported_spatial_dims(2)
@output_vars("att_blk_mean_ac", "att_blk_median_ac", "att_blk_mean_slope", "att_blk_median_slope",
             "att_blk_mean_specific", "att_blk_median_specific", "att_blk_mean_pl_a", "att_blk_median_pl_a",
             "att_blk_mean_pl_b", "att_blk_median_pl_b", "att_blk_n_blocks", "att_blk_freq", "att_blk_curves",
             "att_blk_wanted_freq", "att_blk_blocks", "att_blk_min_depth_mm")
@required_kwargs("ref_atten", "ref_atten_exp", "ref_atten_offset", "att_wanted_freq_mhz", "att_block_wavelengths",
                  "att_block_overlap")
@default_kwarg_vals(0.7, 1., 0., 0., 50., 75.)
@dependencies("compute_power_spectra")
@location("aggregate")
def attenuation_block(windows: List[Window], aggregate_results: BlankResults, config: RfAnalysisConfig,
                      image_data: UltrasoundRfImage, **kwargs) -> None:
    """Attenuation depth profile: overlapping depth blocks in each column of windows (module docstring).

    Kwargs:
        ref_atten, ref_atten_exp, ref_atten_offset: reference attenuation ref_atten * f^ref_atten_exp + offset
            (dB/cm, f in MHz); filled by reference_phantom.
        att_wanted_freq_mhz (float): frequency of the reported attenuation (MHz); 0 = config.center_frequency.
        att_block_wavelengths (float): minimum distance from a block's top window to its bottom one, in wavelengths
            at config.center_frequency (config.speed_of_sound); at least one window length in any case (default 50).
        att_block_overlap (float): overlap of consecutive blocks, percent of the block (0-100; 100 = a block at
            every row; default 75).

    Writes on every window: att_blk_ac (attenuation at the wanted frequency, dB/cm), att_blk_slope (dB/cm/MHz),
    att_blk_intercept (dB/cm), att_blk_specific (dB/cm/MHz), att_blk_pl_a (dB/cm/MHz^b), att_blk_pl_b (power law
    a * f^b) -- the mean over the blocks containing it, NaN for windows in no block.
    Writes on the aggregate results: mean and median of those over the blocks (NaN-omitting), the number of blocks,
    the band frequencies (MHz), every block's attenuation curve (dB/cm), the wanted frequency (MHz), the minimum
    block depth from att_block_wavelengths (mm) and a list of the blocks (column, top / bottom depth in cm, number
    of windows, values).
    """
    n_wavelengths = float(kwargs.get("att_block_wavelengths", 50.0))
    if n_wavelengths < 0:
        raise ValueError(f"attenuation_block: att_block_wavelengths must be >= 0, got {n_wavelengths:g}")
    overlap = float(kwargs.get("att_block_overlap", 75.0))
    if not 0 <= overlap <= 100:
        raise ValueError(f"attenuation_block: att_block_overlap must be 0-100 percent, got {overlap:g}")
    wanted = float(kwargs.get("att_wanted_freq_mhz") or 0) or config.center_frequency / 1e6
    lo, hi = np.asarray(config.analysis_freq_band, float) / 1e6
    freq = np.asarray(windows[0].results.f, float) / 1e6            # compute_power_spectra: Hz
    band = (freq >= lo) & (freq <= hi)
    if np.count_nonzero(band) < 2:
        raise ValueError(f"attenuation_block: fewer than 2 spectrum frequencies in the analysis band "
                         f"{lo:g}-{hi:g} MHz")
    f_band = freq[band]
    ref_att = kwargs["ref_atten"] * f_band ** kwargs["ref_atten_exp"] + kwargs["ref_atten_offset"]

    wavelength_mm = config.speed_of_sound / config.center_frequency * 1e3
    min_depth_mm = n_wavelengths * wavelength_mm
    min_span = min_depth_mm / _sample_spacing_mm(windows, config, image_data)     # samples

    cells, include, start_ax, end_ax, depth_cm = _window_layout(windows, config, image_data)
    n_ax, n_lat = include.shape
    start_ax = np.broadcast_to(np.asarray(start_ax).reshape(n_ax, -1), (n_ax, n_lat))
    end_ax = np.broadcast_to(np.asarray(end_ax).reshape(n_ax, -1), (n_ax, n_lat))

    for w in windows:                                               # NaN unless the window is in a block
        for name in WINDOW_OUTPUTS:
            setattr(w.results, name, np.nan)
    sums = {}                                                       # window id -> (summed values, number of blocks)

    results, curves, blocks_info = [], [], []
    for j in range(n_lat):
        for rows in contiguous_pieces(np.flatnonzero(include[:, j])):     # blocks never cross a gap in the ROI
            if rows.size < MIN_BLOCK_WINDOWS:
                continue
            for blk in column_blocks(rows, start_ax[rows, j], end_ax[rows, j], min_span, overlap):
                blk_windows = [cells[(int(i), int(j))] for i in blk]
                log_ratio = np.array([np.asarray(w.results.nps, float)[band] for w in blk_windows]) * np.log(10) / 10
                fit = column_fit(log_ratio, depth_cm[blk, j], f_band, ref_att, wanted)
                results.append(fit)
                curves.append(fit["curve"])
                blocks_info.append({"column": int(j), "top_cm": float(depth_cm[blk[0], j]),
                                    "bottom_cm": float(depth_cm[blk[-1], j]), "n_windows": int(blk.size),
                                    **{k: float(fit[k]) for k in VALUE_KEYS}})
                vals = np.array([fit[k] for k in VALUE_KEYS], float)
                for w in blk_windows:
                    total, n = sums.get(id(w), (np.zeros(len(VALUE_KEYS)), 0))
                    sums[id(w)] = (total + vals, n + 1)

    for w in windows:                                               # mean of the blocks containing the window
        if id(w) in sums:
            total, n = sums[id(w)]
            for name, v in zip(WINDOW_OUTPUTS, total / n):
                setattr(w.results, name, float(v))

    agg = aggregate_results
    agg.att_blk_n_blocks = len(results)
    agg.att_blk_freq = f_band
    agg.att_blk_wanted_freq = wanted
    agg.att_blk_min_depth_mm = min_depth_mm
    agg.att_blk_curves = np.asarray(curves) if curves else np.empty((0, f_band.size))
    agg.att_blk_blocks = blocks_info
    for key in ("ac", "slope", "specific", "pl_a", "pl_b"):
        vals = np.array([r[key] for r in results], float)
        vals = vals[np.isfinite(vals)]
        setattr(agg, f"att_blk_mean_{key}", float(np.mean(vals)) if vals.size else np.nan)
        setattr(agg, f"att_blk_median_{key}", float(np.median(vals)) if vals.size else np.nan)
