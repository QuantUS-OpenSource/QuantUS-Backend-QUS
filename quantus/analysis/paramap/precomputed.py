"""Power spectra computed before the analysis (Measured from the Data: power_spectrum_mtm, any estimator),
used by the analysis instead of computing them again.

The config carries a PrecomputedSpectra (config.precomputed_spectra). The analysis then
  - takes its windows from the estimate's grid (windows of the frame analysed: its own ROI's windows), instead of
    building them from the window sizes / overlaps (generate_seg_windows);
  - fills each window's spectra (compute_power_spectra) from the estimate: the frame's sample spectrum and the
    reference spectrum of that window, in the analysis's units (ps / r_ps = 10 log10 of power, f in Hz,
    nps = ps - r_ps). The single window (whole ROI) gets the mean of the frame's window spectra.
Analyses that need the RF itself (attenuation, whose depth sub-windows are built inside each grid window,
Nakagami, H-scan, ...) still read the RF of the same windows.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

TINY = 1e-12          # spectra floored at this fraction of their maximum before the log (DC is ~0 after detrending)
# analyses that need windows from the config: with any of them selected, the run does not use the precomputed
# spectra (windows from the config, spectra computed in the analysis), since the dense grid would make
# them very slow. attenuation_coef is not one of them: it runs on the grid's windows (the windows of the ROI
# selection / Measured from the Data) and builds its depth sub-windows inside each one, from the RF.
NEEDS_OWN_WINDOWS = {"bsc_transmission_compensation"}


@dataclass
class PrecomputedSpectra:
    estimate: object                    # power_spectrum_mtm.PowerSpectralEstimate
    frames: Sequence[int]               # frames used (positions in the image, as estimate.frames)
    method: str = "multitaper"
    analysis_frame: Optional[int] = None   # set by the analysis: the frame being analysed
    active: bool = True                    # set by the analysis: False when this run computes its own spectra
    _mean_cache: dict = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ frames / windows
    def frame_index(self, frame: Optional[int]) -> Optional[int]:
        """Index of a frame in estimate.frames (None: not one of the estimate's frames)."""
        frames = list(getattr(self.estimate, "frames", ()))
        return frames.index(frame) if frame in frames else None

    def window_mask(self, frame: Optional[int]) -> np.ndarray:
        """(n_ax, n_lat) grid windows of a frame (its own ROI's windows); every window of the frames used if the
        frame is not one of them."""
        est = self.estimate
        k = self.frame_index(frame)
        if k is not None and getattr(est, "frame_masks", None):
            return np.asarray(est.frame_masks[k], bool)
        masks = [np.asarray(est.frame_masks[self.frame_index(f)], bool) for f in self.frames
                 if self.frame_index(f) is not None] if getattr(est, "frame_masks", None) else []
        return np.logical_or.reduce(masks) if masks else np.ones(est.grid.shape, bool)

    def windows(self, frame: Optional[int], n_rows: int):
        """[(i, j, ax_min, ax_max, lat_min, lat_max)] of a frame's grid windows (0-based inclusive), inside an
        image of n_rows samples."""
        g = self.estimate.grid
        m = self.window_mask(frame)
        out = []
        for i, j in zip(*np.nonzero(m)):
            a0, a1 = int(g.start_ax[i, j]), int(g.end_ax[i, j])
            if a1 >= n_rows:
                continue
            out.append((int(i), int(j), a0, a1, int(g.start_lat[i, j]), int(g.end_lat[i, j])))
        return out

    # ------------------------------------------------------------------ spectra in the analysis's units
    def _linear(self, frame: Optional[int], i: int, j: int) -> Optional[np.ndarray]:
        est = self.estimate
        k = self.frame_index(frame)
        if k is not None:
            ps = est.frame_spectrum(k, i, j)
            if ps is not None:
                return np.asarray(ps, float)
        ps = np.asarray(est.sample_spectra[i, j], float)          # mean over the frames covering the window
        return ps if np.all(np.isfinite(ps)) else None

    def _to_analysis_units(self, ps: np.ndarray, rps: np.ndarray, band_hz) -> tuple:
        f = np.asarray(self.estimate.freq, float) * 1e6
        keep = (f >= band_hz[0] - 1e-6) & (f <= band_hz[1] + 1e-6) if band_hz is not None else slice(None)
        floor = TINY * max(float(np.nanmax(ps)), float(np.nanmax(rps)), 1e-300)
        ps_db = 10 * np.log10(np.maximum(ps[keep], floor))         # power -> dB, as compute_power_spectra
        rps_db = 10 * np.log10(np.maximum(rps[keep], floor))
        return f[keep], ps_db, rps_db, ps_db - rps_db

    def window_spectra(self, i: int, j: int, band_hz=None):
        """(f Hz, ps dB, r_ps dB, nps dB) of grid window (i, j) in the frame analysed."""
        ps = self._linear(self.analysis_frame, i, j)
        if ps is None:
            raise ValueError(f"No precomputed sample spectrum for window ({i}, {j}) in this frame")
        rps = np.asarray(self.estimate.reference_spectra[i, j], float)
        return self._to_analysis_units(ps, rps, band_hz)

    def mean_spectra(self, band_hz=None):
        """(f, ps, r_ps, nps) averaged over the frame's windows (linear power, then dB): the whole-ROI window."""
        key = self.analysis_frame
        if key not in self._mean_cache:
            g_mask = self.window_mask(self.analysis_frame)
            ps_list, rps_list = [], []
            for i, j in zip(*np.nonzero(g_mask)):
                ps = self._linear(self.analysis_frame, i, j)
                if ps is not None:
                    ps_list.append(ps)
                    rps_list.append(np.asarray(self.estimate.reference_spectra[i, j], float))
            if not ps_list:
                raise ValueError("No precomputed spectra in this frame's windows")
            self._mean_cache[key] = (np.mean(ps_list, axis=0), np.mean(rps_list, axis=0))
        ps, rps = self._mean_cache[key]
        return self._to_analysis_units(ps, rps, band_hz)

    def describe(self) -> str:
        est = self.estimate
        n_ax, n_lat = est.grid.shape
        return (f"{self.method} spectra on a {n_ax} x {n_lat} window grid, {len(self.frames)} frame"
                f"{'s' if len(self.frames) != 1 else ''}")


def precomputed_of(config) -> Optional[PrecomputedSpectra]:
    pre = getattr(config, "precomputed_spectra", None)
    return pre if isinstance(pre, PrecomputedSpectra) else None
