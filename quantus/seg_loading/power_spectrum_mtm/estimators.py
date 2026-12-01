"""Power spectrum estimators for the window grid (grid_power_spectra): one per-line contract for all of them.

Every estimator takes the samples of one grid row, data (n_samples, n_lines), and returns the one-sided power
spectrum of each line, (nfft // 2 + 1, n_lines), on mtm_freq_axis(fs_mhz, nfft), with the same preprocessing
and scaling as the multitaper (PowerSpectrumMTF): each line linearly detrended and its mean removed, unit-energy
tapers, |FFT|^2, bins 1 .. nfft/2 - 1 doubled, no fs factor. So the spectra of every method are on the same
scale (a white noise of variance s^2 gives about 2 s^2 in every bin) and the band logic and the analysis treat
them alike.

  multitaper    Thomson adaptive multitaper, K = floor(2 NW - 1) DPSS tapers.
  hann          periodogram with one Hann taper over the window (what QuantUS's analysis used).
  welch         Welch: Hann-tapered segments of half the window, 50% overlap, averaged (lower variance,
                coarser resolution).
  rectangular   periodogram without a taper (finest resolution, most leakage).

resolution_mhz: the half-width of the spectral smoothing / main lobe, used as the band-edge guard (the role of
the multitaper's W): multitaper NW/T, hann 2/T, welch 2/T_segment, rectangular 1/T (T = window duration).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.signal import detrend
from scipy.signal.windows import hann

from .multitaper import dpss_tapers, power_spectrum_mtf

METHODS = ("multitaper", "hann", "welch", "rectangular")
METHOD_LABELS = {"multitaper": "Multitaper (adaptive)", "hann": "Hann periodogram", "welch": "Welch",
                 "rectangular": "Rectangular periodogram"}


def _prepare(data: np.ndarray) -> np.ndarray:
    x = np.asarray(data, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    x = detrend(x, axis=0, type="linear")
    return x - x.mean(axis=0, keepdims=True)


def _one_sided(s: np.ndarray, nfft: int) -> np.ndarray:
    out = s.copy()
    out[1:-1 if nfft % 2 == 0 else None] *= 2
    return out


def _tapered_periodogram(x: np.ndarray, taper: np.ndarray, nfft: int) -> np.ndarray:
    """|FFT(w x)|^2 of every column with a unit-energy taper w, bins 0 .. nfft/2."""
    w = taper / np.sqrt(np.sum(taper ** 2))
    return np.abs(np.fft.rfft(w[:, None] * x, nfft, axis=0)) ** 2


@dataclass(frozen=True)
class SpectrumEstimator:
    """A per-line spectrum estimator for windows of n samples (picklable: used in worker processes)."""
    method: str = "multitaper"
    n: int = 0                       # window samples
    nw: float = 3.0                  # multitaper time-bandwidth product

    def __post_init__(self):
        if self.method not in METHODS:
            raise ValueError(f"Unknown spectrum method '{self.method}' (one of {', '.join(METHODS)})")

    @property
    def label(self) -> str:
        return METHOD_LABELS[self.method]

    @property
    def segment(self) -> int:
        """Welch segment length (samples): half the window."""
        return max(8, self.n // 2)

    def resolution_mhz(self, fs_mhz: float) -> float:
        t_us = self.n / fs_mhz
        if self.method == "multitaper":
            return self.nw / t_us
        if self.method == "welch":
            return 2.0 / (self.segment / fs_mhz)
        return (2.0 if self.method == "hann" else 1.0) / t_us

    def describe(self, fs_mhz: float) -> str:
        res = self.resolution_mhz(fs_mhz)
        if self.method == "multitaper":
            from .multitaper import n_tapers
            return f"{self.label}: NW {self.nw:g}, K = {n_tapers(self.nw)} tapers, W = {res:.2f} MHz"
        if self.method == "welch":
            n_seg = 1 + max(0, (self.n - self.segment) // (self.segment // 2))
            return (f"{self.label}: {n_seg} Hann segments of {self.segment} samples (50% overlap), "
                    f"resolution {res:.2f} MHz")
        return f"{self.label} over {self.n} samples, resolution {res:.2f} MHz"

    def __call__(self, data: np.ndarray, fs_mhz: float, nfft: int = 1024) -> np.ndarray:
        """(nfft // 2 + 1, n_lines) one-sided spectra of the columns of data (n_samples, n_lines)."""
        x = np.asarray(data, dtype=float)
        if x.ndim == 1:
            x = x[:, None]
        n = x.shape[0]
        if n > nfft:
            raise ValueError(f"Window of {n} samples is longer than nfft = {nfft}: the FFT would drop samples")
        if self.method == "multitaper":
            return power_spectrum_mtf(x, _mtm_tapers(n, self.nw), fs_mhz, nfft)
        x = _prepare(x)
        if self.method == "rectangular":
            s = _tapered_periodogram(x, np.ones(n), nfft)
        elif self.method == "hann":
            s = _tapered_periodogram(x, hann(n, sym=True), nfft)
        else:                                            # welch: Hann segments, 50% overlap
            seg = min(self.segment, n)
            step = max(1, seg // 2)
            starts = range(0, n - seg + 1, step)
            w = hann(seg, sym=True)
            s = np.mean([_tapered_periodogram(x[a:a + seg], w, nfft) for a in starts], axis=0)
        return _one_sided(s, nfft)


_TAPER_CACHE: dict = {}


def _mtm_tapers(n: int, nw: float):
    key = (int(n), float(nw))
    if key not in _TAPER_CACHE:
        _TAPER_CACHE[key] = dpss_tapers(int(n), float(nw))
    return _TAPER_CACHE[key]


def make_estimator(method: Optional[str], n: int, nw: float = 3.0) -> SpectrumEstimator:
    return SpectrumEstimator(method=method or "multitaper", n=int(n), nw=float(nw))
