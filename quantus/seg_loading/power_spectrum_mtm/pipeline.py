"""Power spectral estimation over an accepted ROI:

  1. correlation lengths of the reference phantom inside the ROI (its A-lines and depth range)
     -> final axial / lateral window (mm)
  2. NW from the ROI's power check band and that window (determine_spectral_parameters)
  3. window grid: centres from the ROI depth range rounded outward to 0.1 mm and the ROI's lines,
     minimum overlap 0.92 axial, 0.85 lateral
  4. multitaper spectra of every window: mean over the reference frames, and each sample frame
  5. band in every window, shared by sample and reference, over the ROI (roi_bandwidth); with
     several sample frames, the band shared by every frame (combine_frame_bandwidths)

Windows are centred from the ROI's first to last line / depth, so edge windows reach half a
window outside the ROI. Every grid window is evaluated.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

import dataclasses

import numpy as np

from ..correlation_length.correlation import (
    CorrelationLengths, _frames_from_image, correlation_lengths, positions_from_image, _apply_preset,
)
from .acquisition import trim_to_common_depth
from .bandwidth import (
    ROIBandwidth, bandwidth_from_bands, bw_options, combine_frame_bandwidths, window_bands,
)
from .multitaper import (
    SpectrumGrid, define_power_spectrum_locations, dpss_tapers, grid_power_spectra, mtm_freq_axis,
)
from .parameters import KAPPA, SpectralParameters, determine_spectral_parameters
from .estimators import make_estimator

MIN_OVERLAP_AX = 0.92
MIN_OVERLAP_LAT = 0.85


@dataclass
class PowerSpectralEstimate:
    correlation: CorrelationLengths
    ax_window_mm: float
    lat_window_mm: float
    parameters: SpectralParameters
    grid: SpectrumGrid
    start_ax_mm: float
    end_ax_mm: float
    lines: tuple                         # ROI A-lines (0-based, inclusive) = window-centre lines
    freq: np.ndarray
    reference_spectra: np.ndarray        # (n_ax, n_lat, n_freq), mean over the reference frames
    sample_spectra: np.ndarray
    bandwidth: ROIBandwidth
    depths_mm: np.ndarray                # (n_ax,) window-centre depth on the centre line
    timings_s: dict = field(default_factory=dict)
    frames: tuple = (0,)                 # sample cine frames (sample_spectra = their mean, for display)
    frame_bandwidths: list = field(default_factory=list)   # ROIBandwidth of each sample frame
    frame_masks: list = field(default_factory=list)        # (n_ax, n_lat) windows of each frame
    # each frame's spectra in its own windows, dB, float16 (display only; bands use full precision)
    frame_spectra_db: list = field(default_factory=list)
    # what add_frames needs to compute more frames on the same grid against the same reference
    context: dict = field(default_factory=dict, repr=False)
    method: str = "multitaper"           # spectrum estimator (estimators.METHODS)

    def frame_spectrum(self, k: int, i: int, j: int) -> Optional[np.ndarray]:
        """Linear sample spectrum of window (i, j) in the k-th frame, None if the frame has no
        window there."""
        m = self.frame_masks[k]
        if not m[i, j]:
            return None
        row = int(np.count_nonzero(m.ravel()[:i * m.shape[1] + j]))   # index among the masked windows
        return 10 ** (self.frame_spectra_db[k][row].astype(float) / 10)

    def summary(self) -> str:
        g = self.grid
        return "\n".join([
            "ROI " + self.correlation.describe_window(),
            self.parameters.describe(),
            f"Grid: depths {self.start_ax_mm:.1f} - {self.end_ax_mm:.1f} mm, lines {self.lines[0]}-{self.lines[1]}: "
            f"{g.shape[0]} x {g.shape[1]} windows of {int(g.ax_lengths[0])} samples x "
            f"{int(g.lat_widths.min())}-{int(g.lat_widths.max())} lines (overlap ax {g.ax_overlap.min():.2f}, "
            f"lat {g.lat_overlap.min():.2f})",
            self.bandwidth.describe(),
        ])


def power_spectral_estimation(rf_reference: np.ndarray, rf_sample: np.ndarray, axial_mm: np.ndarray,
                              lateral_mm: np.ndarray, fs_mhz: float, roi_lines: Sequence[int],
                              roi_depth_range_mm: Sequence[float], roi_band_mhz: Sequence[float],
                              correlation_kwargs: Optional[dict] = None, kappa: float = KAPPA,
                              avoid_freq: Sequence[float] = (), min_overlap_ax: float = MIN_OVERLAP_AX,
                              min_overlap_lat: float = MIN_OVERLAP_LAT, nfft: int = 1024,
                              verbose: bool = False, progress=None,
                              center_freq_mhz: Optional[float] = None,
                              sample_frame_ids: Optional[Sequence[int]] = None,
                              n_workers: int = 1,
                              sample_roi_ranges: Optional[Sequence] = None,
                              method: str = "multitaper",
                              bandpass: Optional[dict] = None) -> PowerSpectralEstimate:
    """Steps 1-5 above on arrays. rf_reference: (n_frames, samples, lines); rf_sample: one frame
    (samples, lines) or several (n_frames, samples, lines): each sample frame gets its own spectra
    and bands against the mean reference, and the result's bandwidth is the band shared by every
    frame (combine_frame_bandwidths; per frame in frame_bandwidths). sample_frame_ids: cine frame
    numbers of the sample frames (for reporting). n_workers > 1: frames in worker processes.
    sample_roi_ranges: per sample frame ((r1, r2), (l1, l2)) RF rows / lines of that frame's own
    ROI (Automatic ROI). roi_lines / roi_depth_range_mm must then cover all of them: the grid and
    reference spectra are over that union, and each frame uses only the windows centred in its
    own ROI (frame_window_mask). method: the spectrum estimator (estimators.METHODS: multitaper, hann,
    welch, rectangular); every method uses the same grid, and its resolution is the band-edge guard.
    roi_lines: (first, last) A-lines, 0-based inclusive. roi_depth_range_mm:
    ROI top / bottom on the centre line. roi_band_mhz: the ROI's first-pass band (fLow, fHigh).
    correlation_kwargs: correlation_lengths settings (window_length_mm, window_width_mm,
    threshold, ...; preset values via _apply_preset). progress: optional callable(fraction 0-1,
    message), e.g. for a GUI progress bar. bandpass: the RF was band-pass filtered with this
    RfBandpass.as_dict() (image_loading.rf_bandpass): band edges correct for its response and stay inside it."""
    def report(frac, msg):
        if progress is not None:
            progress(float(frac), msg)

    t = {}
    report(0.0, "Correlation lengths inside the ROI")
    t0 = time.time()
    rf_ref = np.asarray(rf_reference, dtype=float)
    if rf_ref.ndim == 2:
        rf_ref = rf_ref[None]
    l1, l2 = (int(v) for v in roi_lines)
    d0, d1 = sorted(float(v) for v in roi_depth_range_mm)

    ckw = dict(correlation_kwargs or {})
    ckw.pop("lateral_fraction", None)
    ckw.pop("depth_range_mm", None)
    corr = correlation_lengths(rf_ref, axial_mm, lateral_mm, depth_range_mm=(d0, d1), line_range=(l1, l2), **ckw)
    w = corr.recommended_window()
    ax_mm, lat_mm = w["ax_window_mm"], w["lat_window_mm"]
    if not (np.isfinite(ax_mm) and np.isfinite(lat_mm)):
        raise ValueError("No correlation-length window inside the ROI (ROI smaller than the measurement "
                         "window, or the correlation never drops below the threshold).")
    t["correlation"] = time.time() - t0

    params = determine_spectral_parameters(roi_band_mhz, ax_mm, axial_mm, fs_mhz, kappa=kappa,
                                           avoid_freq=avoid_freq)
    if verbose:
        print(corr.describe_window())
        print(params.describe())

    start_ax = float(np.floor(d0 * 10 + 1e-9) / 10)
    end_ax = float(np.ceil(d1 * 10 - 1e-9) / 10)
    grid = define_power_spectrum_locations(axial_mm, lateral_mm, start_ax, end_ax, l1 + 1, l2 + 1, ax_mm, lat_mm,
                                           params.nw, min_overlap_ax=min_overlap_ax, min_overlap_lat=min_overlap_lat,
                                           verbose=verbose)
    # NW is chosen for N = round(L/dz) made odd (determine_spectral_parameters), the grid
    # windows are round(L/dz) + 1 samples (define_power_spectrum_locations); they differ by
    # one sample when round(L/dz) is odd, which changes W by < 1% and NW (0.5 steps) rarely.
    if verbose and int(grid.ax_lengths[0]) != params.n:
        print(f"  note: grid windows are {int(grid.ax_lengths[0])} samples, NW chosen for N = {params.n}")

    # spectra take nearly all the time: one share per frame (reference frames, then sample frames)
    rf_smp = np.asarray(rf_sample, dtype=float)
    if rf_smp.ndim == 2:
        rf_smp = rf_smp[None]
    n_ref, n_smp = rf_ref.shape[0], rf_smp.shape[0]
    ids = tuple(int(v) for v in (sample_frame_ids if sample_frame_ids is not None else range(n_smp)))
    if len(ids) != n_smp:
        raise ValueError(f"{len(ids)} sample frame ids for {n_smp} sample frames")
    masks = [None] * n_smp
    if sample_roi_ranges is not None:
        if len(sample_roi_ranges) != n_smp:
            raise ValueError(f"{len(sample_roi_ranges)} frame ROIs for {n_smp} sample frames")
        masks = [None if r is None else _range_mask(grid, r) for r in sample_roi_ranges]
        empty = [ids[k] + 1 for k, m in enumerate(masks) if m is not None and not m.any()]
        if empty:
            raise ValueError(f"No windows inside the ROI of frame(s) {empty} (ROI smaller than one window step)")
    share = 0.97 / (n_ref + n_smp)
    n_win = int(np.max(grid.ax_lengths))
    if n_win > nfft:   # fft(x, nfft) would cut the window to its first nfft samples (high fs, e.g. Vevo F2)
        nfft = 1 << (n_win - 1).bit_length()
        if verbose:
            print(f"  note: windows are {n_win} samples, longer than the FFT: nfft raised to {nfft}")
    tapers = make_estimator(method, int(grid.ax_lengths[0]), grid.nw)        # any method, same contract
    if tapers.method != "multitaper":           # NW is the multitaper's; the guard is this method's resolution
        params = dataclasses.replace(params, w_mhz=tapers.resolution_mhz(fs_mhz), note="", warning="")
    freq = mtm_freq_axis(fs_mhz, nfft)
    opts = bw_options(params.avoid_freq, params.w_mhz, center_freq_mhz,
                      None if bandpass is None else {**bandpass, "fs_mhz": fs_mhz})
    win = f"{grid.shape[0]} x {grid.shape[1]} windows"

    t0 = time.time()
    ref_sum = np.zeros((*grid.shape, nfft // 2 + 1))
    for k, ps in _frame_spectra(rf_ref, grid, fs_mhz, nfft, tapers, n_workers, lambda done, sub: report(
            0.02 + share * (done + sub), f"Reference spectra ({win}, frame {min(done + 1, n_ref)} of {n_ref})")):
        ref_sum += ps
    ref_ps = ref_sum / n_ref
    t["reference_spectra"] = time.time() - t0

    # reference band edges once (the same reference for every frame), over every window any frame uses
    t0 = time.time()
    covered = np.zeros(grid.shape, bool)
    for m in masks:
        covered |= True if m is None else m
    ref_bands = window_bands(ref_ps, freq, covered, **opts)
    t["reference_bands"] = time.time() - t0

    # sample frames: spectra and band edges in the workers; each returns only its own windows
    t0 = time.time()
    smp_sum = np.zeros_like(ref_ps)
    smp_count = np.zeros(grid.shape)
    frame_bws = [None] * n_smp
    frame_db = [None] * n_smp
    label = "Sample spectra" if n_smp == 1 else "Sample spectra ({} of %d frames)" % n_smp
    for k, (ps_in, s_bands) in _frame_spectra(rf_smp, grid, fs_mhz, nfft, tapers, n_workers, lambda done, sub: report(
            0.02 + share * (n_ref + done + sub), label.format(min(done + 1, n_smp))), masks=masks, band_opts=opts):
        m = np.ones(grid.shape, bool) if masks[k] is None else masks[k]
        smp_sum[m] += ps_in
        smp_count += m
        frame_bws[k] = bandwidth_from_bands(s_bands, ref_bands, m, **opts)
        frame_db[k] = _to_db16(ps_in)
    with np.errstate(invalid="ignore", divide="ignore"):
        smp_ps = smp_sum / smp_count[..., None]           # mean over the frames covering each window
    t["sample_spectra_and_bands"] = time.time() - t0

    report(0.99, "Band shared by every frame" if n_smp > 1 else "Bandwidth in every window")
    t0 = time.time()
    bw = combine_frame_bandwidths(frame_bws)
    t["bandwidth"] = time.time() - t0
    return PowerSpectralEstimate(
        correlation=corr, ax_window_mm=ax_mm, lat_window_mm=lat_mm, parameters=params, grid=grid,
        start_ax_mm=start_ax, end_ax_mm=end_ax, lines=(l1, l2), freq=freq, reference_spectra=ref_ps,
        sample_spectra=smp_ps, bandwidth=bw, depths_mm=grid.depths_mm(np.asarray(axial_mm, float)), timings_s=t,
        frames=ids, frame_bandwidths=frame_bws,
        frame_masks=[np.ones(grid.shape, bool) if m is None else m for m in masks], frame_spectra_db=frame_db,
        context=dict(fs_mhz=fs_mhz, nfft=nfft, band_opts=opts, ref_bands=ref_bands, ref_covered=covered,
                     n_samples=rf_ref.shape[1], n_workers=n_workers, estimator=tapers),
        method=tapers.method)


def _to_db16(ps: np.ndarray) -> np.ndarray:
    return (10 * np.log10(np.maximum(np.asarray(ps, float), 1e-30))).astype(np.float16)


def recombine_frames(est: PowerSpectralEstimate, keep: Sequence[int]):
    """(bandwidth, mean sample spectra) over the kept frames (indices into est.frames), from the
    stored per-frame bands and spectra: no recomputation. The mean spectra are for display."""
    keep = [int(k) for k in keep]
    if not keep:
        raise ValueError("No frames kept")
    bw = combine_frame_bandwidths([est.frame_bandwidths[k] for k in keep])
    total = np.zeros_like(est.reference_spectra)
    count = np.zeros(est.grid.shape)
    for k in keep:
        m = est.frame_masks[k]
        total[m] += 10 ** (est.frame_spectra_db[k].astype(float) / 10)
        count += m
    with np.errstate(invalid="ignore", divide="ignore"):
        return bw, total / count[..., None]


def add_frames(est: PowerSpectralEstimate, rf_frames: np.ndarray, frame_ids: Sequence[int],
               roi_ranges: Optional[Sequence] = None, n_workers: Optional[int] = None, progress=None):
    """A copy of est with more sample frames, computed on the same grid with the same tapers and
    against the same reference (nothing else is recomputed). rf_frames: (n, samples, lines), cut
    to the estimate's samples if longer (trimmed estimates). roi_ranges: per new frame
    ((r1, r2), (l1, l2)) of its own ROI (Automatic ROI), else every window. est.bandwidth is the
    band shared by ALL its frames afterwards (recombine_frames for a subset)."""
    import dataclasses
    ctx = est.context
    if not ctx:
        raise ValueError("This estimate cannot be extended (computed without frame context)")
    rf = np.asarray(rf_frames, dtype=float)
    if rf.ndim == 2:
        rf = rf[None]
    rf = rf[:, :ctx["n_samples"], :]
    ids = [int(f) for f in frame_ids]
    grid, opts = est.grid, ctx["band_opts"]
    masks = [_range_mask(grid, r) for r in roi_ranges] if roi_ranges is not None else [None] * len(ids)
    full = [np.ones(grid.shape, bool) if m is None else m for m in masks]
    empty = [ids[k] + 1 for k, m in enumerate(full) if not m.any()]
    if empty:
        raise ValueError(f"No windows of the grid inside the ROI of frame(s) {empty}")
    # reference bands for windows no earlier frame covered
    covered = ctx["ref_covered"].copy()
    ref_bands = tuple(np.array(a, copy=True) for a in ctx["ref_bands"])
    new = np.logical_or.reduce(full) & ~covered
    if new.any():
        add = window_bands(est.reference_spectra, est.freq, new, **opts)
        for dst, src in zip(ref_bands, add):
            dst[new] = src[new]
        covered |= new
    tapers = ctx.get("estimator") or dpss_tapers(int(grid.ax_lengths[0]), grid.nw)   # the same method
    workers = ctx.get("n_workers", 1) if n_workers is None else n_workers
    bws, dbs = list(est.frame_bandwidths), list(est.frame_spectra_db)
    # earlier frames' bands keep their reference values (identical where they were defined)
    for k, (ps_in, s_bands) in _frame_spectra(rf, grid, ctx["fs_mhz"], ctx["nfft"], tapers, workers,
                                              lambda done, sub: progress and progress(
                                                  (done + sub) / len(ids), f"Sample spectra ({min(done + 1, len(ids))} "
                                                  f"of {len(ids)} new frames)"), masks=masks, band_opts=opts):
        bws.append((k, bandwidth_from_bands(s_bands, ref_bands, full[k], **opts)))
        dbs.append((k, _to_db16(ps_in)))
    # frames finish in any order: put the new ones back in the order given
    new_bws = [b for _, b in sorted((x for x in bws[len(est.frame_bandwidths):]), key=lambda t: t[0])]
    new_dbs = [d for _, d in sorted((x for x in dbs[len(est.frame_spectra_db):]), key=lambda t: t[0])]
    frames = list(est.frames) + ids
    fbs = list(est.frame_bandwidths) + new_bws
    fms = list(est.frame_masks) + full
    fdb = list(est.frame_spectra_db) + new_dbs
    order = sorted(range(len(frames)), key=lambda k: frames[k])          # keep the frames in cine order
    out = dataclasses.replace(
        est, frames=tuple(frames[k] for k in order), frame_bandwidths=[fbs[k] for k in order],
        frame_masks=[fms[k] for k in order], frame_spectra_db=[fdb[k] for k in order],
        context=dict(ctx, ref_bands=ref_bands, ref_covered=covered))
    out.bandwidth, out.sample_spectra = recombine_frames(out, range(len(out.frames)))
    return out


def rf_mask_window_mask(grid: SpectrumGrid, rf_mask: np.ndarray) -> np.ndarray:
    """(n_ax, n_lat) windows lying entirely inside an RF-grid mask (samples x lines): a drawn ROI's windows."""
    m = np.asarray(rf_mask, bool)
    integ = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.int64)
    integ[1:, 1:] = m.cumsum(0).cumsum(1)
    r0 = np.clip(np.broadcast_to(np.asarray(grid.start_ax), grid.shape), 0, m.shape[0]).astype(int)
    r1 = np.clip(np.broadcast_to(np.asarray(grid.end_ax), grid.shape) + 1, 0, m.shape[0]).astype(int)
    c0 = np.clip(np.asarray(grid.start_lat), 0, m.shape[1]).astype(int)
    c1 = np.clip(np.asarray(grid.end_lat) + 1, 0, m.shape[1]).astype(int)
    total = integ[r1, c1] - integ[r0, c1] - integ[r1, c0] + integ[r0, c0]
    area = (r1 - r0) * (c1 - c0)
    return (area > 0) & (total == area)


def inside_window_mask(grid: SpectrumGrid, rows: Sequence[int], lines: Sequence[int]) -> np.ndarray:
    """(n_ax, n_lat) windows lying entirely inside RF rows r1..r2 x lines l1..l2 (a fan / rectangle ROI)."""
    r1, r2 = sorted(int(v) for v in rows)
    l1, l2 = sorted(int(v) for v in lines)
    start_ax = np.broadcast_to(np.asarray(grid.start_ax), grid.shape)
    end_ax = np.broadcast_to(np.asarray(grid.end_ax), grid.shape)
    return ((start_ax >= r1) & (end_ax <= r2) & (np.asarray(grid.start_lat) >= l1)
            & (np.asarray(grid.end_lat) <= l2))


def _range_mask(grid: SpectrumGrid, r) -> np.ndarray:
    """A frame's windows: r is ((r1, r2), (l1, l2)) (window centres in that range), ("inside", rows, lines)
    (windows entirely inside them) or an RF-grid mask (a drawn ROI: windows entirely inside it)."""
    if isinstance(r, np.ndarray):
        return rf_mask_window_mask(grid, r)
    if isinstance(r, tuple) and len(r) == 3 and r[0] == "inside":
        return inside_window_mask(grid, r[1], r[2])
    return frame_window_mask(grid, *r)


def frame_window_mask(grid: SpectrumGrid, rows: Sequence[int], lines: Sequence[int]) -> np.ndarray:
    """(n_ax, n_lat) windows whose centre sample / line lies in rows r1..r2 and lines l1..l2."""
    r1, r2 = sorted(int(v) for v in rows)
    l1, l2 = sorted(int(v) for v in lines)
    return ((grid.position_row >= r1) & (grid.position_row <= r2)
            & (grid.position_col >= l1) & (grid.position_col <= l2))


def _one_frame(frame, grid, fs_mhz, nfft, tapers, mask=None, band_opts=None, progress=None):
    """Spectra of one frame (module level, so worker processes can run it). band_opts None: the
    full (n_ax, n_lat, n_freq) spectra (reference frames). Otherwise (sample frames): the spectra of
    the masked windows only, float32 (they are only averaged for display), and the band edges of
    those windows (window_bands with band_opts), so little has to be sent back."""
    ps = grid_power_spectra(frame, grid, fs_mhz, nfft, tapers=tapers, mask=mask, progress=progress)
    if band_opts is None:
        return ps
    m = np.ones(grid.shape, bool) if mask is None else mask
    bands = window_bands(ps, mtm_freq_axis(fs_mhz, nfft), m, **band_opts)
    return ps[m].astype(np.float32), bands


def _one_frame_reporting(q, k, frame, grid, fs_mhz, nfft, tapers, mask=None, band_opts=None):
    """_one_frame in a worker process, sending (k, fraction done) to the queue q about every 2 %."""
    last = [-1.0]

    def report(i, m):
        f = i / m if m else 1.0
        if f - last[0] >= 0.02 or i >= m:
            last[0] = f
            try:
                q.put((k, f))
            except Exception:                          # progress is optional: never fail the frame for it
                pass

    return _one_frame(frame, grid, fs_mhz, nfft, tapers, mask, band_opts, progress=report)


def _frame_spectra(rf_frames, grid, fs_mhz, nfft, tapers, n_workers, progress, masks=None, band_opts=None):
    """Yield (frame index, _one_frame result) for every frame of rf_frames (n_frames, samples,
    lines). n_workers > 1 and more than one frame: frames run in worker processes and are yielded
    as they finish; otherwise in this process. progress(frames_done, fraction_of_current_frame)."""
    n = rf_frames.shape[0]
    masks = list(masks) if masks is not None else [None] * n
    if n_workers and n_workers > 1 and n > 1:
        from concurrent.futures import ProcessPoolExecutor
        try:
            pool = ProcessPoolExecutor(max_workers=min(int(n_workers), n))
        except (OSError, RuntimeError) as e:   # e.g. no process spawning here: fall back to one process
            import logging
            logging.getLogger(__name__).warning("Multitaper worker processes failed (%s); running in one process", e)
        else:
            import multiprocessing
            import queue as queue_mod
            from concurrent.futures import FIRST_COMPLETED, wait
            with pool, multiprocessing.Manager() as manager:
                # each worker sends its own frame's progress (frame, fraction) through a shared queue, so the
                # bar moves while the frames run side by side (they tend to finish together)
                q = manager.Queue()
                futs = {pool.submit(_one_frame_reporting, q, k, rf_frames[k], grid, fs_mhz, nfft, tapers, masks[k],
                                    band_opts): k for k in range(n)}
                fracs = [0.0] * n
                progress(0, 0.0)
                pending = set(futs)
                while pending:
                    finished, pending = wait(pending, timeout=0.25, return_when=FIRST_COMPLETED)
                    while True:
                        try:
                            k, f = q.get_nowait()
                        except (queue_mod.Empty, EOFError, OSError):
                            break
                        fracs[k] = max(fracs[k], min(float(f), 0.999))
                    for fut in finished:
                        k = futs[fut]
                        fracs[k] = 1.0
                        yield k, fut.result()
                    total = sum(fracs)                 # frames done + the running frames' fractions
                    progress(int(total), total - int(total))
            return
    for k in range(n):
        yield k, _one_frame(rf_frames[k], grid, fs_mhz, nfft, tapers, masks[k], band_opts,
                            progress=lambda i, m, k=k: progress(k, i / m))


def power_spectral_estimation_from_image(image, roi, roi_band_mhz: Optional[Sequence[float]] = None,
                                         preset: Optional[str] = None, correlation_kwargs: Optional[dict] = None,
                                         sample_frame: int = 0, use_image_sampling_frequency: bool = True,
                                         trim_to_common: bool = False, sample_frames: Optional[Sequence[int]] = None,
                                         frame_rois: Optional[dict] = None, full_windows: bool = True,
                                         **kwargs) -> PowerSpectralEstimate:
    """power_spectral_estimation on a loaded QuantUS UltrasoundRfImage and a first-pass SectorROI
    (correlation_length.roi). roi_band_mhz defaults to the ROI's first-pass band (roi.band).
    preset: PROBE_PRESETS name for the correlation measurement window and threshold.
    trim_to_common: if sample and reference RF have different numbers of samples, cut both to the
    shorter (acquisition.trim_to_common_depth; check acquisition.compare_acquisitions first).
    sample_frames: cine frames (0-based) to use, each checked on its own and the band kept that
    works in every one of them (default: [sample_frame]).
    frame_rois: {frame: SectorROI} per-frame ROIs (Automatic ROI); `roi` is then the grid extent
    and should cover them all (union_roi). Frames without an entry use `roi`.
    full_windows: each frame uses only the grid windows lying entirely inside its ROI (default); False: the
    windows centred inside it (the edge windows then reach about half a window outside)."""
    if roi_band_mhz is None:
        if roi.band is None:
            raise ValueError("The ROI has no first-pass band; pass roi_band_mhz")
        roi_band_mhz = (roi.band.f_low_roi, roi.band.f_high_roi)
    ref = _frames_from_image(image, "phantom", None)
    frames = [int(f) for f in (sample_frames if sample_frames else [sample_frame])]
    smp = _frames_from_image(image, "scan", frames)          # (n_frames, samples, lines)
    if smp.shape[1:] != ref.shape[1:]:
        if not trim_to_common:
            raise ValueError(f"Sample {smp.shape[1:]} and reference {ref.shape[1:]} RF sizes differ "
                             "(samples x lines); trim them to the shared depth to continue.")
        ref, smp = trim_to_common_depth(ref, smp)
        if max(roi.rows) >= smp.shape[1] or any(max(r.rows) >= smp.shape[1] for r in (frame_rois or {}).values()):
            raise ValueError(f"The ROI reaches RF sample {max(roi.rows)}, below the shared depth "
                             f"({smp.shape[1]} samples); move it up.")
    axial, lateral = positions_from_image(image, ref.shape[1], ref.shape[2])
    fs = getattr(image, "sampling_frequency", None)
    if use_image_sampling_frequency and fs:
        fs_mhz = float(fs) / 1e6
    else:
        dz = float(axial[2, axial.shape[1] // 2] - axial[1, axial.shape[1] // 2])
        fs_mhz = 1540.0 / (2 * dz * 1e-3) / 1e6
    ckw = _apply_preset(preset, dict(correlation_kwargs or {}))
    ranges = _frame_ranges(roi, frame_rois, frames, full_windows)
    from ..correlation_length.first_pass import probe_center_frequency_mhz
    kwargs.setdefault("center_freq_mhz", probe_center_frequency_mhz(image))
    bandpass = getattr(image, "rf_bandpass", None)          # RF band-pass filtered (image_loading.rf_bandpass)
    if bandpass is not None:
        kwargs.setdefault("bandpass", bandpass.as_dict())
    return power_spectral_estimation(ref, smp, axial, lateral, fs_mhz, roi.lines, roi.depth_range_mm,
                                     roi_band_mhz, correlation_kwargs=ckw, sample_frame_ids=frames,
                                     sample_roi_ranges=ranges, **kwargs)


def union_roi(axial_mm: np.ndarray, lateral_mm: np.ndarray, rois):
    """One SectorROI over the RF rows / lines of all `rois` (grid extent for per-frame ROIs)."""
    from ..correlation_length.roi import sector_roi_from_rows_lines
    rois = list(rois)
    rows = (min(min(r.rows) for r in rois), max(max(r.rows) for r in rois))
    lines = (min(min(r.lines) for r in rois), max(max(r.lines) for r in rois))
    return sector_roi_from_rows_lines(axial_mm, lateral_mm, rows, lines)


def _frame_ranges(roi, frame_rois: Optional[dict], frames: Sequence[int], full_windows: bool = False):
    """Per frame ((r1, r2), (l1, l2)) of its own ROI for frame_window_mask, or None (one ROI). A
    frame ROI edge on the grid extent's (roi's) edge does not limit that side: the grid's depth
    range is rounded outward (0.1 mm), so its edge windows are centred just outside the ROI, and
    they belong to the frame as they would to a single ROI."""
    def drawn(r):
        return getattr(r, "rf_mask", None) is not None

    if full_windows:                                  # every frame: the windows entirely inside its own ROI
        own = [(frame_rois or {}).get(f, roi) for f in frames]
        return [r.rf_mask if drawn(r) else ("inside", tuple(r.rows), tuple(r.lines)) for r in own]
    if not frame_rois:                                # one ROI: a drawn one limits every frame to its windows
        return [roi.rf_mask for _f in frames] if drawn(roi) else None
    big = 10 ** 9

    def open_edges(r):
        if drawn(r):                                  # a drawn ROI: the windows entirely inside it
            return r.rf_mask
        (r1, r2), (l1, l2) = r.rows, r.lines
        return ((-big if r1 <= min(roi.rows) else r1, big if r2 >= max(roi.rows) else r2),
                (-big if l1 <= min(roi.lines) else l1, big if l2 >= max(roi.lines) else l2))
    return [open_edges(r) for r in (frame_rois.get(f, roi) for f in frames)]


def add_frames_from_image(est: PowerSpectralEstimate, image, roi, frames: Sequence[int],
                          frame_rois: Optional[dict] = None, n_workers: Optional[int] = None, progress=None,
                          full_windows: bool = True):
    """add_frames for cine frames of a loaded image: `roi` is the grid extent the estimate was
    computed over, frame_rois the per-frame ROIs (Automatic ROI). A new frame's ROI outside the
    grid extent only contributes the grid windows inside it."""
    frames = [int(f) for f in frames]
    rf = _frames_from_image(image, "scan", frames)
    return add_frames(est, rf, frames, _frame_ranges(roi, frame_rois, frames, full_windows), n_workers=n_workers,
                      progress=progress)
