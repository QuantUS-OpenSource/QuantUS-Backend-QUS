# power_spectrum_mtm — power spectra and analysis band for an ROI

This is the step after the ROI is drawn: the power check (`correlation_length/first_pass.py`) only
guides where to draw it, and the spectra are computed here, over a grid of windows inside the ROI,
for parameter estimation. The QuantUS GUI runs it on the **Measured from the Data** config page,
and the analysis then uses these spectra (`quantus/analysis/paramap/precomputed.py`) instead of
computing them again.

| Step | Python |
|---|---|
| Correlation lengths inside the ROI → final window | `correlation_lengths(..., line_range=, depth_range_mm=)` |
| NW from the window and the ROI band | `determine_spectral_parameters`, `check_mtm_parameters` |
| Window grid over the ROI | `define_power_spectrum_locations` |
| Multitaper spectra (reference mean, sample) | `grid_power_spectra`, `power_spectrum_mtf` |
| Band per window, shared by sample and reference | `roi_bandwidth`, `bw_options` |
| Whole chain | `power_spectral_estimation(_from_image)` |

## Rules

- **Correlation window:** reference phantom, windows every half window across the ROI's A-lines
  (centred on its middle line) and lying entirely inside its depth range; 10× axial / 5× lateral.
- **NW:** band = ROI power check band rounded inward to 0.1 MHz; N = round(L/dz) made odd;
  NW = κ·B·T (κ = 0.2, T = N/fs) to the nearest 0.5, capped if `avoid_freq` would leak into
  [fLow − W, fHigh + W], flagged if < 1.5; K = floor(2NW − 1); W = NW/T.
- **Grid:** window centres from the ROI depth range rounded outward to 0.1 mm and the ROI's
  lines; overlap ≥ 0.92 axial, ≥ 0.85 lateral. Edge windows reach half a window outside the ROI.
  A drawn (non-rectangular) ROI uses only the windows lying entirely inside it.
- **Band:** band edges with guard = W, no automatic notch detection, `avoid_freq` / `search_above`.
  When several lobes clear the threshold (e.g. a spectral null in the middle of the band), the
  lobe whose peak is closest to the probe's centre frequency (rf.yml transmit frequency) is used.
  A window is usable if the sample and reference bands overlap and both are ≥ 5 dB above their
  band level. Strict band = [max shared fLow, min shared fHigh]; 95/5 band = percentiles.

Every grid window is evaluated. The windows are round(L/dz) + 1 samples, so when round(L/dz) is
odd they are one sample longer than the N used to choose NW (W changes by < 1%).

## Spectrum methods (`estimators.py`)

Every method uses the same window grid and the same one-sided, unit-energy scale, so their
spectra and bands compare directly (`method=` in `power_spectral_estimation`, `METHODS`):

- **multitaper** (default): adaptive Thomson multitaper (DPSS tapers), as above.
- **hann**: one Hann-tapered FFT per line, averaged over the window's lines.
- **welch**: Hann segments of half the window (50 % overlap), averaged.
- **rectangular**: no taper.

Each method's frequency resolution is used as the band-edge guard in place of the multitaper W.

## Sample vs reference acquisitions (`acquisition.py`)

`compare_acquisitions` reads both rf.yml files (imaging and focal depth, RF size, centre and
sampling frequency, delay samples, TGC, probe) and flags the differences. When the RF sizes
differ but sample *i* is at the same depth in both (same sampling rate, delay samples and lines),
`trim_to_common_depth` drops the extra samples at the bottom of the deeper one, so both share one
window grid (`trim_to_common=True`). Only the spectra computation is trimmed; the loaded data are
unchanged.

## Cine frames

`sample_frames=[...]` gives each sample frame its own spectra and bands against the mean
reference; the result's band is the one shared by every frame (`combine_frame_bandwidths`, a
window is usable only if it is usable in every frame), with the per-frame bands in
`frame_bandwidths`. With a different ROI on each frame (Automatic ROI), the grid covers the union
of the ROIs and each frame uses only the windows of its own ROI. `recombine_frames` recomputes
the shared band for a subset of the frames instantly, and `add_frames` adds frames on the same
grid against the same reference (identical to computing them all at once).

With `n_workers > 1`, the frames run in worker processes (results identical to one process; the
progress callback reports each worker's progress as it runs). If worker processes cannot start,
everything runs in one process.

## Speed

The multitaper loop only visits the non-negative frequencies. A C3 example (a 6.4 × 6.4 cm ROI,
5 reference frames) takes about 30 s; a cine frame adds a few seconds in parallel.
