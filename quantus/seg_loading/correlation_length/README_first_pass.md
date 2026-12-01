# Power check

Where in the image is there enough signal for spectral analysis? **This is a quick power check
only, used to choose the ROI: the spectra used for parameter estimation are computed later with
the final window settings** by `quantus/seg_loading/power_spectrum_mtm` (the power check uses a
simple Hanning-windowed FFT averaged over blocks, not the analysis spectral estimator).

| Step | Python (`first_pass.py`) |
|---|---|
| Spectra at every depth, depth profile and lateral blocks | `calc_first_pass` / `calc_first_pass_from_image` |
| Band edges of one spectrum | `find_bw_edges` |
| Blocks usable in both sample and reference | `intersect_first_pass` |
| Band of a given ROI | `roi_band_check` |

## Pipeline: correlation-length windows -> power check
```python
from quantus.seg_loading.correlation_length import windows_and_first_pass, plot_first_pass
res = windows_and_first_pass(image, preset="C3")   # image = scan_loading_step(...): sample + reference
print(res.summary())
res.ax_window_mm, res.lat_window_mm                # from the reference correlation lengths
res.intersect.usable_both_2d                       # blocks usable in sample AND reference
plot_first_pass(res, image)
```
1. `correlation_lengths_from_image` on the reference phantom gives the recommended window (mm).
2. `calc_first_pass` on the reference (all captures) and the sample uses it as the axial window and
   lateral block width (depth step 0.2 x the axial window by default), with the image's true
   sampling frequency (`use_image_sampling_frequency=False` instead derives it from the axial
   sample spacing with c = 1540 m/s).
3. `intersect_first_pass`: blocks usable in both.

Method: Hanning-windowed (no zero end points, unit energy) spectra at every depth, FFT length =
window length, averaged over frames and over all lines (depth profile) or over lateral blocks of
a fixed number of lines with half overlap (2-D map). Band edges = noise floor + 10 dB, walking
out from the peak and stopping at notches; noise floor = mean power of the flat high-side
plateau. Usable = a band exists and peak >= noise floor + 15 dB. Indices are 0-based
(`block_centre`, `block_start`, `rows`).

## Signal up to Nyquist: stop
The noise floor comes from the flat out-of-band region above the signal. If the signal band runs
up to Nyquist there is none, and the noise floor falls back to the minimum of the spectrum, which
jumps from depth to depth (Clarius L15, fs 20 MHz: noise floor 21.7 -> 46.5 dB between 18.7 and
21.2 mm, giving depth-banded SNR maps). This is known for L15 with imaging depth past ~25 mm.
`calc_first_pass` checks every depth-profile spectrum: no high-side plateau AND a band running into
the top bin -> `nyquist_limited`. By default it raises `NyquistError` ("do not use this data");
`on_nyquist="warn"` / `"ignore"` instead. On the test data: L15 flagged (reference 25 of 76 depths,
sample 12 of 76); C3 and L20 never.

## Notes
- **Sampling frequency**: deriving fs from the axial spacing stretches the frequency axis when
  the spacing was computed with another sound speed (Clarius test data: 15.03 / 20.02 /
  60.37 MHz instead of 15 / 20 / 60 MHz). `calc_first_pass` derives it by default
  (`sampling_frequency_mhz` overrides it); the pipeline uses the image's true sampling frequency.
- **Odd FFT length**: the last bin (not Nyquist for an odd length) is 3 dB low. No effect by
  default: `find_bw_edges` drops the first and last bins.
- **Block width**: lines per block from the x-difference of neighbouring lines at mid depth (exact
  for linear probes and untilted sectors; slightly short on a tilted sector).
- **Different RF start**: `intersect_first_pass` assumes sample and reference rows start at the
  same depth.
