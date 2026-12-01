# Correlation lengths

Axial and lateral speckle correlation lengths vs. depth, used to choose QUS window sizes
(e.g. ~10 axial correlation lengths per window). Usually run on the **reference phantom**
right after image loading, before the analysis config.

```python
from quantus.entrypoints import scan_loading_step
from quantus.seg_loading.correlation_length import correlation_lengths_from_image, plot_correlation_lengths

image = scan_loading_step("clarius_rf", scan_path, reference_folder)  # every capture in the folder
res = correlation_lengths_from_image(image, source="phantom",
                                     window_length_mm=10, window_width_mm=30,  # measurement window
                                     ax_start_mm=8, ax_end_mm=143, n_ax_locations=68,
                                     threshold=0.5,
                                     ax_window_factor=10, lat_window_factor=5)  # recommended window multipliers
plot_correlation_lengths(res)        # lengths in samples / A-lines, recommended whole-number windows
res.to_table()                       # per depth: samples / A-lines and mm
res.recommended_ax_window_samples, res.recommended_lat_window_lines   # whole numbers, per depth
print(res.describe_window())         # ONE window for the whole checked depth range (largest per-depth value)
res.recommended_window()             # same as a dict
res.lat_window_factor = 4            # factors can be changed afterwards; recommendations recompute
```

## Probe presets and the central region
```python
res = correlation_lengths_from_image(image, preset="C3")                 # PROBE_PRESETS["C3"]
res = correlation_lengths_from_image(image, preset="C3", threshold=0.5)  # explicit kwargs override the preset
```
`PROBE_PRESETS` (in `correlation.py`) holds, per probe, `depth_range_mm` (every measurement
window lies entirely inside it on the centre line: window edges, not centres, so the 5 mm top
keeps the ring-down out of every window; off-centre windows use the same sample rows, i.e. the
same range from the probe face), the measurement window, the threshold (0.2) and
`lateral_fraction` (0.5).
Clarius `rf.yml` does not name the probe, so the preset is chosen by name.

| Preset | Windows inside (mm) | Measurement window (mm) | Threshold | Lateral |
|---|---|---|---|---|
| C3  | 5-95 | 10 x 10 | 0.2 | central half |
| L15 | 5-35 | 5 x 5   | 0.2 | central half |
| L20 | 5-16 | 3 x 3   | 0.2 | central half |

`lateral_fraction` (default `None`: centre line only): windows every half window across the
central fraction of the A-lines (always including the centre line; a position is used only if
its whole window lies inside that region). Every frame at every position is one measurement in
the mean / SD at that depth, which averages over more speckle while staying away from the image
edges (sector walls on C3). `n_measurements` in `to_table()` counts those that gave a lateral
width. With `keep_curves=True` the curves are a `(n_depths, n_frames x positions)` object array
in the same frame-major order (None where a depth has fewer positions).

The whole-range maximum is set by the single worst window, and walls, near-field
reverberation or point targets give much longer correlation lengths than speckle (e.g. C3
phantom: 660 samples axially at a side wall vs ~77 in the speckle). Restrict the region to the
speckle / ROI you will analyse.

- `correlation_lengths(rf_frames, axial_position_mm, lateral_position_mm, ...)` is the
  scanner-independent core: RF frames `(frames, samples, lines)` plus the physical position
  (mm) of every sample.
- `positions_from_image` builds those positions from a loaded image: sector/curvilinear
  geometry from `width` (deg), `tilt` and `start_depth` (apex-to-first-sample, m); otherwise
  linear from `axial`/`lateral` or `axial_res`/`lateral_res`.
- Outputs per depth and frame: full axial correlation length (`ax_corr_mm`, the threshold
  crossing x 2 -- pulse-echo, so the axial length is the full width, as in the literature) and
  lateral correlation width (`lat_corr_mm`, the threshold crossing); means
  and SDs across frames, in mm and in samples (`ax_mean_samples`) / A-lines (`lat_mean_lines`,
  using the line spacing at that depth).
- Recommended window = `ax_window_factor` (default 10) x axial mean and `lat_window_factor`
  (default 5) x lateral mean, **rounded up to a whole number** of samples / A-lines
  (`recommended_ax_window_samples`, `recommended_lat_window_lines`) and **to the nearest
  0.1 mm** in mm (`recommended_ax_window_mm`, `recommended_lat_window_mm`; step
  `window_mm_step`). NaN where the length is undefined. The whole-range window reports each
  maximum with its depth (lateral mm and A-line maxima can be at different depths on a
  curvilinear probe, whose line spacing grows with depth).

## Window centres (depths)
- `ax_start_mm` / `ax_end_mm` snap to the nearest sample on the centre line, using the axial
  positions (so any RF start delay is included), and are kept far enough inside the image for
  a full window. `None` means the first / last full window in the image.
- `n_ax_locations` sets roughly how many depths (spacing = range / n, at least 1 sample);
  `None` puts a window centre every half window.
- Reported depths are the axial positions of the window centres.

## Method (per frame, per depth)
1. Linear-detrend each A-line, Hilbert envelope.
2. Window centred on the middle A-line (or on each position across the central region):
   `window_length_mm` deep, `window_width_mm` wide (odd numbers of samples and lines).
   Spacings are straight-line distances between neighbouring samples (along the line; to the
   neighbouring line at the window's depth), so linear, curvilinear and tilted geometry are
   all handled.
3. Detrend each A-line of the window envelope, add its mean back, square (intensity).
4. Lateral curve: correlation coefficient between A-lines c and c+shift (over depth), mean
   over c. Axial curve: between rows r and r+shift (over A-lines), mean over r.
5. The first shift below `threshold`, solved exactly on the straight segment between the two
   neighbouring shifts, gives the length.
   If a curve never drops below `threshold`, that length is NaN (excluded from the means).
