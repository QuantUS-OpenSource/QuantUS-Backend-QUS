# Analysis plugins

This directly contains all QUS analysis methods used for analysis. The plugin system enables users to extend QuantUS with new QUS methods by adding files to `paramap/analysis_methods` or `bmode/analysis_methods` (window/full_segmentation plugins), or `paramap/analysis_aggregators`/`bmode/analysis_aggregators` (aggregate plugins — see "Three plugin locations" below).

All analysis is currently based around parametric maps via the sliding window technique. Every plugin function is discovered the same way (`discover_marked_functions`, keyed off the `outputs` attribute set by `@output_vars`), and what differs between the three kinds below is purely the `@location(...)` decorator and, correspondingly, when the function runs and what it receives — except `aggregate` functions also live in a separate sibling folder (see "Three plugin locations" below) so they're visually distinct from the window/full_segmentation plugins they aggregate.

## Single-file vs. folder plugins

A plugin can be either a single `.py` file (the common case — most plugins are self-contained) or a folder containing an `__init__.py` (e.g. `homodyned_k_params/__init__.py`), discovered identically either way. Use the folder form when a plugin needs to bundle a sibling data asset (a lookup table, calibration data, etc.) that's a fixed constant for the method itself rather than a per-run/per-scan config value — load it via a path relative to the plugin's own `__file__` (e.g. `Path(__file__).parent / "my_data.mat"`), not a `required_kwargs` path. `homodyned_k_params/` is the reference example: it bundles `RSK_data_501.mat`, a universal precomputed lookup table the estimator needs on every call, so nothing in a run's config has to know about it.

This is a per-plugin choice, orthogonal to which of `analysis_methods/`/`analysis_aggregators/` the plugin lives in — either folder may contain a mix of flat-file and folder plugins. A folder here always means exactly one plugin (never a category of several) — see "Three plugin locations" for why aggregate plugins get their own top-level sibling folder instead of a category subfolder nested inside `analysis_methods/`.

## External / private plugins

Plugins don't have to live in this repo. Set `QUANTUS_PLUGIN_DIR` (defaults to `.quantus/plugins/` at the repo root) to a directory containing an `analysis/` subfolder mirroring this layout (e.g. `$QUANTUS_PLUGIN_DIR/analysis/paramap/analysis_methods/your_method.py`, `$QUANTUS_PLUGIN_DIR/analysis/paramap/analysis_aggregators/your_aggregator.py`, or a whole new `$QUANTUS_PLUGIN_DIR/analysis/your_type/` analysis type), and it's picked up alongside the built-ins — no changes to this repo needed. This is how private/proprietary QUS methods are meant to be distributed (an approved user drops a received plugin file in) and how a future GUI can load plugins dynamically. A plugin here with the same name as a built-in one overrides it (with a warning); everything else stays available.

## Three plugin locations

The `location` decorator determines which of these three shapes a plugin follows. Declaring no `location` at all defaults to `['window', 'full_segmentation']` (the function runs at both). `'aggregate'` is never a default — it must be declared explicitly.

### 1. Window (`@location('window')`, or undeclared)

The common case: called once per sliding-window tile generated over the segmentation.

```python
def METHOD_NAME(scan_rf_window: np.ndarray, phantom_rf_window: np.ndarray,
                    window: Window, config: RfAnalysisConfig,
                    image_data: UltrasoundRfImage, **kwargs) -> None:
```

* `scan_rf_window` — the current window's slice of RF data (2D: samples × channels, or 3D: samples × channels × slices). Pre-scan-conversion.
* `phantom_rf_window` — the same spatial window, but from the reference phantom scan.
* `window` — spatial metadata plus `window.results`, a dynamically-populated bag of prior results for *this window only*. Write your outputs here.
* `config` — the analysis configuration for the run (window size, overlap, frequency bands, etc).
* `image_data` — scan metadata, RF data, and B-mode data (pre/post scan-conversion).

This function has no visibility into any other window — it cannot read or influence `window.results` on a sibling window. If your computation genuinely needs every window's data at once (e.g. averaging a per-window curve across the whole ROI before fitting a single aggregate value), it doesn't belong here — see "Aggregate" below.

### 2. Full segmentation (`@location('full_segmentation')`)

Runs once, on a single synthetic `Window` spanning the bounding box of every generated window (i.e. the whole ROI treated as one big window), re-sliced directly from the raw RF data — not an aggregation of the small windows' already-computed results. Same signature and semantics as "window", just called once with different bounds, via `compute_single_window()` (called after `compute_paramaps()`).

### 3. Aggregate (`@location('aggregate')`)

Runs once, after **every** small sliding-window tile has been fully processed (`compute_aggregate_vals()`, called automatically at the end of `compute_paramaps()`). Unlike the other two locations, it receives the full list of `Window` objects — real cross-window access — and writes onto a separate `aggregate_results` object (not any individual `window.results`):

```python
def METHOD_NAME(windows: List[Window], aggregate_results: BlankResults,
                    config: RfAnalysisConfig, image_data: UltrasoundRfImage, **kwargs) -> None:
```

Use this when a computation genuinely needs every window's result simultaneously — most commonly "average some per-window curve/value across the whole ROI, then fit/reduce it to one scalar for the scan" (e.g. `analysis_aggregators/ac_scan_stats.py`, which turns the per-window AC curves from `attenuation_coef` into scan-level AC estimates (`computed_sample_AC`, `AC_power1_a`/`AC_power1_b` on `aggregate_results`), distinct from the window-level `att_coef` and `ac_slope`/`ac_intercept` that `attenuation_coef` writes on every window and that are drawn as parametric maps; `analysis_aggregators/bsc_scan_stats.py`, which turns per-window `bsc_transmission_compensation` curves into a Lizzi-Feleppa slope/intercept/midband fit; `analysis_aggregators/homodyned_k_scan_stats.py`, which NaN-omitting-means per-window `homodyned_k_params` k/mu estimates — each mirroring a MATLAB reference driver script's own final post-processing step over all ROIs). This is *not* the common case — most QUS methods (Nakagami, H-scan, the NPS-based Lizzi-Feleppa variant, ...) are fully expressible per-window and should stay `'window'`-scoped.

**Every function declaring `@location("aggregate")` must live in `paramap/analysis_aggregators/` (or `bmode/analysis_aggregators/`)** — a sibling of `analysis_methods/`, not a subfolder nested inside it — e.g. `paramap/analysis_aggregators/ac_scan_stats.py`, not `paramap/analysis_methods/ac_scan_stats.py`. This is a hard requirement, not a style preference: it keeps "a folder under `analysis_methods/` is one plugin" unambiguous (see "Single-file vs. folder plugins" above) rather than a folder sometimes meaning a whole category of plugins, and it makes aggregate functions visually distinct in the directory tree without opening any file. It's discovered exactly the same way as `analysis_methods/` (single `.py` file or a folder with `__init__.py`), at the same nesting depth, so relative imports use the same dot-count as a flat-file plugin in `analysis_methods/` (e.g. `from ..decorators import *` and `from ....data_objs...`). An external/private aggregate plugin mirrors this too: `$QUANTUS_PLUGIN_DIR/analysis/paramap/analysis_aggregators/your_func.py`.

There are two ways to declare which window plugin(s) an aggregate function depends on:

- **Static dependency** — for an aggregate function purpose-built for one window plugin (like `ac_scan_stats`), declare it the same way any other dependency is declared: `@dependencies("attenuation_coef")`. This both auto-includes that plugin in the run if it wasn't explicitly requested, and guarantees (via the existing topological ordering) that it's fully computed on every window before your aggregate function runs.
- **Config-driven dependency** — for a *generic*, reusable aggregate function whose target window plugin isn't known until config time (e.g. `window_mean`/`window_median` in `analysis_aggregators/window_stats.py`, which can aggregate any window plugin's output), declare `@required_kwargs("source_func", "source_attr")` instead of a static `@dependencies(...)`. The pipeline validates at config-load time that `analysis_kwargs['source_func']` is actually present in `analysis_funcs` (in both `core_pipeline` and `entrypoints.analysis_step`), so a config referencing a plugin that wasn't run fails early with a clear message instead of a deep `AttributeError`. Because the output name depends on `source_attr` (e.g. `aggregate_results.nak_w_mean`), these functions declare `@output_vars()` (empty) rather than a fixed name — the `<source_attr>_<stat>` naming convention is documented in the function's own docstring instead. Note `analysis_kwargs` is one flat dict shared by every function in a run, so only one `source_func`/`source_attr` pair can be aggregated this way per run today.

**Reclaiming memory** — an aggregate function often consumes a bulky per-window intermediate (e.g. a full frequency-curve array) that nothing downstream (visualization, `descr_vals`, another aggregate function) still needs once it's been aggregated. Rather than a plugin unilaterally deciding to discard that data, it's an opt-in, per-run **config** setting: `analysis_kwargs['aggregate_evict']`, a list of `window.results` attribute names deleted from every window after all aggregate functions have run. E.g. `aggregate_evict: [att_coefs]` after running `ac_scan_stats` (the identical-across-windows `att_subf` isn't worth listing). Only mark attributes evictable that nothing else in the run still needs — in particular, never evict a scalar meant for paramap painting (`draw_paramap` reads `window.results.<param>` for every window and will break if it's gone).

## Decorators

Metadata can be added to new analysis method functions using decorators defined in [paramap/decorators.py](paramap/decorators.py).

* `dependencies` — other functions that must be run before this one (typically because this function reads their output). Works the same way across all three locations, including aggregate.
* `supported_spatial_dims` — the supported spatial dimensions of a QUS method.
* `required_kwargs` — additional variables needed by the plugin (document each in the plugin's docstring).
* `default_kwarg_vals` — default values for kwargs not provided in the analysis configuration.
* `output_vars` — the variable names written by the function (on `window.results` for window/full_segmentation functions, on `aggregate_results` for aggregate ones with a static/known output name; leave empty for a generic aggregate function with a config-dependent output name).
* `location` — where in the pipeline the function runs: `'window'`, `'full_segmentation'`, or `'aggregate'` (see above). Defaults to `['window', 'full_segmentation']` if undeclared.
* `phantom_window` — which slice of the phantom RF data the function receives as `phantom_rf_window` (window/full_segmentation functions only; the framework does the slicing). Exactly one of:
  * `'matched'` (default if undeclared) — the same axial and lateral bounds as the scan window, so `phantom_rf_window.shape == scan_rf_window.shape`. Use this for anything that combines scan and phantom data element-wise (e.g. `hscan`). If the phantom has fewer lines than the window's lateral position needs, the slice is shifted inward to keep the shapes equal.
  * `'central_lines'` — the window's axial bounds, but the central 50% of the phantom's lines regardless of the window's lateral position. Only for methods that average the reference spectrum across lines (e.g. `attenuation_coef`, `bsc_transmission_compensation`, matching the MATLAB reference). 2D only; 3D phantom windows are always matched.

## YAML configs

No schema change is needed to use an aggregate function — its name is just another entry in a config's existing `analysis_funcs` list, and any kwargs it needs (including `source_func`/`source_attr` for a generic aggregator, or `aggregate_evict`) go in the existing `analysis_kwargs` block. For example, pairing `attenuation_coef` (window) with `ac_scan_stats` (aggregate):

```yaml
analysis_funcs:
  - attenuation_coef    # window-level att_coef, ac_slope, ac_intercept parametric maps
  - ac_scan_stats       # scan-level computed_sample_AC, AC_power1_a/b
analysis_kwargs:
  ref_atten: 0.7
  ref_atten_exp: 1.0
  ref_atten_offset: 0.0
  n_secs: 5
  sec_overlap: 0.5
  n_fft: 8192
  aggregate_evict: [att_coefs]
data_export_funcs:
  - descr_vals          # window-level stats (mean_att_coef, mean_ac_slope, ...)
  - av_ac               # scan-level computed_sample_AC
  - ac_pow1             # scan-level AC_power1_a/b
```

`analysis_funcs` lists exactly the functions to run (plus their dependencies); an empty or missing list runs no analysis functions.

## Attenuation methods

Three methods estimate attenuation with the spectral difference method (the slope of ln(sample / reference power) against depth at every frequency of the analysis band, with the reference phantom's attenuation added back):

* `attenuation_coef` (window): sub-windows inside each window; noisy per window unless the windows are tall, reliable as a scan average (`ac_scan_stats`).
* `attenuation_column` (aggregate): one estimate per column of windows, fitted over the column's full depth. With Measured from the Data spectra (`config.precomputed_spectra`) the columns are the grid's columns, otherwise windows at the same lateral position. Writes `att_col_*` maps (attenuation at `att_wanted_freq_mhz`, linear slope / intercept, specific attenuation, power law `a * f^b`) and their mean / median; CSV export `attenuation_column_stats`.
* `attenuation_block` (aggregate): a depth profile from overlapping depth blocks in each column, each at least `att_block_wavelengths` wavelengths (default 50) deep and overlapping by `att_block_overlap` percent (default 75); every window gets the mean of the blocks containing it. Writes `att_blk_*`; CSV export `attenuation_block_stats`.

A column that the ROI splits into separate pieces (an outline drawn around a vessel, say) is fitted piece by piece, and blocks never cross a gap, so tissue left out of the ROI never enters an estimate.

## Power spectra

`compute_power_spectra` stores `ps`, `r_ps` and `nps = ps - r_ps` as 10 log10 of power (dB). With Measured from the Data spectra it passes those on; otherwise `spectrum_method` chooses the estimator: `zoom_hann` (default: Hann window, zoom FFT of `n_fft` points over the transducer band) or one of the Measured from the Data estimators (`multitaper`, `hann`, `welch`, `rectangular`; 1024-point FFT) for comparisons with them.

A setting a method declares with a default (`required_kwargs` + `default_kwarg_vals`) may be left out of a config: `analysis_step` and the YAML workflow fill in the default.
