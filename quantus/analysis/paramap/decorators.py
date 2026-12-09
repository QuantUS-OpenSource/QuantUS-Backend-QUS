from ...plugin_utils import attr_decorator

dependencies = attr_decorator('deps')
supported_spatial_dims = attr_decorator('supported_spatial_dims')
required_kwargs = attr_decorator('required_kwargs')
output_vars = attr_decorator('outputs')
location = attr_decorator('location')
default_kwarg_vals = attr_decorator('default_kwarg_vals')

# Which slice of the phantom RF data a window/full_segmentation function receives as
# phantom_rf_window. The framework does the slicing (see ParamapAnalysis.get_phantom_window);
# plugins only declare the policy they need:
#   "matched"       (default) -- same axial and lateral bounds as the scan window, so
#                    phantom_rf_window.shape == scan_rf_window.shape. Required by any method
#                    that combines scan and phantom data element-wise (e.g. hscan).
#   "central_lines" -- 2D only: the window's axial bounds, but the central 50% of the
#                    phantom's lines regardless of the window's lateral position. For methods
#                    that average the reference spectrum across lines (e.g. MATLAB-matched AC/BSC).
#                    Lines from every reference frame are concatenated (see below).
#   "matched_all_frames" -- 2D only: the "matched" slice, taken from every reference frame and
#                    concatenated along the line axis -> (samples, n_ref_frames * window lines).
#                    For methods that only average the reference power spectrum across lines.
#   "none"          -- the method does not read the reference (e.g. envelope statistics, or a method that
#                    only uses spectra its compute_power_spectra dependency already made). It receives
#                    phantom_rf_window=None, and no reference slice is cut for it, so a reference narrower
#                    than the ROI cannot fail on its account.
# "matched" uses the loader's selected reference frame only (phantom_rf_data, e.g. Clarius
# ref_frame_idx); "central_lines" / "matched_all_frames" average over all of
# image_data.get_phantom_frames() (several reference files / frames).
PHANTOM_WINDOW_POLICIES = ("matched", "central_lines", "matched_all_frames", "none")
phantom_window = attr_decorator('phantom_window')
