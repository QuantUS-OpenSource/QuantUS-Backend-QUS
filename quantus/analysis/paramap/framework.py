import logging
import numpy as np
from typing import List

from ...data_objs import UltrasoundRfImage, BmodeSeg, RfAnalysisConfig, ParamapAnalysisBase
from ...data_objs.analysis import Window
from ...data_objs.analysis_config import WIN_SIZE_UNITS_MM, WIN_SIZE_UNITS_WAVELENGTH, WIN_SIZE_UNITS_A_LINES
from ..options import get_analysis_types
from .decorators import PHANTOM_WINDOW_POLICIES
from .precomputed import NEEDS_OWN_WINDOWS, precomputed_of

class_name = "ParamapAnalysis"

# methods that read the reference at the window's own A-lines without declaring a phantom_window policy
SAME_LINE_REFERENCE_FUNCS = {"hscan", "bsc_stft"}

def get_phantom_window_policy(function) -> str:
    """The @phantom_window policy a function declared, defaulting to "matched"."""
    policy = getattr(function, 'phantom_window', ("matched",))
    if len(policy) != 1 or policy[0] not in PHANTOM_WINDOW_POLICIES:
        raise ValueError(f"{function.__name__}: @phantom_window must be exactly one of {PHANTOM_WINDOW_POLICIES}, got {policy}")
    return policy[0]

class ParamapAnalysis(ParamapAnalysisBase):
    """
    Class to complete RF analysis via the sliding window technique
    and generate a corresponding parametric map.
    """
    def __init__(self, image_data: UltrasoundRfImage, config: RfAnalysisConfig, seg: BmodeSeg, 
                 function_names: List[str], **kwargs):
        # Type checking
        assert isinstance(image_data, UltrasoundRfImage), 'image_data must be an UltrasoundRfImage child class'
        assert isinstance(config, RfAnalysisConfig), 'config must be an RfAnalysisConfig'
        assert isinstance(seg, BmodeSeg), 'seg_data must be a BmodeSeg'
        # assert image_data.rf_data.shape == image_data.phantom_rf_data.shape or image_data.rf_data.shape[1:] == image_data.phantom_rf_data.shape, \
        #     'RF data and phantom RF data must have the same shape'
        super().__init__()
        
        self.analysis_kwargs = kwargs
        self.function_names = function_names
        self.ax_win_len_pixels = None
        self.lat_win_len_pixels = None
        _, self.functions = get_analysis_types()
        self.seg_data = seg
        self.image_data = image_data
        self.config = config
        self._check_sampling_frequency()
        if hasattr(self.seg_data, "splines") and len(self.seg_data.splines) == 2:
            self.spline_x = seg.splines[0]
            self.spline_y = seg.splines[1]
        self.determine_func_order()
            
    def _check_sampling_frequency(self) -> None:
        """The scan file's sampling frequency (image_data.sampling_frequency, e.g. Clarius rf.yml)
        is the truth: fill it into a config without one, and refuse a config that disagrees."""
        image_fs = getattr(self.image_data, "sampling_frequency", None)
        config_fs = getattr(self.config, "sampling_frequency", None)
        if not image_fs:
            if not config_fs:
                raise ValueError("Sampling frequency unknown: the scan loader doesn't provide it, "
                                 "so set it in the config.")
            return
        if not config_fs:
            self.config.sampling_frequency = image_fs
            if getattr(self.config, "transducer_freq_band", None) is None:   # e.g. a preset that could not read it
                self.config.transducer_freq_band = [0, image_fs / 2]
        elif abs(config_fs - image_fs) > 1e-3 * image_fs:
            raise ValueError(f"Config sampling frequency {config_fs / 1e6:g} MHz does not match the scan file's "
                             f"{image_fs / 1e6:g} MHz; fix the config (or omit sampling_frequency to use the file's).")

    def determine_func_order(self):
        """Determine the order of functions to be applied to the data.
        
        This function is called in the constructor and sets the order of functions
        to be applied to the data based on the provided function names.
        """
        self.ordered_funcs = []; self.ordered_func_names = []; self.results_names = []
        self.unordered_window_func_names = set(); self.unordered_full_seg_func_names = set()
        self.unordered_aggregate_func_names = set()

        def assign_locs(func_name, deps, locs):
            """Assign locations for the function based on its dependencies and locations."""
            if 'window' in locs:
                self.unordered_window_func_names.add(func_name)
                [self.unordered_full_seg_func_names.add(dep) for dep in deps]
            if 'full_segmentation' in locs:
                self.unordered_full_seg_func_names.add(func_name)
                [self.unordered_window_func_names.add(dep) for dep in deps]
            if 'aggregate' in locs:
                self.unordered_aggregate_func_names.add(func_name)
                [self.unordered_window_func_names.add(dep) for dep in deps]
        
        def process_deps(func_name):
            if func_name in self.ordered_func_names:
                return
            if func_name in self.functions["paramap"]:
                # Handle function dependencies and outputs
                function = self.functions["paramap"][func_name]
                deps = function.deps if hasattr(function, 'deps') else []
                results_names = function.outputs if hasattr(function, 'outputs') else []
                for dep in deps:
                    process_deps(dep)
                
                # Handle function locations
                locs = function.location if hasattr(function, 'location') else ['window', 'full_segmentation']
                assign_locs(func_name, deps, locs)
                get_phantom_window_policy(function)  # fail fast on an invalid @phantom_window
            else:
                raise ValueError(f"Function '{func_name}' not found!")
            
            self.ordered_funcs.append(function)
            self.ordered_func_names.append(func_name)
            self.results_names.extend(results_names)

        for function_name in self.function_names:
            process_deps(function_name)
            
    def generate_seg_windows_3d(self):
        """Generate 3D voxel windows for UTC analysis based on user-defined spline."""
        # Some axial/lateral/coronal dims
        axial_pix_size = round(self.config.ax_win_size / self.image_data.axial_res)  # mm/(mm/pix)
        lateral_pix_size = round(self.config.lat_win_size / self.image_data.lateral_res)  # mm(mm/pix)
        coronal_pix_size = round(self.config.cor_win_size / self.image_data.coronal_res)  # mm/(mm/pix)
        
        # Overlap fraction determines the incremental distance between windows
        axial_increment = axial_pix_size * (1 - self.config.axial_overlap)
        lateral_increment = lateral_pix_size * (1 - self.config.lateral_overlap)
        coronal_increment = coronal_pix_size * (1 - self.config.coronal_overlap)
        
        # Determine windows - Find Volume to Iterate Over
        axial_start = np.min(np.where(np.any(self.seg_data.seg_mask, axis=(0, 1)))[0])
        axial_end = np.max(np.where(np.any(self.seg_data.seg_mask, axis=(0, 1)))[0])
        lateral_start = np.min(np.where(np.any(self.seg_data.seg_mask, axis=(0, 2)))[0])
        lateral_end = np.max(np.where(np.any(self.seg_data.seg_mask, axis=(0, 2)))[0])
        coronal_start = np.min(np.where(np.any(self.seg_data.seg_mask, axis=(1, 2)))[0])
        coronal_end = np.max(np.where(np.any(self.seg_data.seg_mask, axis=(1, 2)))[0])
        
        self.windows = []
        
        for axial_pos in np.arange(axial_start, axial_end, axial_increment):
            for lateral_pos in np.arange(lateral_start, lateral_end, lateral_increment):
                for coronal_pos in np.arange(coronal_start, coronal_end, coronal_increment):
                    # Convert axial, lateral, and coronal positions to indices
                    axial_ind = np.round(axial_pos).astype(int)
                    lateral_ind = np.round(lateral_pos).astype(int)
                    coronal_ind = np.round(coronal_pos).astype(int)
                    
                    # Determine if window is inside analysis volume
                    mask_vals = self.seg_data.seg_mask[
                        coronal_ind : (coronal_ind + coronal_pix_size),
                        lateral_ind : (lateral_ind + lateral_pix_size),
                        axial_ind : (axial_ind + axial_pix_size),
                    ]
                    
                    # Define Percentage Threshold
                    total_number_of_elements_in_region = mask_vals.size
                    number_of_ones_in_region = len(np.where(mask_vals == True)[0])
                    percentage_ones = number_of_ones_in_region / total_number_of_elements_in_region
                    
                    # more than the threshold (as before), or fully inside: a threshold of 1.0 means fully inside
                    if (percentage_ones > self.config.window_thresh
                            or number_of_ones_in_region == total_number_of_elements_in_region):
                        # Add ROI to output structure, quantize back to valid distances
                        new_window = Window()
                        new_window.ax_min = int(axial_pos)
                        new_window.ax_max = int(axial_pos + axial_pix_size)
                        new_window.lat_min = int(lateral_pos)
                        new_window.lat_max = int(lateral_pos + lateral_pix_size)
                        new_window.cor_min = int(coronal_pos)
                        new_window.cor_max = int(coronal_pos + coronal_pix_size)
                        self.windows.append(new_window)
                        
    def get_seg_window_lens(self):
        wavelength = self.config.speed_of_sound / self.config.center_frequency * 1000 # mm
        if self.config.ax_win_size_units == WIN_SIZE_UNITS_MM:
            self.ax_win_len_pixels = round(self.config.ax_win_size / self.image_data.axial_res)
        elif self.config.ax_win_size_units == WIN_SIZE_UNITS_WAVELENGTH:
            self.ax_win_len_pixels = round((self.config.ax_win_size * wavelength) / self.image_data.axial_res)
        else:
            raise ValueError(f"Axial window size units not recognized: '{self.config.ax_win_size_units}'")

        if self.config.lat_win_size_units == WIN_SIZE_UNITS_MM:
            self.lat_win_len_pixels = round(self.config.lat_win_size / self.image_data.lateral_res)
        elif self.config.lat_win_size_units == WIN_SIZE_UNITS_WAVELENGTH:
            self.lat_win_len_pixels = round((self.config.lat_win_size * wavelength) / self.image_data.lateral_res)
        elif self.config.lat_win_size_units == WIN_SIZE_UNITS_A_LINES:
            self.lat_win_len_pixels = round(self.config.lat_win_size)
        else:
            raise ValueError(f"Lateral window size units not recognized: '{self.config.lat_win_size_units}'")
        
    def generate_seg_windows(self):
        """Generate windows for parametric map analysis based on user-defined segmentation.
        """
        if len(self.seg_data.seg_mask.shape) == 3: # 3D analysis
            pre = precomputed_of(self.config)
            if pre is not None:                        # precomputed spectra are 2D (one grid): computed here
                pre.active = False
            return self.generate_seg_windows_3d()
        
        pre = precomputed_of(self.config)
        if pre is not None:
            # BSC transmission compensation (NEEDS_OWN_WINDOWS) is far too slow on the dense grid: with it selected
            # the whole run uses the config's windows and computes the spectra here; otherwise the grid's
            # windows and spectra are used (attenuation_coef builds its sub-windows inside the grid windows)
            pre.active = not (set(self.function_names) & NEEDS_OWN_WINDOWS)
            if pre.active:
                self._windows_from_precomputed(pre)
                return self._drop_windows_outside_reference()

        self.get_seg_window_lens()
        
        # Some axial/lateral dims
        ax_pix_size = self.ax_win_len_pixels
        lat_pix_size = self.lat_win_len_pixels
        
        axial = list(range(self.image_data.rf_data.shape[0]))
        lateral = list(range(self.image_data.rf_data.shape[1]))

        # Overlap fraction determines the incremental distance between windows
        axial_increment = round(ax_pix_size * (1 - self.config.axial_overlap))
        lateral_increment = round(lat_pix_size * (1 - self.config.lateral_overlap))
        
        if lateral_increment < 1:
            print('Warning: there are too few number of A-lines in the sub-ROI, possibly because the lateral step size is too large. Increasing the lateral sub-ROI size is suggested.')
            lateral_increment = 1

        # Determine windows - Find Region to Iterate Over
        mask = self.seg_data.seg_mask
        mask_indices = np.where(mask)
        axial_start = mask_indices[0][0]
        axial_end = min(mask_indices[0][-1], mask.shape[0]-ax_pix_size-1)
        lateral_start = np.min(mask_indices[1])
        lateral_end = min(np.max(mask_indices[1]), mask.shape[1]-lat_pix_size-1)

        self.windows = []
        mask = self.seg_data.seg_mask

        for axial_ix in range(axial_start, axial_end, axial_increment):
            for lateral_ix in range(lateral_start, lateral_end, lateral_increment):
                # Determine if ROI is Inside Analysis Region
                mask_vals = mask[
                    axial_ix : (axial_ix + ax_pix_size),
                    lateral_ix : (lateral_ix + lat_pix_size),
                ]

                # Define Percentage Threshold
                total_elements_in_region = mask_vals.size
                ones_in_region = len(np.where(mask_vals == 1)[0])
                percentage_ones = ones_in_region / total_elements_in_region

                # more than the threshold (as before), or fully inside: a threshold of 1.0 means fully inside
                if percentage_ones > self.config.window_thresh or ones_in_region == total_elements_in_region:
                    # Add window to output structure, quantize back to valid distances
                    new_window = Window()
                    new_window.lat_min = int(lateral[lateral_ix])
                    new_window.lat_max = int(lateral[lateral_ix + lat_pix_size - 1])
                    new_window.ax_min = int(axial[axial_ix])
                    new_window.ax_max = int(axial[axial_ix + ax_pix_size - 1])
                    self.windows.append(new_window)
        self._drop_windows_outside_reference()

    def _uses_reference_lines(self) -> bool:
        """True if a method of this run reads the reference at the window's own A-lines: compute_power_spectra
        (unless the precomputed spectra are used), hscan and bsc_stft (the whole-ROI reference slice), and any
        method declaring a "matched" reference policy. attenuation_coef / bsc_transmission_compensation use the
        reference's central lines, and the other methods do not read the reference."""
        pre = precomputed_of(self.config)
        for name, function in zip(self.ordered_func_names, self.ordered_funcs):
            if name == "compute_power_spectra":
                if pre is None or not getattr(pre, "active", True):
                    return True
            elif name in SAME_LINE_REFERENCE_FUNCS:
                return True
            elif getattr(function, "phantom_window", ("",))[0] in ("matched", "matched_all_frames"):
                return True
        return False

    def _drop_windows_outside_reference(self) -> None:
        """2D, a reference smaller than the sample (allowed at loading: image_data.reference_mismatches): skip
        windows deeper than the reference frames, and windows on A-lines they don't have when a method of the run
        reads the reference at the window's own lines (_uses_reference_lines). n_windows_outside_reference = how
        many were skipped."""
        self.n_windows_outside_reference = 0
        if getattr(self.image_data, "phantom_rf_data", None) is None:
            return
        ref_samples, ref_lines = self.image_data.get_phantom_frames().shape[1:]
        lines_too = self._uses_reference_lines()
        inside = [w for w in self.windows if w.ax_max < ref_samples and (not lines_too or w.lat_max < ref_lines)]
        self.n_windows_outside_reference = len(self.windows) - len(inside)
        if not self.n_windows_outside_reference:
            return
        if not inside:
            raise ValueError(f"Every analysis window lies outside the reference data ({ref_samples} samples x "
                             f"{ref_lines} A-lines): choose a reference that covers the ROI.")
        logging.warning(f"{self.n_windows_outside_reference} of {len(self.windows)} analysis windows lie outside "
                        f"the reference data ({ref_samples} samples x {ref_lines} A-lines) and were skipped.")
        self.windows = inside

    def _windows_from_precomputed(self, pre) -> None:
        """Windows = the precomputed estimate's grid windows of the frame analysed (Measured from the Data),
        each tagged with its grid index (window.grid_ij) so compute_power_spectra uses its spectra."""
        pre.analysis_frame = getattr(self.seg_data, "frame", None)
        n_rows = self.image_data.rf_data.shape[0]
        self.windows = []
        for i, j, a0, a1, l0, l1 in pre.windows(pre.analysis_frame, n_rows):
            w = Window()
            w.ax_min, w.ax_max, w.lat_min, w.lat_max = a0, a1, l0, l1
            w.grid_ij = (i, j)
            self.windows.append(w)
        if not self.windows:
            raise ValueError("No windows of the precomputed spectra in this frame")

    def compute_window_vals(self, window, full_segmentation=False):
        """Compute parametric map values for a single window.
        
        Args:
            window (Window): Window object to store results.
        """
        if self.image_data.bmode.ndim == 2:
            img_window = self.image_data.rf_data[
                window.ax_min: window.ax_max + 1, window.lat_min: window.lat_max + 1
            ]
        elif self.image_data.bmode.ndim == 3:
            img_window = self.image_data.rf_data[
                window.cor_min: window.cor_max + 1, window.lat_min: window.lat_max + 1,
                window.ax_min: window.ax_max + 1
            ]
        else:
            raise ValueError("Invalid RF data dimensions. Expected 2D or 3D data.")

        func_names = self.unordered_full_seg_func_names if full_segmentation else self.unordered_window_func_names
        phantom_windows = {}  # policy -> phantom window, so each slice is built at most once per window
        for i, function in enumerate(self.ordered_funcs):
            if self.ordered_func_names[i] in func_names:
                policy = get_phantom_window_policy(function)
                if policy not in phantom_windows:
                    phantom_windows[policy] = self.get_phantom_window(window, policy)
                function(img_window, phantom_windows[policy], window, self.config, self.image_data, **self.analysis_kwargs)

    def get_phantom_window(self, window: Window, policy: str) -> np.ndarray:
        """Slice the phantom RF data for one window, according to a function's declared
        @phantom_window policy (see PHANTOM_WINDOW_POLICIES in decorators.py).

        "matched" uses the loader's selected reference frame only (phantom_rf_data, e.g. Clarius
        ref_frame_idx; shape == scan window). "central_lines"
        and "matched_all_frames" take the same slice from every reference frame
        (image_data.get_phantom_frames()) and concatenate them along the line axis, so a
        reference spectrum averaged over lines is averaged over all reference frames too.
        With one reference frame all three behave as before.
        """
        if policy == "none":                      # the method does not read the reference
            return None
        phantom = self.image_data.phantom_rf_data
        if self.image_data.bmode.ndim == 3:
            # 3D phantom references are always spatially matched to the scan window.
            return phantom[
                window.cor_min: window.cor_max + 1, window.lat_min: window.lat_max + 1,
                window.ax_min: window.ax_max + 1
            ]

        if policy == "central_lines":
            frames = self.image_data.get_phantom_frames()
            n_ref_lines = frames.shape[2]
            lat_start_ix = round(0.25*n_ref_lines)-1
            lat_end_ix = round(0.75*n_ref_lines)-1
            return self._concat_frames(frames[:, window.ax_min: window.ax_max + 1, lat_start_ix: lat_end_ix+1])

        if policy == "matched_all_frames":
            frames = self.image_data.get_phantom_frames()
            lat_start, n_lines = self._matched_lateral_bounds(window, frames.shape[2])
            return self._concat_frames(frames[:, window.ax_min: window.ax_max + 1, lat_start: lat_start + n_lines])

        # "matched": same lateral width as the scan window, the selected reference frame only (phantom_rf_data).
        lat_start, n_lines = self._matched_lateral_bounds(window, phantom.shape[1])
        return phantom[window.ax_min: window.ax_max + 1, lat_start: lat_start + n_lines]

    @staticmethod
    def _matched_lateral_bounds(window: Window, n_phantom_lines: int):
        """Lateral start and width of a phantom slice matching the scan window. If the phantom
        has fewer lines than the window's position needs, shift the window inward so the shapes
        still agree (e.g. hscan divides scan by phantom element-wise)."""
        n_lines = window.lat_max - window.lat_min + 1
        if n_phantom_lines < n_lines:
            raise ValueError(f"Phantom has {n_phantom_lines} lines but the analysis window needs {n_lines}.")
        return min(window.lat_min, n_phantom_lines - n_lines), n_lines

    @staticmethod
    def _concat_frames(stack: np.ndarray) -> np.ndarray:
        """(n_frames, samples, lines) -> (samples, n_frames * lines): frames side by side."""
        n_frames, n_samples, n_lines = stack.shape
        return stack.transpose(1, 0, 2).reshape(n_samples, n_frames * n_lines)

    def compute_aggregate_vals(self):
        """Run aggregate functions once every window has been fully processed, giving them
        read access to every window's results (unlike window/full_segmentation functions,
        which only ever see their own window). Writes results onto self.aggregate_results.

        Runs after the per-window pass (see compute_paramaps()), in the same dependency
        order computed by determine_func_order(), so an aggregate function's declared
        @dependencies(...) are guaranteed to be populated on every window by the time it runs.

        analysis_kwargs['aggregate_evict'] (optional, config-provided list of attribute
        names) is deleted from every window's .results afterward, to reclaim memory for
        bulky per-window intermediates (e.g. full frequency-curve arrays) that only existed
        to feed an aggregation and aren't needed by visualization/export.
        """
        for i, function in enumerate(self.ordered_funcs):
            if self.ordered_func_names[i] in self.unordered_aggregate_func_names:
                function(self.windows, self.aggregate_results, self.config, self.image_data, **self.analysis_kwargs)

        for attr in self.analysis_kwargs.get('aggregate_evict', []):
            for window in self.windows:
                if hasattr(window.results, attr):
                    delattr(window.results, attr)

    def compute_single_window(self):
        """Define a single window that contains all parametric map windows for analysis, capturing the entire segmentation.
        Perform analysis on this full segmentation window.
        """
        min_ax = min([window.ax_min for window in self.windows])
        max_ax = max([window.ax_max for window in self.windows])
        min_lat = min([window.lat_min for window in self.windows])
        max_lat = max([window.lat_max for window in self.windows])
        if self.image_data.bmode.ndim == 3:
            min_cor = min([window.cor_min for window in self.windows])
            max_cor = max([window.cor_max for window in self.windows])
        
        self.single_window = Window()
        self.single_window.lat_min = min_lat
        self.single_window.lat_max = max_lat
        self.single_window.ax_min = min_ax
        self.single_window.ax_max = max_ax
        if self.image_data.bmode.ndim == 3:
            self.single_window.cor_min = min_cor
            self.single_window.cor_max = max_cor
        
        self.compute_window_vals(self.single_window, full_segmentation=True)
