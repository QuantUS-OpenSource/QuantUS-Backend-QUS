from typing import Tuple
from pathlib import Path
from abc import ABC, abstractmethod

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

from .analysis import ParamapAnalysisBase
from ..image_loading.utc_loaders.transforms import scanConvert, scanConvert3dVolumeSeries

class ParamapDrawingBase(ABC):
    """Facilitate parametric map visualizations of ultrasound images.
    """
    
    def __init__(self, analysis_obj: ParamapAnalysisBase, **kwargs):
        # Cmap library
        summer_cmap = plt.get_cmap("summer")
        summer_cmap = [summer_cmap(i)[:3] for i in range(summer_cmap.N)]
        winter_cmap = plt.get_cmap("winter")
        winter_cmap = [winter_cmap(i)[:3] for i in range(winter_cmap.N)]
        autumn_cmap = plt.get_cmap("autumn")  # Fixed typo in "autunm"
        autumn_cmap = [autumn_cmap(i)[:3] for i in range(autumn_cmap.N)]
        spring_cmap = plt.get_cmap("spring")
        spring_cmap = [spring_cmap(i)[:3] for i in range(spring_cmap.N)]
        cool_cmap = plt.get_cmap("cool")
        cool_cmap = [cool_cmap(i)[:3] for i in range(cool_cmap.N)]
        hot_cmap = plt.get_cmap("hot")
        hot_cmap = [hot_cmap(i)[:3] for i in range(hot_cmap.N)]
        bone_cmap = plt.get_cmap("bone")
        bone_cmap = [bone_cmap(i)[:3] for i in range(bone_cmap.N)]
        copper_cmap = plt.get_cmap("copper")
        copper_cmap = [copper_cmap(i)[:3] for i in range(copper_cmap.N)]
        jet_cmap = plt.get_cmap("jet")
        jet_cmap = [jet_cmap(i)[:3] for i in range(jet_cmap.N)]
        self.cmaps = [np.array(plt.get_cmap("viridis").colors), np.array(plt.get_cmap("magma").colors),
                    np.array(plt.get_cmap("plasma").colors), np.array(plt.get_cmap("inferno").colors),
                    np.array(plt.get_cmap("cividis").colors), np.array(summer_cmap),
                    np.array(winter_cmap), np.array(autumn_cmap), np.array(spring_cmap),
                    np.array(cool_cmap), np.array(hot_cmap), np.array(bone_cmap), np.array(copper_cmap),
                    np.array(jet_cmap)]
        self.cmap_names = ["viridis", "magma", "plasma", "inferno", "cividis", "summer", "winter", "autumn",
                        "spring", "cool", "hot", "bone", "copper", "jet"]
        
        self.analysis_obj = analysis_obj
        self.paramaps = []
        self.windowed_paramap_mask = []
        self.legend_paramaps = []
        
        assert len(self.analysis_obj.windows), "No analyzed windows to visualize"
        self.window_idx_map = np.zeros_like(self.analysis_obj.image_data.bmode, dtype=int)
        for i, window in enumerate(self.analysis_obj.windows):
            if window.cor_min == -1:
                self.window_idx_map[window.ax_min: window.ax_max+1, window.lat_min: window.lat_max+1
                                    ] = i+1
            else:
                self.window_idx_map[window.cor_min: window.cor_max+1, window.lat_min: window.lat_max+1, window.ax_min: window.ax_max+1
                                    ] = i+1
                
        if self.analysis_obj.image_data.sc_bmode is not None:
            image_data = self.analysis_obj.image_data
            if image_data.sc_bmode.ndim == 2:
                self.sc_window_idx_map = np.array(scanConvert(self.window_idx_map, image_data.width,
                                                    image_data.tilt, image_data.start_depth,
                                                    image_data.end_depth, desiredHeight=image_data.sc_bmode.shape[0])[0].scArr,
                                                  dtype=int)
            elif image_data.sc_bmode.ndim == 3:
                self.sc_window_idx_map = np.array(scanConvert3dVolumeSeries(self.window_idx_map, image_data.sc_params_3d, scale=False, interp='nearest', normalize=False)[0],
                                                  dtype=int)
            else:
                raise NotImplementedError("Scan conversion only implemented for 2D and 3D data.")
            
        
    def paramap_display(self) -> str:
        """How overlapping windows are drawn (visualization kwarg "paramap_display"):
        "average" (default): every pixel shows the mean of the values of all windows covering it (2D);
        "window": every pixel shows the value of one window covering it (the last one drawn)."""
        mode = str(getattr(self, "kwargs", {}).get("paramap_display", "average")).strip().lower()
        if mode not in ("average", "window"):
            raise ValueError(f'paramap_display must be "average" or "window", got "{mode}"')
        return mode

    def average_paramap(self, param: str) -> np.ndarray:
        """(samples, A-lines) RF-grid map: each pixel = mean of the values of the windows covering it (NaN-valued
        windows add nothing; NaN where no window with a value covers the pixel)."""
        shape = np.asarray(self.analysis_obj.image_data.bmode).shape
        total = np.zeros(shape)
        count = np.zeros(shape)
        for window in self.analysis_obj.windows:
            val = getattr(window.results, param)
            if val is None or not np.isfinite(val):
                continue
            sl = (slice(window.ax_min, window.ax_max + 1), slice(window.lat_min, window.lat_max + 1))
            total[sl] += val
            count[sl] += 1
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(count > 0, total / count, np.nan)

    def _scan_convert_map(self, rf_map: np.ndarray) -> np.ndarray:
        """RF-grid float map -> scan-converted (same nearest-sample lookup as the window index map); NaN outside."""
        image_data = self.analysis_obj.image_data
        convert = lambda arr: np.asarray(scanConvert(arr, image_data.width, image_data.tilt, image_data.start_depth,
                                                     image_data.end_depth,
                                                     desiredHeight=image_data.sc_bmode.shape[0])[0].scArr, float)
        inside = convert(np.isfinite(rf_map).astype(float)) > 0.5
        sc = convert(np.nan_to_num(rf_map, nan=0.0))
        return np.where(inside, sc, np.nan)

    @staticmethod
    def _value_range(param: str, analysis_obj, values) -> Tuple[float, float]:
        """Colour range: the parameter's fixed range (visualizations/paramap/display.py), else its own values'."""
        from ..visualizations.paramap.display import value_range   # lazy: display lives beside the framework
        return value_range(param, analysis_obj, values)

    def _legend(self, cmap: list, min_val: float, max_val: float, unit: str = "") -> plt.Figure:
        fig, ax = plt.subplots(figsize=(2, 10))
        if unit:
            ax.set_title(unit, fontsize=14)
        gradient = np.linspace(0, 1, len(cmap)).reshape(-1, 1)
        ax.imshow(gradient, aspect='auto', cmap=mpl.colors.ListedColormap(cmap))
        ax.set_yticks(np.linspace(0, len(cmap), 6))
        ax.set_yticklabels([f"{np.round(min_val + i*((max_val-min_val)/5), 2)}"
                            for i in np.linspace(0, 5, 6)])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_visible(False)
        ax.set_xticks([])
        ax.invert_yaxis()
        return fig

    def _draw_average_paramap(self, param: str, cmap: list) -> Tuple[np.ndarray, plt.Figure, np.ndarray, np.ndarray]:
        """draw_paramap's outputs for the "average" display (2D)."""
        rf_map = self.average_paramap(param)
        numerical_paramap = (self._scan_convert_map(rf_map) if self.analysis_obj.image_data.sc_bmode is not None
                             else rf_map).astype(np.float32)
        windowed_paramap_mask = np.isfinite(numerical_paramap)
        vals = numerical_paramap[windowed_paramap_mask]
        min_val, max_val = self._value_range(param, self.analysis_obj, vals)   # values outside: the end colours
        colored_paramap = np.zeros(numerical_paramap.shape + (4,), dtype=np.uint8)
        if vals.size:
            n = len(cmap) - 1
            ix = (np.full(vals.shape, n // 2) if max_val == min_val
                  else np.clip(((vals - min_val) / (max_val - min_val) * n).astype(int), 0, n))
            colored_paramap[windowed_paramap_mask, :3] = (np.asarray(cmap)[ix] * 255).astype(np.uint8)
            colored_paramap[windowed_paramap_mask, 3] = 255
        legend = self._legend(cmap, min_val, max_val, self._unit(param))
        return colored_paramap, legend, numerical_paramap, windowed_paramap_mask

    @staticmethod
    def _unit(param: str) -> str:
        from ..visualizations.paramap.display import display_for
        return display_for(param).unit

    def draw_paramap(self, param: str, cmap: list) -> Tuple[np.ndarray, plt.Figure, np.ndarray, np.ndarray]:
        """Draws RGB parametric map for parameter with a specified colormap and get the legend.
        Overlapping windows: see paramap_display ("average" by default for 2D).
        """
        assert hasattr(self.analysis_obj.windows[0].results, param), "Given parameter cannot be found in results"
        if self.paramap_display() == "average" and np.asarray(self.analysis_obj.image_data.bmode).ndim == 2:
            return self._draw_average_paramap(param, cmap)
        
        param_vals = []
        for window in self.analysis_obj.windows:
            param_val = getattr(window.results, param)
            param_vals.append(param_val)
        # colour range from the finite values: NaN windows (not computed there) are skipped below, and a NaN first
        # value would otherwise make Python's min/max NaN and blank the whole map
        min_val, max_val = self._value_range(param, self.analysis_obj, param_vals)
         
        idx_map = self.window_idx_map if self.analysis_obj.image_data.sc_bmode is None else self.sc_window_idx_map
        window_points = np.transpose(np.where(idx_map > 0))
        colored_paramap = np.zeros(idx_map.shape + (4,), dtype=np.uint8); numerical_paramap = np.full(idx_map.shape, np.nan, dtype=np.float32)
        windowed_paramap_mask = np.zeros(idx_map.shape, dtype=bool)
        skipped_indices = []
        for point in window_points:
            if int(np.round(idx_map[tuple(point)])) in skipped_indices:
                continue
            window = self.analysis_obj.windows[int(np.round(idx_map[tuple(point)])-1)]
            try:
                color_ix = int(np.clip((255 / (max_val-min_val))*(getattr(window.results, param)-min_val), 0, 255)
                               ) if min_val != max_val else 125
            except (ValueError, OverflowError):
                print(f"Parameter '{param}' not computed properly for window {int(np.round(idx_map[tuple(point)]))}. Skipping...")
                skipped_indices.append(int(np.round(idx_map[tuple(point)])))
                continue
            numerical_paramap[tuple(point)] = getattr(window.results, param)
            windowed_paramap_mask[tuple(point)] = True
            colored_paramap[tuple(point)][:3] = (np.array(cmap[color_ix])*255).astype(np.uint8)
            colored_paramap[tuple(point)][3] = 255
            
        # Plot the paramap legend
        legend = self._legend(cmap, min_val, max_val, self._unit(param))
        return colored_paramap, legend, numerical_paramap, windowed_paramap_mask

    @abstractmethod
    def export_visualizations(self):
        """Used to specify which visualizations to export and where.
        """
        pass
