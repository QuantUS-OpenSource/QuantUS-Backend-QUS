import numpy as np
from pathlib import Path
from scipy.signal import hilbert

from ....data_objs.image import UltrasoundRfImage
from ..transforms import scanConvert
from .parser import read_f2, phased_sector_geometry


def _rf_to_bmode(rf: np.ndarray, dynamic_range: float) -> np.ndarray:
    """Log-compressed envelope scaled to 0-255. rf is [..., samples, lines]."""
    with np.errstate(divide="ignore"):
        env_db = 20 * np.log10(np.abs(hilbert(rf, axis=-2)))
    vmax = np.max(env_db[np.isfinite(env_db)])
    env_db = np.clip(np.nan_to_num(env_db, neginf=vmax - dynamic_range), vmax - dynamic_range, vmax)
    return (env_db - (vmax - dynamic_range)) * (255 / dynamic_range)


class EntryClass(UltrasoundRfImage):
    """
    Loader for FUJIFILM VisualSonics Vevo F2 B-mode RF exports.

    Select the <base>.rf.bmode (2D cine) or <base>.rf.3d.bmode (3D sweep) file; the matching
    <base>.rf.xml must sit next to it. Frames of either file are treated as a 2D frame stack
    (for a 3D sweep each frame is one elevational slice), and the frame to analyse is chosen
    at segmentation time, as in readF2.m / MainScript.m.
    """
    # RF exports only: .raw.bmode / .raw.3d.bmode (non-RF B-mode exports) must not match.
    extensions = [".rf.bmode", ".rf.3d.bmode"]
    folder_patterns = ["*.rf.bmode", "*.rf.3d.bmode"]  # a phantom folder: every RF acquisition in it
    spatial_dims = 2
    gui_kwargs = ['speed_of_sound', 'ref_frame_idx', 'dynamic_range']
    cli_kwargs = []
    default_gui_kwarg_vals = ['1540', '0', '50']  # str because parsed from GUI
    default_cli_kwarg_vals = []

    def __init__(self, scan_path: str, phantom_path: str, **kwargs):
        """
        Args:
            scan_path (str): Path to the scan .rf.bmode / .rf.3d.bmode file.
            phantom_path (str | list[str]): Reference phantom .rf.bmode / .rf.3d.bmode file(s) and/or
                folder(s) (searched recursively). Every frame of every file goes into phantom_rf_frames.
            **kwargs:
                speed_of_sound (float): m/s, used to derive the sampling frequency from the
                    depth axis (default 1540).
                ref_frame_idx (int): 0-based frame of the first phantom file kept as phantom_rf_data
                    (single-frame users, e.g. the spectrum checker); default 0.
                dynamic_range (float): B-mode display dynamic range in dB (default 50).
        """
        super().__init__(scan_path, phantom_path)
        for p in [scan_path, *self.phantom_paths]:
            if not str(p).lower().endswith(tuple(self.extensions)):
                raise ValueError(f"{Path(p).name} is not a Vevo F2 RF export: select a "
                                 f"{' or '.join(self.extensions)} file (not .raw.bmode / .raw.3d.bmode).")

        c = float(kwargs.get('speed_of_sound', 1540))
        ref_frame_idx = int(kwargs.get('ref_frame_idx', 0))
        dynamic_range = float(kwargs.get('dynamic_range', 50))

        rf, axial, lateral, fs, params = read_f2(scan_path, c, frames=None)
        # Every frame of every reference file goes into the averaged reference spectrum.
        ref_frames, ref_params = [], None
        for p in self.phantom_paths:
            ref_rf, _, _, ref_fs, params_p = read_f2(p, c, frames=None)
            if not np.isclose(fs, ref_fs, rtol=1e-3):
                raise ValueError(f"Scan ({fs:.3f} MHz) and phantom {Path(p).name} ({ref_fs:.3f} MHz) sampling "
                                 "frequencies differ; acquire the phantom with the same depth settings.")
            if ref_frames and ref_rf.shape[1:] != ref_frames[0].shape[1:]:
                raise ValueError(f"Reference phantom {Path(p).name} has frames of shape {ref_rf.shape[1:]}, but "
                                 f"{Path(self.phantom_paths[0]).name} has {ref_frames[0].shape[1:]}; "
                                 "all reference files must use the same probe and depth settings.")
            ref_frames.append(ref_rf)
            ref_params = ref_params or params_p

        self.rf_data = rf                    # [frames, samples, lines]
        self.phantom_rf_frames = np.concatenate(ref_frames, axis=0)  # [n_ref_frames, samples, lines]
        self.phantom_rf_data = ref_frames[0][ref_frame_idx]          # [samples, lines]
        self.dynamic_range = dynamic_range
        self.bmode = _rf_to_bmode(rf, dynamic_range)
        self.axial_res = float(axial[1] - axial[0])  # mm/pix

        # Vevo F2-specific metadata, kept for downstream use (e.g. config loaders / scripts)
        self.sampling_frequency = fs * 1e6  # Hz
        self.speed_of_sound = c
        self.axial = axial
        self.lateral = lateral
        self.f2_params = params
        self.phantom_f2_params = ref_params

        if params.array_type == 'phased':
            tilt, width, r_min, r_max = phased_sector_geometry(params, axial)
            self.tilt = tilt
            self.width = width
            # scanConvert takes depths in metres (same convention as the Clarius loader)
            self.start_depth = r_min / 1000
            self.end_depth = r_max / 1000
            # Angular lines: use the arc length at mid-depth as the lateral pixel size
            self.lateral_res = float(np.deg2rad(width / (rf.shape[2] - 1)) * (r_min + r_max) / 2)

            sc_first, h_cm, w_cm = scanConvert(self.bmode[0], width, tilt,
                                               self.start_depth, self.end_depth, desiredHeight=500)
            self.sc_bmode = self._scan_convert(self.bmode)
            self.xmap = sc_first.xmap
            self.ymap = sc_first.ymap
            self.sc_axial_res = h_cm * 10 / sc_first.scArr.shape[0]
            self.sc_lateral_res = w_cm * 10 / sc_first.scArr.shape[1]
        else:
            self.lateral_res = float(lateral[1] - lateral[0])  # mm/pix

    def _scan_convert(self, bmode: np.ndarray) -> np.ndarray:
        """Scan-converted frames of a phased-array (sector) B-mode stack."""
        return np.array([scanConvert(frame, self.width, self.tilt, self.start_depth, self.end_depth,
                                     desiredHeight=500)[0].scArr for frame in bmode])

    def bmode_from_rf(self, rf: np.ndarray):
        """(bmode, sc_bmode) of an RF stack shaped like rf_data, as at loading (e.g. after an RF band-pass:
        image_loading.rf_bandpass). sc_bmode is None for a linear array."""
        bmode = _rf_to_bmode(np.asarray(rf), self.dynamic_range)
        return bmode, (self._scan_convert(bmode) if self.f2_params.array_type == 'phased' else None)
