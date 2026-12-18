# Standard Library Imports
from __future__ import annotations

# Third-Party Library Imports
import logging
import os
from pathlib import Path

# Local Module Imports
from ....data_objs.image import UltrasoundRfImage
import numpy as np

from .parser import ClariusTarUnpacker, clariusRfParserWrapper, clariusRfPhantomParser, clarius_settings_mismatches

class EntryClass(UltrasoundRfImage):
    """
    Class for Clarius RF image data.
    This class is used to parse RF data from Clarius ultrasound machines.
    Supports both raw RF files and compressed .tar files.
    """
    extensions = [".raw", ".tar"]  # Clarius RF files can be raw or tar compressed
    folder_patterns = ["*rf.raw", "*.tar"]  # a phantom folder: every capture (one rf.raw per capture folder, or .tar)
    spatial_dims = 2  # Clarius data can be 3D but we extract 2D frames
    gui_kwargs = []                     # nothing to set in the GUI (TGC removed, probe orientation from the probe)
    default_gui_kwarg_vals = []
    cli_kwargs = ['visualize', 'use_tgc', 'probe_at_bottom']
    default_cli_kwarg_vals = ['False', 'False', 'auto']  # str because parsed from CLI

    def __init__(self, scan_path: str, phantom_path: str, **kwargs):
        """Initialize the Clarius RF loader.
        
        Args:
            scan_path (str): Path to the scan RF file (.raw or .tar)
            phantom_path (str | list[str]): Reference phantom RF file(s) (.raw or .tar) and/or folder(s);
                a folder is searched recursively for every capture (*rf.raw, *.tar).
                Every frame of every file goes into phantom_rf_frames (averaged reference spectrum).
            **kwargs:
                visualize (bool): Whether to visualize the data in the terminal after extraction.
                use_tgc (bool): Keep the scanner's TGC in the RF (default False: each frame's RF is divided by
                    the gain curve applied to it: rf.yml's curve with auto gain off, rf.tgc.yml's per-frame curves
                    with it on). Every QUS parameter is computed on rf_data, so on TGC-removed RF by default.
                    The B-mode (bmode / sc_bmode) does not depend on it: it is the scanner's own (env.raw) when
                    the capture has one, else made from the RF as recorded.
                probe_at_bottom (bool | str): Show the scan-converted image with the probe at the bottom (flipped
                    top to bottom, left / right as on the Clarius display), as endocavity images are read. "Auto" (default): on for curved probes of radius
                    <= 15 mm (the endocavity probe). Display only: the RF data and the analysis are unchanged.
        """
        super().__init__(scan_path, phantom_path)

        visualize = kwargs.get('visualize', False)
        use_tgc = kwargs.get('use_tgc', False)
        if isinstance(use_tgc, str):
            use_tgc = use_tgc.strip().lower() in ("true", "yes", "1", "on")
        probe_at_bottom = kwargs.get('probe_at_bottom', 'auto')

        # Validate file extensions
        scan_path = Path(scan_path)
        assert scan_path.suffix in self.extensions, f"Scan file must end with {self.extensions}"
        for p in self.phantom_paths:
            assert Path(p).suffix in self.extensions, f"Phantom file must end with {self.extensions}: {p}"

        # Handle tar files if provided and get extracted folder paths
        scan_raw_dir = self._handle_tar_file(str(scan_path))
        phantom_raw_dirs = [self._handle_tar_file(p) for p in self.phantom_paths]
        phantom_raw_dir = phantom_raw_dirs[0]
                
        # Parse the data using the Clarius parser
        imgData, imgInfo, refData, refInfo, scanConverted = clariusRfParserWrapper(
            os.path.dirname(scan_raw_dir),
            os.path.dirname(phantom_raw_dir),
            visualize=visualize,
            use_tgc=use_tgc,
            probe_at_bottom=probe_at_bottom
        )
        
        # Set the required attributes
        frame_idx = kwargs.get('ref_frame_idx', 0)
        
        # Extract the frame and ensure correct orientation
        self.rf_data = imgData.rf  # Shape will be (frames, axial, lateral)
        self.phantom_rf_data = refData.rf[frame_idx]

        # Sampling frequency from the scan's rf.yml (Hz); every reference capture must match it.
        self.sampling_frequency = float(imgInfo.samplingFrequency)
        self._check_phantom_sampling_frequency(self.phantom_paths[0], refInfo.samplingFrequency)

        # The gain removed from each frame's RF, dB per RF sample: (frames, samples) for rf_data and for
        # phantom_rf_frames (None: nothing removed, use_tgc). The GUI puts it back for what was tuned on RF as
        # recorded (vessel guide, liver capsule, speckle size); the QUS parameters use the RF without it.
        self.rf_tgc_db = getattr(imgData, "rfGainDb", None)
        ref_gains = [getattr(refData, "rfGainDb", None)]
        self.tgc_source = getattr(imgData, "tgcSource", "")
        self.phantom_tgc_source = getattr(refData, "tgcSource", "")

        # Every frame of every reference file, for the averaged reference spectrum.
        ref_frames = [np.asarray(refData.rf)]
        for p, raw_dir in zip(self.phantom_paths[1:], phantom_raw_dirs[1:]):
            extra_data, extra_info = clariusRfPhantomParser(os.path.dirname(raw_dir), visualize=visualize,
                                                            use_tgc=use_tgc, probe_at_bottom=probe_at_bottom)
            self._check_phantom_sampling_frequency(p, extra_info.samplingFrequency)
            extra = np.asarray(extra_data.rf)
            if extra.shape[1:] != ref_frames[0].shape[1:]:
                raise ValueError(f"Reference phantom {Path(p).name} has frames of shape {extra.shape[1:]}, but "
                                 f"{Path(self.phantom_paths[0]).name} has {ref_frames[0].shape[1:]}; "
                                 "all reference files must use the same probe and depth settings.")
            ref_frames.append(extra)
            ref_gains.append(getattr(extra_data, "rfGainDb", None))
        self.phantom_rf_frames = np.concatenate(ref_frames, axis=0)  # (n_frames, samples, lines)
        self.phantom_tgc_db = (None if any(g is None for g in ref_gains)
                               else np.concatenate([np.asarray(g) for g in ref_gains], axis=0))
        # acquisition settings that differ between the sample and the references (scan_loading_step asks to confirm)
        try:
            self.reference_mismatches = clarius_settings_mismatches(scan_raw_dir, phantom_raw_dirs)
        except Exception as e:   # e.g. no / several / malformed rf.yml: not a mismatch; the shape check still runs
            logging.warning(f"Could not compare the sample and reference acquisition settings (rf.yml): {e}")
            self.reference_mismatches = []
        self.bmode = imgData.bMode
        # the B-mode is on the RF grid (frames, samples, lines), 0-255: the scanner's env.raw ("env") or made from
        # the RF as recorded ("rf"); the GUI shows it instead of making one from rf_data
        self.bmode_on_rf_grid = True
        self.bmode_source = getattr(imgData, "bModeSource", "")
        
        # rf.yml acquisition geometry (probe radius / pitch, imaging depth, delay samples, ...)
        self.clarius_acquisition = dict(getattr(imgInfo, "acquisition", {}) or {})

        # Calculate resolutions
        self.axial_res = imgInfo.yResRF  # Use the RF resolution directly
        self.lateral_res = imgInfo.xResRF
        
        # Scan conversion data if necessary
        if scanConverted:
            self.sc_bmode = imgData.scBmode if imgData.scBmode is not None else None
            self.sc_axial_res = imgInfo.axialRes
            self.sc_lateral_res = imgInfo.lateralRes
            self.xmap = imgData.scBmodeStruct.xmap
            self.ymap = imgData.scBmodeStruct.ymap
            self.tilt = imgInfo.tilt1
            self.width = imgInfo.width1
            self.start_depth = imgInfo.startDepth1
            self.end_depth = imgInfo.endDepth1
            
    def _check_phantom_sampling_frequency(self, phantom_path: str, phantom_fs: float) -> None:
        if not np.isclose(phantom_fs, self.sampling_frequency, rtol=1e-3):
            raise ValueError(f"Reference phantom {Path(phantom_path).name} was sampled at {phantom_fs / 1e6:g} MHz "
                             f"but the scan at {self.sampling_frequency / 1e6:g} MHz (from rf.yml); "
                             "acquire the phantom with the same probe and settings.")

    def _handle_tar_file(self, file_path: str) -> str:
        """Handle tar file extraction if needed.
        
        Args:
            file_path (str): Path to the file to check
            
        Returns:
            str: Path to the raw file (either original path if raw or extracted path if tar)
        """
        if Path(file_path).suffix == '.tar':
            # Extract the tar file
            unpacker = ClariusTarUnpacker(file_path, extraction_mode='single_tar')
            
            # Get the extracted folder path
            extracted_folder = os.path.join(
                os.path.dirname(file_path),
                f"{Path(file_path).stem}_extracted"
            )
            
            # Find the rf.raw file in the extracted folder
            for root, _, files in os.walk(extracted_folder):
                for file in files:
                    if file.endswith('rf.raw'):
                        return os.path.join(root, file)
            
            raise FileNotFoundError(f"No rf.raw file found in extracted folder: {extracted_folder}")
        
        return file_path