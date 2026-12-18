# Standard Library Imports
import glob
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Tuple

# Third-Party Library Imports
import matplotlib.pyplot as plt
import numpy as np
import yaml
from scipy.interpolate import interp1d
from scipy.signal import hilbert
from tqdm import tqdm

# Local Module Imports
from .objects import DataOutputStruct, InfoStruct
from ..transforms import scanConvert

# probe_at_bottom "auto": curved probes up to this radius are endocavity probes, shown with the probe at the bottom
# (Clarius endocavity: radius 10 mm; the C3 is 45 mm)
ENDOCAVITY_MAX_RADIUS_MM = 15.0


# ---------------------------------------------------------------- TGC and the scanner's B-mode
# Clarius raw data (github.com/clariusdev/research, docs/raw-data-format.md): rf.yml's "tgc" is "the nominal TGC
# curve"; with auto gain on, each frame's own curve is in <timestamp>_rf.tgc.yml (and the B-mode's in
# env.tgc.yml), "keyed by the frame timestamp that matches the .raw timestamps". rf.yml and env.yml each say
# whether auto gain was on for their own data, and they can differ (B-mode auto gain on, RF off), so the RF's gain
# comes from rf.yml / rf.tgc.yml only, never from env.tgc.yml. Between the listed depths the gain is taken as
# linear in dB, and constant above the first point and below the last (Clarius does not document the shape).
_NUM = r"[-+]?\d+(?:\.\d+)?"


def parse_tgc_points(value) -> list:
    """[(depth mm, gain dB), ...] sorted by depth, from a TGC curve as rf.yml / *.tgc.yml give it: a list of
    '{ 0.00mm, 5.00dB }' entries (YAML reads each as a dict with those two keys) or a string of them. Signs are
    kept ('-6.70dB')."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        pieces = [" ".join(str(k) for k in e) if isinstance(e, dict) else str(e) for e in value]
    elif isinstance(value, dict):
        pieces = [f"{k} {v}" for k, v in value.items()]
    else:
        pieces = re.findall(r"\{([^}]*)\}", str(value)) or [str(value)]
    points = []
    for p in pieces:
        d, g = re.search(rf"({_NUM})\s*mm", p), re.search(rf"({_NUM})\s*dB", p)
        if d and g:
            points.append((float(d.group(1)), float(g.group(1))))
    return sorted(points)


def read_tgc_per_frame(path) -> dict:
    """{timestamp: [(depth mm, gain dB), ...]} from a per-frame TGC file (<timestamp>_rf.tgc.yml / env.tgc.yml):
    'timestamp: N' followed by its curve ('- { 25.00mm, -0.92dB }' lines, or '{ ... }{ ... }' on one line). A
    timestamp with no points gets an empty list (the caller uses the previous frame's curve)."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    out = {}
    for block in re.split(r"(?m)^\s*timestamp\s*:", text)[1:]:
        m = re.match(r"\s*(\d+)", block)
        if m:
            out[int(m.group(1))] = parse_tgc_points(re.findall(r"\{([^}]*)\}", block[m.end():]))
    return out


def gain_curve_db(points: list, depth_mm: np.ndarray) -> np.ndarray:
    """A TGC curve (parse_tgc_points) at every depth: linear in dB between the points, constant beyond them."""
    if not points:
        return np.zeros(len(depth_mm))
    d, g = np.array(points, dtype=float).T
    return np.interp(depth_mm, d, g)


def auto_gain_on(value) -> bool:
    """rf.yml / env.yml "auto gain": YAML reads on / off as True / False; also accept the words."""
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("on", "true", "yes", "1")


def read_clarius_raw(path) -> tuple:
    """(header, timestamps (frames,), data (lines, samples, frames)) of a Clarius .raw file (5-field uint32 header
    id / frames / lines / samples / sample size, then per frame a uint64 timestamp and the data). 1-byte samples
    (env.raw, 8-bit B-mode) are uint8, 2-byte ones int16."""
    with open(path, "rb") as f:
        hdr = dict(zip(("id", "frames", "lines", "samples", "samplesize"), np.fromfile(f, "<u4", 5).tolist()))
        frames, lines, samples, size = hdr["frames"], hdr["lines"], hdr["samples"], hdr["samplesize"]
        dtype = {1: np.uint8, 2: "<i2"}.get(size)
        if dtype is None:
            raise ValueError(f"{Path(path).name}: unsupported sample size {size} bytes")
        rec = np.dtype([("ts", "<u8"), ("data", dtype, (lines, samples))])
        recs = np.fromfile(f, rec, frames)
    if len(recs) != frames:
        raise ValueError(f"{Path(path).name}: {len(recs)} of the {frames} frames in the header could be read")
    return hdr, recs["ts"].astype(np.int64), np.moveaxis(recs["data"], 0, -1)


def nearest_frames(timestamps: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """For each target timestamp, the index of the nearest one in timestamps."""
    ts = np.asarray(timestamps, dtype=np.int64)
    order = np.argsort(ts)
    s = ts[order]
    i = np.clip(np.searchsorted(s, targets), 1, len(s) - 1) if len(s) > 1 else np.zeros(len(targets), int)
    if len(s) > 1:
        i = np.where(np.abs(s[i - 1] - targets) <= np.abs(s[i] - targets), i - 1, i)
    return order[i]

# Logging setup
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logging.disable(logging.INFO)


# tar file unpacker    
###################################################################################  
class ClariusTarUnpacker():
    """
    A class for extracting and processing `.tar` archives containing `.lzo` and `.raw` files.
    
    Attributes:
        tar_files_path (str): The path to the directory containing `.tar` files.
        extraction_mode (str): Extraction mode - either "single" or "multiple".
        lzo_py_file_path (str): Path to the LZO executable for decompression (Windows only).
    """
    ###################################################################################
    
    def __init__(self, path: str, extraction_mode: str) -> None:  
        """
        Initializes the ClariusTarUnpacker class and starts the extraction process.
        
        Args:
            tar_files_path (str): The directory containing `.tar` files.
            extraction_mode (str): Mode of extraction - "single" or "multiple".
        
        Raises:
            ValueError: If `extraction_mode` is not "single" or "multiple".
        """
        
        self.path = path
        self.extraction_mode = extraction_mode
        
        # Using lzop.py file from the local directory
        self.lzo_py_file_path = os.path.join(os.path.dirname(__file__), 'lzop.py')
        
        # single tar extraction attibutes
        self.single_tar_extraction: bool = None
        self.tar_path: str = None
        
        if self.extraction_mode == "single_sample":
            """Extracts data from a single sample containing multiple tar files.
            The provided path should point to a directory containing multiple tar files. 
            Each tar file within this directory will be processed sequentially, 
            extracting its contents into the appropriate output location."""
            if self.check_input_path():
                self.__run_single_sample_extraction()

        elif self.extraction_mode == "multiple_samples":
            """Processes multiple samples, where each sample is a separate directory 
            that potentially contains multiple tar files. The given path should be a 
            directory containing multiple subdirectories, each representing an individual 
            sample. Each subdirectory is processed independently, extracting the tar files 
            within it."""
            if self.check_input_path():
                self.__run_multiple_samples_extraction()

        elif self.extraction_mode == "single_tar":
            """Extracts data from a single tar file.
            The provided path should point directly to a single tar file. The file 
            will be extracted to a designated output directory, maintaining its internal 
            structure. This mode is useful when processing a standalone tar file rather 
            than multiple files in a batch."""
            if self.check_input_path():
                self.__run_single_tar_extraction()

        else:
            """Handles invalid extraction modes by raising an error."""
            raise ValueError(f"Invalid mode: {self.extraction_mode}")
        
    ###################################################################################
        
    def __repr__(self):
        """
        Returns a string representation of the object.

        This method provides a developer-friendly representation of the instance,
        typically including key attributes for debugging purposes.

        Returns:
            str: A string representation of the instance.
        """

        return f"{self.__class__.__name__}"

    ###################################################################################
    
    def __run_single_sample_extraction(self):
        """Runs the extraction process for a single directory."""
        self.extract_tar_files()
        self.set_path_of_extracted_folders()
        self.convert_env_tgc_to_env_tgc_yml()
        self.set_path_of_lzo_files_inside_extracted_folders()
        self.read_lzo_files()
        self.set_path_of_raw_files_inside_extracted_folders()
        self.delete_hidden_files_in_extracted_folders()

    ###################################################################################

    def __run_multiple_samples_extraction(self):
        """Extracts data from all directories inside `self.path`."""
        try:
            # Retrieve all subdirectory paths
            folder_paths = [
                os.path.join(self.path, folder)
                for folder in os.listdir(self.path)
                if os.path.isdir(os.path.join(self.path, folder))
            ]

            # Process each folder for data extraction
            for folder_path in folder_paths:
                self.path = folder_path  # Update path before extraction
                self.__run_single_sample_extraction()

        except Exception as e:
            logging.error(f"An error occurred while extracting data: {e}")

    ###################################################################################
    
    def __run_single_tar_extraction(self):
        """Handles extraction when a single tar file is provided."""
        self.single_tar_extraction = True
        self.tar_path = self.path
        self.path = self.get_folder_path_from_file_path(self.tar_path)
        self.__run_single_sample_extraction()
            
    ###################################################################################
        
    def extract_tar_files(self):
        """
        Extracts all non-hidden tar files in the specified sample folder.
        If `self.single_tar_extraction` is True, `self.path` should be a `.tar` file.
        """

        if not self.single_tar_extraction:
            # Ensure the given path is a directory
            if not os.path.isdir(self.path):
                logging.error(f"Path '{self.path}' is not a directory.")
                return

            for item_name in os.listdir(self.path):
                item_path = os.path.join(self.path, item_name)

                # Ignore hidden files
                if item_name.startswith('.'):
                    continue
                
                # Check if the item is a tar archive
                if os.path.isfile(item_path) and item_name.endswith('.tar') and tarfile.is_tarfile(item_path):
                    file_name = Path(item_name).stem
                    extracted_folder = os.path.join(self.path, f"{file_name}_extracted")
                    os.makedirs(extracted_folder, exist_ok=True)

                    try:
                        with tarfile.open(item_path, 'r') as tar:
                            tar.extractall(path=extracted_folder)
                            logging.info(f"Extracted '{item_name}' into '{extracted_folder}'")
                    except (tarfile.TarError, OSError) as e:
                        logging.error(f"Error extracting '{item_name}': {e}")

        elif self.single_tar_extraction:
            # Handle single tar extraction
            if os.path.isfile(self.tar_path) and self.tar_path.endswith('.tar') and tarfile.is_tarfile(self.tar_path):
                file_name = Path(self.tar_path).stem
                extracted_folder = os.path.join(os.path.dirname(self.tar_path), f"{file_name}_extracted")
                os.makedirs(extracted_folder, exist_ok=True)

                try:
                    with tarfile.open(self.tar_path, 'r') as tar:
                        tar.extractall(path=extracted_folder)
                        logging.info(f"Extracted '{self.tar_path}' into '{extracted_folder}'")
                except (tarfile.TarError, OSError) as e:
                    logging.error(f"Error extracting '{self.tar_path}': {e}")
            else:
                logging.error(f"Invalid tar file: '{self.tar_path}'")

    ###################################################################################
    
    def set_path_of_extracted_folders(self):
        """Finds and stores paths of extracted folders inside `self.path`."""
        logging.info("Searching for extracted folders...")

        # Find all directories containing 'extracted' in their name
        self.extracted_folders_path_list = [
            os.path.join(self.path, item)
            for item in os.listdir(self.path)
            if os.path.isdir(os.path.join(self.path, item)) and "extracted" in item
        ]

        # Log each extracted folder found
        for folder in self.extracted_folders_path_list:
            logging.info(f"Found extracted folder: {folder}")

        # Log summary
        logging.info(f"Total extracted folders found: {len(self.extracted_folders_path_list)}")
    
    ###################################################################################
    
    def convert_env_tgc_to_env_tgc_yml(self):
        """
        Renames the per-frame TGC files ending with 'env.tgc' / 'rf.tgc' (older captures) to '.tgc.yml' in the
        extracted folders (the RF's rf.tgc.yml is the one used for removing the RF's gain).
        """
        for folder in self.extracted_folders_path_list:
            for root, _, files in os.walk(folder):
                for file in files:
                    if file.endswith(('env.tgc', 'rf.tgc')):
                        new_file_name = file + '.yml'
                        old_file_path = os.path.join(root, file)
                        new_file_path = os.path.join(root, new_file_name)
                        if os.path.exists(new_file_path):
                            os.remove(new_file_path)
                            logging.info(f"Existing file {new_file_name} removed.") 
                        try:
                            os.rename(old_file_path, new_file_path)
                            logging.info(f"Renamed {file} to {new_file_name}")
                        except OSError as e:
                            logging.error(f"Error renaming {file} to {new_file_name}: {e}")
                        
    ###################################################################################

    def set_path_of_lzo_files_inside_extracted_folders(self):
        """Finds and stores paths of .lzo files inside extracted folders."""
        logging.info("Starting to search for LZO files inside extracted folders...")

        # Ensure extracted folders list is available
        if not self.extracted_folders_path_list:
            logging.warning("No extracted folders found. Please check the extracted folders path list.")
            return

        # Now search for .lzo files in the extracted folders
        lzo_files = []
        for folder in self.extracted_folders_path_list:
            for root, dirs, files in os.walk(folder):  # Walk through each extracted folder
                for file in files:
                    if file.endswith('.lzo'):
                        lzo_file_path = os.path.join(root, file)
                        lzo_files.append(lzo_file_path)
                        logging.info(f"Found LZO file: {lzo_file_path}")

        self.lzo_files_path_list = lzo_files  # Store the paths in the class attribute

        # Log the number of LZO files found
        logging.info(f"Total LZO files found: {len(lzo_files)}")
            
    ###################################################################################

    def read_lzo_files(self):
        """
        Detects the operating system and decompresses `.lzo` files accordingly.

        **Workflow:**
        1. Determines whether the system is Windows or macOS.
        2. Logs the detected operating system.
        3. If running on **Windows**:
            - Constructs the path to the LZO executable.
            - Checks if the executable exists.
            - Iterates through the `.lzo` files and decompresses them using `lzop.py`.
        4. If running on **macOS**:
            - Attempts to decompress `.lzo` files using the `lzop` command.
            - If `lzop` is missing, checks for Homebrew.
            - Installs `lzop` via Homebrew if necessary.
            - Decompresses `.lzo` files after ensuring `lzop` is installed.
        5. Logs successes and failures, handling potential errors like:
            - `FileNotFoundError`
            - `PermissionError`
            - `subprocess.CalledProcessError`
            - Other unexpected exceptions.

        **Returns:**
        - Logs the status of each decompression attempt.
        - Exits the program if `lzop` is missing on macOS and cannot be installed.
        """
        # Set self.os based on the platform
        os_name = platform.system().lower()           
        
        if 'windows' in os_name:
            self.os = "windows"
        elif 'darwin' in os_name:
            self.os = "mac"
        elif 'linux' in os_name:
            self.os = "linux"
        else:
            self.os = "unknown"
            
        logging.info(f'Detected operating system: {self.os}')
               
        if self.os == "windows":

            # Log the path being checked
            logging.info(f'Checking path for LZO executable: {self.lzo_py_file_path}')

            # Check if the executable exists
            if not os.path.isfile(self.lzo_py_file_path):
                logging.error(f'LZO executable not found: {self.lzo_py_file_path}')
                return

            for lzo_file_path in self.lzo_files_path_list:
                logging.info(f'Starting decompression for: {lzo_file_path}')
                try:
                    # Run the lzop command to decompress the LZO file
                    subprocess.run([self.lzo_py_file_path, '-d', lzo_file_path], check=True)
                    logging.info(f'Successfully decompressed: {lzo_file_path}')
                except subprocess.CalledProcessError as e:
                    #logging.error(f'Error decompressing {lzo_file_path}: {e}')
                    pass
                except PermissionError as e:
                    logging.error(f'Permission denied for {lzo_file_path}: {e}')
                except Exception as e:
                    logging.error(f'Unexpected error occurred with {lzo_file_path}: {e}')
                    
        elif self.os == "mac":
            for lzo_file_path in self.lzo_files_path_list:
                logging.info(f'Starting decompression for: {lzo_file_path}')
                try:
                    # Run the lzop command to decompress the LZO file
                    subprocess.run(['lzop', '-d', lzo_file_path], check=True)
                    logging.info(f'Successfully decompressed: {lzo_file_path}')
                except FileNotFoundError:
                    # check if homebrew is installed
                    brew_path = shutil.which("brew")
                    # if homebrew is not installed, tell the user to install it manually and exit 
                    if brew_path is None:
                        logging.error("Homebrew is required to install lzop. A description how to install Homebrew can be found in the README.md file.")
                        sys.exit()
                   
                    # install lzop using homebrew
                    subprocess.run(['brew', 'update'], check=True)
                    subprocess.run(['arch', '-arm64', 'brew', 'install', 'lzop'], check=True)
                    logging.info("Successfully installed lzop using Homebrew.")
                    # Run the lzop command to decompress the LZO file
                    subprocess.run(['lzop', '-d', lzo_file_path], check=True)
                    logging.info(f'Successfully decompressed: {lzo_file_path}')

                except subprocess.CalledProcessError as e:
                    logging.error(f'Error decompressing {lzo_file_path}: {e}')
                except PermissionError as e:
                    logging.error(f'Permission denied for {lzo_file_path}: {e}')
                except Exception as e:
                    logging.error(f'Unexpected error occurred with {lzo_file_path}: {e}')            
                    logging.error(f'Unexpected error occurred with {lzo_file_path}: {e}')    
                    
        elif self.os == "linux":
            for lzo_file_path in self.lzo_files_path_list:
                logging.info(f'Starting decompression for: {lzo_file_path}')
                try:
                    # Run the lzop command to decompress the LZO file
                    subprocess.run(['lzop', '-d', lzo_file_path], check=True)
                    logging.info(f'Successfully decompressed: {lzo_file_path}')
                except FileNotFoundError as e:
                    logging.error(f"lzop must be installed to decompress LZO files. Please install lzop and try again.")
                    sys.exit()

                except subprocess.CalledProcessError as e:
                    logging.error(f'Error decompressing {lzo_file_path}: {e}')
                except PermissionError as e:
                    logging.error(f'Permission denied for {lzo_file_path}: {e}')
                except Exception as e:
                    logging.error(f'Unexpected error occurred with {lzo_file_path}: {e}')            
                    logging.error(f'Unexpected error occurred with {lzo_file_path}: {e}')    

    ###################################################################################

    def set_path_of_raw_files_inside_extracted_folders(self):
        """Searches for .raw files inside extracted folders and stores their paths."""
        logging.info("Starting to search for RAW files inside extracted folders...")

        # Ensure extracted folders list is available
        if not self.extracted_folders_path_list:
            logging.warning("No extracted folders found. Please check the extracted folders path list.")
            return

        # Now search for .raw files in the extracted folders
        raw_files = []
        for folder in self.extracted_folders_path_list:
            for root, dirs, files in os.walk(folder):  # Walk through each extracted folder
                for file in files:
                    if file.endswith('.raw'):
                        raw_file_path = os.path.join(root, file)
                        raw_files.append(raw_file_path)
                        logging.info(f"Found RAW file: {raw_file_path}")

        self.raw_files_path_list = raw_files  # Store the paths in the class attribute

        # Log the number of RAW files found
        logging.info(f"Total RAW files found: {len(raw_files)}")

    ###################################################################################
    
    def delete_hidden_files_in_extracted_folders(self):
        """Deletes hidden files (starting with a dot) in extracted folders."""
        # Iterate through each extracted folder path
        for folder_path in self.extracted_folders_path_list:
            try:
                # List all files in the folder
                for filename in os.listdir(folder_path):
                    # Check if the file is hidden (starts with a dot)
                    if filename.startswith('.'):
                        file_path = os.path.join(folder_path, filename)
                        os.remove(file_path)  # Delete the hidden file
                        logging.info(f"Deleted hidden file: {file_path}")
            except Exception as e:
                logging.error(f"Error while deleting hidden files in {folder_path}: {e}")
          
    ###################################################################################
    @staticmethod
    def get_folder_path_from_file_path(file_path: str) -> str:
        """Returns the absolute directory path of the given file."""
        return os.path.dirname(os.path.abspath(file_path))
    
    ###################################################################################
    
    def check_input_path(self):
        """
        Validates the input path based on the specified extraction mode.

        This method checks whether the provided path exists and conforms to 
        the expected format for different extraction modes:

        - "single_sample": The path must be a directory containing at least 
        one `.tar` file.
        - "multiple_samples": The path must be a directory containing at least 
        one subdirectory.
        - "single_tar": The path must be a valid `.tar` file.

        Returns:
            bool: True if the path is valid for the specified extraction mode, 
                otherwise False with a warning message.
        """
        if not os.path.exists(self.path):
            logging.warning(f"The path '{self.path}' does not exist.")
            return False

        if self.extraction_mode == "single_sample":
            if not os.path.isdir(self.path):
                logging.warning(f"The path '{self.path}' is not a directory.")
                return False
            tar_files = [f for f in os.listdir(self.path) if f.endswith(".tar")]
            if not tar_files:
                logging.warning(f"No .tar files found in '{self.path}'.")
                return False

        elif self.extraction_mode == "multiple_samples":
            if not os.path.isdir(self.path):
                logging.warning(f"The path '{self.path}' is not a directory.")
                return False
            subfolders = [f for f in os.listdir(self.path) if os.path.isdir(os.path.join(self.path, f))]
            if not subfolders:
                logging.warning(f"No subdirectories found in '{self.path}'.")
                return False

        elif self.extraction_mode == "single_tar":
            if not os.path.isfile(self.path) or not self.path.endswith(".tar"):
                logging.warning(f"The path '{self.path}' is not a valid .tar file.")
                return False
            if not tarfile.is_tarfile(self.path):
                logging.warning(f"The file '{self.path}' is not a valid tar archive.")
                return False

        else:
            logging.warning(f"Unknown extraction mode '{self.extraction_mode}'.")
            return False

        return True
    
    ###################################################################################
    
###################################################################################



# parser
###################################################################################  

def get_signal_envelope_xd(signal_xd: np.ndarray, hilbert_transform_axis: int) -> np.ndarray:
    """
    Computes the envelope of an x-dimensional signal using the Hilbert transform.

    This function mirrors the input signal along all its dimensions, applies the 
    Hilbert transform along the specified axis, and then extracts the original 
    signal envelope from the analytic signal.

    Args:
        signal_xd (np.ndarray): The input x-dimensional signal represented as a NumPy array.
        hilbert_transform_axis (int): The axis along which the Hilbert transform is applied.

    Returns:
        np.ndarray: The computed signal envelope of the input signal.
    """
    logging.debug("Starting to set the xD signal envelope.")

    # Same result as mirroring along every axis and applying hilbert line by line (np.apply_along_axis),
    # bit for bit: each line's analytic signal depends only on that line mirrored along the transform
    # axis, so the copies mirrored along the other axes were computed and then sliced away. Here the
    # signal is mirrored along the transform axis only and scipy's hilbert runs on whole blocks
    # (vectorised), in chunks along another axis to bound memory. ~5x faster on a cine and 4x less memory.
    x = np.asarray(signal_xd)
    ax = hilbert_transform_axis % x.ndim
    n = x.shape[ax]
    if x.ndim == 1:
        return np.abs(hilbert(np.concatenate((x, x[::-1])))[:n])
    c = next(a for a in range(x.ndim) if a != ax)          # chunk along the first other axis
    bytes_per_slice = 48 * x.size / x.shape[c]               # mirrored float + complex analytic signal
    per = max(1, int(256e6 // bytes_per_slice))              # ~256 MB per chunk
    signal_envelope_xd = np.empty(x.shape, dtype=float)
    for i in range(0, x.shape[c], per):
        sl = [slice(None)] * x.ndim
        sl[c] = slice(i, i + per)
        sl = tuple(sl)
        part = x[sl]
        mirrored = np.concatenate((part, np.flip(part, ax)), axis=ax)
        signal_envelope_xd[sl] = np.abs(np.take(hilbert(mirrored, axis=ax), np.arange(n), axis=ax))

    logging.debug("Finished setting the xD signal envelope.")
    return signal_envelope_xd

###################################################################################

class ClariusParser():

    ###################################################################################
    
    def __init__(self, rf_raw_path: str, rf_tgc_yml_path: str | None, rf_yml_path: str,
                visualize: bool=False, use_tgc: bool=False, probe_at_bottom: bool | str | None = "auto"):
        """rf_tgc_yml_path: the capture's <timestamp>_rf.tgc.yml (per-frame RF gain curves, written with auto gain
        on), or None. use_tgc: keep the scanner's TGC in the RF given out (default False: the RF is divided by its
        gain curves, see rf_gain_curves_db). The B-mode is the scanner's own (env.raw) when the capture has one,
        else made from the RF as recorded (with its TGC), either way independent of use_tgc."""
        # Make sure all inputted files exist
        assert Path(rf_raw_path).exists() and Path(rf_yml_path).exists(), \
                "One or more input files do not exist. Please check the paths."

        # raw files path
        assert rf_raw_path.endswith("_rf.raw"), "The rf_raw_path must end with .raw"
        self.rf_raw_path = rf_raw_path
        self.visualize = visualize
        self.use_tgc = use_tgc
        self.probe_at_bottom = probe_at_bottom

        # yml files path
        assert rf_yml_path.endswith("_rf.yml"), "The rf_yml_path must end with .yml or .yaml"
        assert rf_tgc_yml_path is None or (rf_tgc_yml_path.endswith("rf.tgc.yml") and Path(rf_tgc_yml_path).exists()), \
                "The rf_tgc_yml_path must be an existing *rf.tgc.yml file or None"
        self.rf_yml_path = rf_yml_path
        self.rf_tgc_yml_path = rf_tgc_yml_path

        # yml objects
        self.rf_yml_obj: ClariusParser.YmlParser

        # data from rf.raw file
        self.rf_raw_hdr: dict
        self.rf_raw_timestamps_1d: np.ndarray
        self.rf_raw_data_3d: np.ndarray

        # TGC: the gain (dB) applied to each frame at every depth of the full signal (frames, samples), where it
        # came from, and the RF divided by it
        self.rf_gain_db: np.ndarray
        self.tgc_source: str = ""
        self.rf_no_tgc_raw_data_3d: np.ndarray
        # where the B-mode came from: "env" (the scanner's env.raw) or "rf" (made from the RF as recorded)
        self.bmode_source: str = ""

        # visualization
        self.default_frame: int = 0
        self.SPEED_OF_SOUND: int = 1540 # [m/s]
        self.hilbert_transform_axis: int = 1
        
        # data structure
        self.clarius_info_struct = ClariusParser.ClariusInfoStruct()
        self.clarius_data_struct = DataOutputStruct()
        
        self.scan_converted = None
                
        self.__run()
                
    ###################################################################################
    
    def __run(self):
        # Process YAML files
        self.rf_yml_obj = ClariusParser.YmlParser(self.rf_yml_path)

        # Process raw files
        self.read_rf_raw()

        # Lines must be unsteered and evenly spread over the array (checked before any geometry is used)
        self._line_rx_span()

        # V1 probes number their elements right to left (Clarius's scanconvert.py --flip): reverse the lines so
        # line 0 is on the left, as on the Clarius display, for the image and the analysis alike
        if self._is_v1_probe():
            self.rf_raw_data_3d = np.ascontiguousarray(self.rf_raw_data_3d[::-1])
            logging.info("V1 probe: lines reversed (elements count right to left)")

        # Create full depth array
        self.full_depth_mm, self.signal_length, self.delay_samples = self.create_full_imaging_depth_array()
        
        # the RF's gain curves, and the RF divided by them
        self.rf_gain_db = self.rf_gain_curves_db()
        self.remove_tgc()

        # create full signal
        self.set_full_signal()

        # Format outputs
        self.set_data_of_clarius_info_struct()
        self.reconstruct_bmode()
        
        # visualize
        if not self.visualize: return
        visualizer = ClariusParser.ParserVisualizations(self.rf_raw_data_3d, self.rf_no_tgc_raw_data_3d, 
                                                        self.default_frame, self.rf_yml_obj.rf_sampling_rate,
                                                        self.full_depth_mm, self.delay_samples,
                                                        self.hilbert_transform_axis)
            
        visualizer.image_envelope_2d("TGC",
                                     title="rf_raw",
                                     clip_fact=self.clarius_info_struct.clipFact,
                                     dyn_range=self.clarius_info_struct.dynRange)
        
        visualizer.image_envelope_2d("No TGC",
                                     title="rf_no_tgc_raw",
                                     clip_fact=self.clarius_info_struct.clipFact,
                                     dyn_range=self.clarius_info_struct.dynRange)
        
        visualizer.plot_1d_signal_and_fft("TGC", title="rf_raw")
        visualizer.plot_1d_signal_and_fft("No TGC", title="rf_no_tgc_raw")
        
    ###################################################################################
    
    def read_rf_raw(self):
        """
        Reads raw RF data from a binary file, extracting header information, timestamps, and frame data.
        
        This function follows the format used by Clarius' ultrasound raw data, as found in their GitHub repository:
        https://github.com/clariusdev/raw/blob/master/common/python/rdataread.py
        
        The function parses:
        - A 5-field header (id, frames, lines, samples, samplesize)
        - Timestamps for each frame
        - RF data for each frame
        
        The loaded data is stored as instance attributes:
        - `self.rf_raw_hdr`: Dictionary containing header information
        - `self.rf_raw_timestamps_1d`: NumPy array of frame timestamps
        - `self.rf_raw_data_3d`: NumPy array of the RF data
        
        Raises:
            FileNotFoundError: If the file is not found.
            ValueError: If the file format is incorrect.
        """
        logging.info("Reading raw RF file: %s", self.rf_raw_path)

        # Define header fields and initialize dictionary
        hdr_keys = ('id', 'frames', 'lines', 'samples', 'samplesize')
        hdr = {}

        try:
            with open(self.rf_raw_path, 'rb') as raw_bytes:
                logging.info("Opened file successfully.")
                
                # Read and parse header
                hdr = {key: int.from_bytes(raw_bytes.read(4), byteorder='little') for key in hdr_keys}
                logging.info("Parsed header: %s", hdr)
                
                # Validate header values
                if any(value <= 0 for value in hdr.values()):
                    logging.error("Invalid header values: %s", hdr)
                    return
                
                frames, lines, samples, samplesize = hdr['frames'], hdr['lines'], hdr['samples'], hdr['samplesize']
                frame_size = lines * samples * samplesize
                
                # Initialize arrays
                timestamps = np.zeros(frames, dtype=np.int64)
                data = np.zeros((lines, samples, frames), dtype=np.int16)
                
                # Read timestamps and data for each frame
                for frame in range(frames):
                    timestamps[frame] = int.from_bytes(raw_bytes.read(8), byteorder='little')
                    frame_data = raw_bytes.read(frame_size)
                    
                    if len(frame_data) != frame_size:
                        logging.error("Unexpected frame size at frame %d: Expected %d bytes, got %d", frame, frame_size, len(frame_data))
                        return
                    
                    data[:, :, frame] = np.frombuffer(frame_data, dtype=np.int16).reshape((lines, samples))
                
                logging.info("Successfully read %d RF frames.", frames)
                
        except FileNotFoundError:
            logging.error("File not found: %s", self.rf_raw_path)
            raise
        except Exception as e:
            logging.error("Error reading RF data: %s", str(e))
            raise

        logging.info("Loaded %d raw RF frames of size %d x %d (lines x samples)", data.shape[2], data.shape[0], data.shape[1])
        
        self.rf_raw_hdr, self.rf_raw_timestamps_1d, self.rf_raw_data_3d = hdr, timestamps, data
           
    ###################################################################################
    
    def rf_gain_curves_db(self) -> np.ndarray:
        """The gain (dB) the scanner applied to the RF, for every frame at every depth of the full signal (delay
        samples included): (frames, len(full_depth_mm)). rf.yml says whether auto gain was on for the RF:
        - off: rf.yml's "tgc" curve, the same for every frame;
        - on: each frame's curve from rf.tgc.yml, matched to the frame by its timestamp (a timestamp listed
          without points keeps the previous curve); without that file, rf.yml's curve with a warning (the
          frames' own curves are then unknown).
        env.tgc.yml is the B-mode's gain (env.yml has its own auto gain setting) and is not used for the RF.
        self.tgc_source says which was used."""
        n_frames = self.rf_raw_data_3d.shape[2]
        depth = self.full_depth_mm
        nominal = parse_tgc_points(self.rf_yml_obj.rf_tgc)
        if auto_gain_on(self.rf_yml_obj.rf_auto_gain):
            per_frame = read_tgc_per_frame(self.rf_tgc_yml_path) if self.rf_tgc_yml_path else {}
            if per_frame:
                stamps = sorted(per_frame)
                curves, last = [], nominal
                for t in stamps:                     # an empty entry keeps the curve before it
                    last = per_frame[t] or last
                    curves.append(gain_curve_db(last, depth))
                pick = nearest_frames(np.array(stamps), self.rf_raw_timestamps_1d)
                self.tgc_source = f"rf.tgc.yml (auto gain on): each frame's own curve ({len(stamps)} curves)"
                return np.stack([curves[i] for i in pick])
            logging.warning("Auto gain was on for this RF capture, but it has no rf.tgc.yml with the frames' gain "
                            "curves: rf.yml's nominal curve is removed instead, which may not be the gain applied.")
            self.tgc_source = "rf.yml nominal curve (auto gain on, but no rf.tgc.yml: the frames' own curves are unknown)"
        else:
            self.tgc_source = "rf.yml (auto gain off): one curve for every frame"
        if not nominal:
            logging.warning("rf.yml lists no TGC curve: nothing is removed from the RF.")
            self.tgc_source = "none (rf.yml lists no TGC curve)"
        return np.repeat(gain_curve_db(nominal, depth)[None], n_frames, axis=0)

    ###################################################################################

    def remove_tgc(self) -> None:
        """self.rf_no_tgc_raw_data_3d: the recorded RF (lines, samples, frames) divided by each frame's gain curve
        (self.rf_gain_db, at the depths of the recorded samples: after the delay samples)."""
        gain = self.rf_gain_db[:, self.delay_samples:self.delay_samples + self.signal_length]   # (frames, samples)
        coef = 10 ** (gain / 20)
        self.rf_no_tgc_raw_data_3d = self.rf_raw_data_3d.astype(np.float64) / coef.T[None, :, :]

    ###################################################################################

    def env_bmode_on_rf_grid(self) -> np.ndarray | None:
        """The scanner's B-mode (the capture's env.raw: 8-bit, log-compressed with the scanner's own gain and map,
        as on the Clarius display) on the RF grid: (samples of the full signal, lines, RF frames), float. Each RF
        frame gets the env frame nearest in time; along each line the env samples are interpolated to the RF rows'
        depths (env sample k at (delay + k) * c / (2 fs) from the elements, as the RF; both from the lens face).
        None (logged) if the capture has no env.raw / env.yml, or its lines do not match the RF's."""
        folder = Path(self.rf_raw_path).parent
        raws, ymls = sorted(folder.glob("*env.raw")), sorted(folder.glob("*env.yml"))
        if len(raws) != 1 or len(ymls) != 1:
            logging.info(f"No env.raw / env.yml in {folder}: the B-mode is made from the RF")
            return None
        try:
            env_yml = ClariusParser.YmlParser(str(ymls[0]))
            hdr, stamps, data = read_clarius_raw(raws[0])            # (lines, samples, frames)
            if hdr["samplesize"] != 1:
                raise ValueError(f"env.raw has {hdr['samplesize']}-byte samples (8-bit B-mode expected)")
            if data.shape[0] != self.rf_raw_data_3d.shape[0]:
                raise ValueError(f"env.raw has {data.shape[0]} lines but rf.raw {self.rf_raw_data_3d.shape[0]}")
            if self._is_v1_probe():                                  # as the RF (read_rf_raw / __run)
                data = data[::-1]
            fs = self.extract_first_num(str(env_yml.rf_sampling_rate)) * 1e6
            c = env_yml.rf_speed_of_sound or self.rf_yml_obj.rf_speed_of_sound or self.SPEED_OF_SOUND
            spacing_mm = float(c) / (2 * fs) * 1000
            delay = int(env_yml.rf_delay_samples or 0)
            n = data.shape[1]
            pos = np.clip((self.full_depth_mm + self._lens_thickness_mm()) / spacing_mm - delay, 0, n - 1)
            i0 = np.floor(pos).astype(int)
            i1 = np.minimum(i0 + 1, n - 1)
            w = (pos - i0)[None, :, None]
            sel = data[:, :, nearest_frames(stamps, self.rf_raw_timestamps_1d)].astype(np.float32)
            out = sel[:, i0, :] * (1 - w) + sel[:, i1, :] * w      # (lines, RF rows, RF frames)
            return np.transpose(out, (1, 0, 2))
        except Exception as e:
            logging.warning(f"The scanner's B-mode (env.raw) could not be used ({e}): the B-mode is made from the RF")
            return None

    ###################################################################################

    def create_full_imaging_depth_array(self):
        """
        Generates an array representing the full imaging depth in millimeters.

        This function calculates the depth array based on the imaging depth and delay samples,
        ensuring accurate mapping of signal depth.

        Returns:
        --------
        tuple: (full_imaging_depth_array_1d_mm, trimmed_signal_length, delay_samples)
            - full_imaging_depth_array_1d_mm: 1D NumPy array of depth values in mm.
            - trimmed_signal_length: Length of the trimmed RF signal.
            - delay_samples: Number of delay samples before the valid signal starts.
        """
        trimmed_signal_length = self.rf_raw_data_3d.shape[1]
        delay_samples = int(self.rf_yml_obj.rf_delay_samples or 0)

        # Sample k of the full signal (delay samples included) is k * c / (2 fs) from the elements, as Clarius's
        # own scan converter places it (see sample_spacing_mm). The yml "imaging depth" is the displayed depth, not
        # the depth of the last sample: spreading it over the samples made the depth scale 0.1-1.3 % short.
        # Depth is measured from the lens face, as on the App's depth scale (and its TGC depths): the probe's
        # lens thickness, when rf.yml gives one (13.1 and later), comes off, so samples in the lens are < 0.
        full_signal_length = trimmed_signal_length + delay_samples
        depth_array_mm = np.arange(full_signal_length) * self.sample_spacing_mm() - self._lens_thickness_mm()

        return depth_array_mm, trimmed_signal_length, delay_samples

    def sample_spacing_mm(self) -> float:
        """Depth between RF samples along a line (mm): c / (2 fs), the rule of Clarius's own scan converter
        (github.com/clariusdev/research, common/python/scanconvert.py: a sample's depth is
        (delay samples + sample) / sampling rate * c / 2). c: the rf.yml's speed of sound if it gives one,
        else 1540 m/s."""
        fs_hz = self.extract_first_num(str(self.rf_yml_obj.rf_sampling_rate)) * 1e6
        c = self.rf_yml_obj.rf_speed_of_sound or self.SPEED_OF_SOUND
        return float(c) / (2 * fs_hz) * 1000

    def _probe_at_bottom(self) -> bool:
        """Show the scan-converted image with the probe at the bottom (flipped top to bottom: probe at the bottom,
        left / right as on the Clarius display), as endocavity (transrectal) images are read. probe_at_bottom: True / False, or
        "auto" (default; also None or an empty string): on for a curved probe of radius <= 15 mm (the
        endocavity probe, radius 10 mm; the C3 is 45 mm)."""
        value = self.probe_at_bottom
        if isinstance(value, str):
            text = value.strip().lower()
            if text in ("", "auto", "none"):
                value = None
            elif text in ("true", "yes", "1"):
                value = True
            elif text in ("false", "no", "0"):
                value = False
            else:
                raise ValueError(f'probe_at_bottom must be True, False or "auto", got "{self.probe_at_bottom}"')
        if value is None:
            return 0 < self._probe_radius_mm() <= ENDOCAVITY_MAX_RADIUS_MM
        return bool(value)

    ###################################################################################
    
    def set_full_signal(self):
        """
        Prepends the delay samples (as zeros) to every A-line, so row index maps to
        depth via `self.full_depth_mm` (0 to imaging depth).

        No padding is added at the deep end. Earlier versions zero-padded every line to
        a fixed 2928 samples (treating every non-curvilinear probe as L15), which put a
        black band at the bottom of linear-probe images (20*log10(0) = -inf), fed zeros
        into the RF used for analysis, and skewed the startDepth1 estimate.
        """
        pad = ((0, 0), (self.delay_samples, 0), (0, 0))
        self.rf_raw_data_3d = np.pad(self.rf_raw_data_3d, pad, mode='constant')
        self.rf_no_tgc_raw_data_3d = np.pad(self.rf_no_tgc_raw_data_3d, pad, mode='constant')
        logging.info(f"Prepended {self.delay_samples} delay samples; signal shape {self.rf_raw_data_3d.shape}")

    ###################################################################################

    def _probe_num(self, key: str) -> float:
        """A number from rf.yml's probe block (e.g. "radius", "pitch"). 0.0 if missing, empty or unparseable."""
        value = (self.rf_yml_obj.rf_probe or {}).get(key)
        if isinstance(value, str):
            value = self.extract_first_num(value)
        try:
            return float(value) if value is not None else 0.0
        except (TypeError, ValueError):
            return 0.0

    def _probe_radius_mm(self) -> float:
        """Probe radius in mm from rf.yml. Returns 0.0 if missing, empty, zero or unparseable."""
        return self._probe_num("radius")

    def _lens_thickness_mm(self) -> float:
        """Lens thickness in mm from rf.yml's probe block (13.1 and later list it for some probes); 0.0 if absent.
        Sample timing includes the trip through the lens, so depth from the lens face is depth from the
        elements minus this (Clarius's scanconvert.py)."""
        return self._probe_num("lens thickness")

    def _is_v1_probe(self) -> bool:
        """V1 scanners number their elements right to left (Clarius's scanconvert.py flips them)."""
        version = (self.rf_yml_obj.rf_probe or {}).get("version")
        return version is not None and re.fullmatch(r"v?1", str(version).strip().lower()) is not None

    def _line_rx_span(self) -> float | None:
        """Elements spanned by the A-lines (last rx element - first), from rf.yml's `lines` list; None if the yml
        lists no lines (older files: the lines are taken to span the whole array).

        Clarius's scan converter starts each line at its receive element and runs it at its steering angle. QuantUS's
        scan conversion and line spacing assume unsteered lines evenly spread over the array and centred on it, so
        anything else (steered lines, uneven or off-centre element subsets) stops here with a message rather
        than giving a wrong geometry."""
        lines = self.rf_yml_obj.rf_lines
        if not isinstance(lines, list) or not lines:
            return None
        rx, angles = [], []
        for entry in lines:
            if not isinstance(entry, dict) or entry.get("rx element") is None:
                return None
            rx.append(float(self.extract_first_num(str(entry["rx element"]))))
            angle = re.search(r"[-+]?\d+(?:\.\d+)?", str(entry.get("angle", 0)))
            angles.append(float(angle.group()) if angle else 0.0)
        rx, angles = np.array(rx), np.array(angles)
        n_lines = int(self.rf_yml_obj.rf_size['number of lines'])
        if len(rx) != n_lines:
            raise ValueError(f"rf.yml lists {len(rx)} lines but its size says {n_lines}")
        if np.any(np.abs(angles) > 1e-6):
            raise ValueError("This Clarius capture has steered lines (non-zero line angles in rf.yml), "
                             "which QuantUS's scan conversion does not support yet")
        if len(rx) < 2:
            raise ValueError("rf.yml lists fewer than two lines")
        step = np.diff(rx)
        if np.any(np.abs(step - step[0]) > 1e-6) or step[0] == 0:
            raise ValueError("This Clarius capture's lines are not evenly spaced over the array (rx elements in "
                             "rf.yml), which QuantUS's scan conversion does not support yet")
        n_elements = self._probe_num("elements")
        if n_elements and abs((rx[0] + rx[-1]) / 2 - (n_elements - 1) / 2) > 1e-6:
            raise ValueError(f"This Clarius capture's lines (rx elements {rx[0]:g}-{rx[-1]:g} of {n_elements:g}) are "
                             "not centred on the array, which QuantUS's scan conversion does not support yet")
        return float(abs(rx[-1] - rx[0]))

    def is_curvilinear(self) -> bool:
        """A probe is curvilinear only if rf.yml gives it a positive radius."""
        return self._probe_radius_mm() > 0

    def _probe_array_span_mm(self) -> float:
        """Distance (mm, along the probe face) between the first and last element centres.

        rf.yml gives `elements` and `pitch` (um), e.g. C3 HD3 192 x 300 um, L15 192 x 260 um.
        This is the span of the A-lines: from their first to last rx element when rf.yml lists the lines
        (unsteered, evenly spaced and centred, see _line_rx_span), else the whole array.
        """
        n_elements = self._probe_num("elements") or float(self.rf_yml_obj.rf_size['number of lines'])
        pitch_mm = self._probe_num("pitch") / 1000  # rf.yml pitch is in um
        if n_elements < 2 or pitch_mm <= 0:
            raise ValueError(f"Cannot compute the array span from rf.yml probe block: {self.rf_yml_obj.rf_probe}")
        rx_span = self._line_rx_span()
        return (rx_span if rx_span is not None else n_elements - 1) * pitch_mm

    def _probe_field_of_view_deg(self) -> float:
        """Sector angle (deg) spanned by the A-lines of a curvilinear probe: element arc / radius.
        e.g. C3 HD3: 191 x 0.3 mm / 45 mm -> 72.96 deg."""
        radius_mm = self._probe_radius_mm()
        if radius_mm <= 0:
            raise ValueError("Cannot compute curvilinear field of view without a probe radius in rf.yml")
        return float(np.degrees(self._probe_array_span_mm() / radius_mm))

    def _linear_line_spacing_mm(self) -> float:
        """A-line spacing (mm) of a linear probe: element span / (lines - 1).
        e.g. L15: 192 elements x 260 um, 192 lines -> 0.26 mm (= pitch)."""
        n_lines = int(self.rf_yml_obj.rf_size['number of lines'])
        if n_lines < 2:
            raise ValueError("Cannot compute line spacing for fewer than 2 lines")
        return self._probe_array_span_mm() / (n_lines - 1)

    def _curvilinear_line_spacing_mm(self, start_depth_m: float, end_depth_m: float) -> float:
        """A-line spacing (mm) of a curvilinear probe: the arc between neighbouring lines at the middle
        of the imaged depth (radius from the apex = probe radius + tissue depth).
        The real spacing grows with depth (C3 HD3: 0.30 mm at the face, ~0.4 mm at 10 mm, ~0.7 mm at
        60 mm), so a mm size converted with this is exact only at mid-depth.
        e.g. C3, 0-80 mm: 72.96 deg / 191 x (45 + 40) mm -> 0.57 mm."""
        n_lines = int(self.rf_yml_obj.rf_size['number of lines'])
        if n_lines < 2:
            raise ValueError("Cannot compute line spacing for fewer than 2 lines")
        dtheta = np.deg2rad(self._probe_field_of_view_deg()) / (n_lines - 1)
        # depths are from the lens face, so the apex is radius + lens thickness above them
        mid_radius_mm = (self._probe_radius_mm() + self._lens_thickness_mm()
                         + (start_depth_m + end_depth_m) / 2 * 1000)
        return float(dtheta * mid_radius_mm)

    ###################################################################################

    def set_data_of_clarius_info_struct(self):

        if self.is_curvilinear():
            # Sector width in degrees (the probe's field of view).
            self.clarius_info_struct.width1 = self._probe_field_of_view_deg()
            self.scan_converted = True
        else:
            self.scan_converted = False

        # Depths of the first and last row of the full signal (delay samples prepended in set_full_signal, so row
        # 0 is at depth 0): row k at k * c / (2 fs), as full_depth_mm. Earlier versions put the last row at the yml
        # "imaging depth" and the first at the first recorded sample's share of it, which with delay samples
        # placed the prepended rows below depth 0.
        self.clarius_info_struct.endDepth1 = float(self.full_depth_mm[-1]) / 1000  # [m]
        # depth of row 0: 0, or minus the lens thickness when rf.yml gives one (depths from the lens face)
        self.clarius_info_struct.startDepth1 = float(self.full_depth_mm[0]) / 1000  # [m]
        self.clarius_info_struct.samplingFrequency = self.extract_first_num(self.rf_yml_obj.rf_sampling_rate) * 1e6 # [Hz]
        # 180: scanConvert turns the sector upside down (probe at the bottom); 0: probe at the top
        self.clarius_info_struct.tilt1 = 180 if (self.scan_converted and self._probe_at_bottom()) else 0
        self.clarius_info_struct.samplesPerLine = self.rf_yml_obj.rf_size['samples per line']
        self.clarius_info_struct.numLines = self.rf_yml_obj.rf_size['number of lines']
        self.clarius_info_struct.sampleSize = self.rf_yml_obj.rf_size['sample size']        
        self.clarius_info_struct.centerFrequency = self.extract_first_num(self.rf_yml_obj.rf_transmit_frequency) * 1e6 # [Hz]
        self.clarius_info_struct.minFrequency = 0
        self.clarius_info_struct.maxFrequency = self.clarius_info_struct.centerFrequency * 2
        self.clarius_info_struct.lowBandFreq = int(self.clarius_info_struct.centerFrequency / 2)
        self.clarius_info_struct.upBandFreq = int(self.clarius_info_struct.centerFrequency * 1.5)
        self.clarius_info_struct.clipFact = 0.95
        self.clarius_info_struct.dynRange = 50
        # acquisition geometry from rf.yml, for ROIs drawn by other tools on their own grids (e.g. pyqus .mat ROIs)
        self.clarius_info_struct.acquisition = dict(
            radius_mm=self._probe_radius_mm(), elements=self._probe_num("elements"), pitch_um=self._probe_num("pitch"),
            imaging_depth_mm=float(self.extract_first_num(str(self.rf_yml_obj.rf_imaging_depth)) or 0),
            delay_samples=int(self.delay_samples), samples_per_line=int(self.signal_length),
            lines=int(self.rf_raw_data_3d.shape[0]), sample_spacing_mm=self.sample_spacing_mm(),
            lens_mm=self._lens_thickness_mm(), lines_reversed=self._is_v1_probe())
                
    ###################################################################################
    
    def reconstruct_bmode(self):
        # the RF given out: TGC removed (default), or as recorded (use_tgc)
        rf_atgc = self.rf_raw_data_3d if self.use_tgc else self.rf_no_tgc_raw_data_3d
        rf_atgc = np.transpose(rf_atgc, (1, 0, 2))
        self.clarius_data_struct.rfGainDb = None if self.use_tgc else self.rf_gain_db   # (frames, samples)
        self.clarius_data_struct.tgcSource = "kept (use_tgc)" if self.use_tgc else self.tgc_source

        # the B-mode shown: the scanner's own (env.raw) on the RF grid, 0-255; >= 1 so a pixel inside the sector
        # is never 0 (0 marks outside the sector after scan conversion). Without env data: made from the RF as
        # recorded (with its TGC, as the scanner shows it), whatever use_tgc says.
        bmode = self.env_bmode_on_rf_grid()
        if bmode is not None:
            bmode = np.maximum(bmode, 1.0)
            self.bmode_source = "env"
        else:
            envelope = get_signal_envelope_xd(self.rf_raw_data_3d, hilbert_transform_axis=self.hilbert_transform_axis)
            with np.errstate(divide="ignore"):
                bmode = np.transpose(20 * np.log10(envelope), (1, 0, 2))
            max_value = np.amax(bmode); clip_max = self.clarius_info_struct.clipFact * max_value
            bmode = np.clip(bmode, clip_max - self.clarius_info_struct.dynRange, clip_max)
            bmode -= np.amin(bmode); bmode *= 255 / np.amax(bmode)
            self.bmode_source = "rf"
        self.clarius_data_struct.bModeSource = self.bmode_source

        if self.scan_converted:
            # Define the apex to face distance based on the probe radius    
            # (plus the lens thickness, as depths are from the lens face: row k is then radius + k * c / (2 fs)
            # from the apex, as in Clarius's scanconvert.py)
            apex_to_face = (self._probe_radius_mm() + self._lens_thickness_mm()) / 1000 # [m]
            sc_start_depth = self.clarius_info_struct.startDepth1 + apex_to_face
            sc_stop_depth = self.clarius_info_struct.endDepth1 + apex_to_face

            scBmodeStruct, hCm1, wCm1 = scanConvert(bmode[:,:,0],
                                                    self.clarius_info_struct.width1,
                                                    self.clarius_info_struct.tilt1,
                                                    sc_start_depth,
                                                    sc_stop_depth,
                                                    desiredHeight=500)

            # scanConvert is a pure pixel lookup whose geometry is the same for every frame: get the lookup
            # once by converting an image of (pixel index + 1) (0 = outside the sector, which scanConvert
            # fills with its background 0), then gather every frame with it. Same values as calling
            # scanConvert per frame, without redoing the geometry for each frame of a cine.
            n_samples, n_lines, n_frames = bmode.shape
            idx_img = np.arange(1, n_samples * n_lines + 1, dtype=float).reshape(n_samples, n_lines)
            sc_idx = scanConvert(idx_img, self.clarius_info_struct.width1, self.clarius_info_struct.tilt1,
                                 sc_start_depth, sc_stop_depth, desiredHeight=500)[0].scArr.astype(np.int64)
            flat = np.concatenate([np.zeros((1, n_frames)), bmode.reshape(n_samples * n_lines, n_frames)])
            scBmodes = np.moveaxis(flat[sc_idx], -1, 0)          # (frames, H, W)
            
            self.clarius_info_struct.yResRF = self.sample_spacing_mm()
            # A-line spacing at mid-depth from the probe geometry in rf.yml (field of view / (lines - 1) x
            # (radius + mid imaging depth)), so a lateral window in mm becomes the right number of A-lines.
            try:
                self.clarius_info_struct.xResRF = self._curvilinear_line_spacing_mm(
                    self.clarius_info_struct.startDepth1, self.clarius_info_struct.endDepth1)
            except ValueError as e:
                logging.warning(f"{e}; falling back to the old lateral-resolution placeholder")
                self.clarius_info_struct.xResRF = self.clarius_info_struct.yResRF * (
                    scBmodeStruct.scArr.shape[0] / scBmodeStruct.scArr.shape[1])
            self.clarius_info_struct.axialRes = hCm1*10 / scBmodeStruct.scArr.shape[0]
            self.clarius_info_struct.lateralRes = wCm1*10 / scBmodeStruct.scArr.shape[1]
            self.clarius_info_struct.depth = hCm1*10 #mm
            self.clarius_info_struct.width = wCm1*10 #mm

            # yResRF/xResRF/axialRes/lateralRes above are already computed from the pure
            # tissue-depth values, so it's now safe to fold the apex offset into
            # startDepth1/endDepth1 themselves. main.py reads these two fields next for
            # image_data.start_depth/end_depth, which ParamapDrawingBase (visualizations.py)
            # re-derives its window-overlay scan conversion from via its own scanConvert()
            # call -- that call needs the SAME apex-adjusted depths used above for
            # scBmodeStruct/scBmodes, or the window overlay drifts from the displayed
            # B-mode/ROI geometry (windows rendered too close to the apex).
            self.clarius_info_struct.startDepth1 = sc_start_depth
            self.clarius_info_struct.endDepth1 = sc_stop_depth

            self.clarius_data_struct.scBmodeStruct = scBmodeStruct
            self.clarius_data_struct.scBmode = scBmodes
            self.clarius_data_struct.bMode = np.transpose(bmode, (2, 0, 1))
            self.clarius_data_struct.rf = np.transpose(rf_atgc, (2, 0, 1))
            
        else:
            self.clarius_info_struct.yResRF = self.sample_spacing_mm()
            # A-line spacing from the probe's element pitch in rf.yml.
            try:
                self.clarius_info_struct.xResRF = self._linear_line_spacing_mm()
            except ValueError as e:
                logging.warning(f"{e}; falling back to the old lateral-resolution placeholder")
                self.clarius_info_struct.xResRF = self.clarius_info_struct.yResRF * (bmode.shape[0]/bmode.shape[1])
            self.clarius_info_struct.axialRes = self.clarius_info_struct.yResRF #mm
            self.clarius_info_struct.lateralRes = self.clarius_info_struct.xResRF #mm
            self.clarius_info_struct.depth = self.clarius_info_struct.endDepth1*1000 #mm
            self.clarius_info_struct.width = self.clarius_info_struct.endDepth1*1000 #mm
            
            self.clarius_data_struct.bMode = np.transpose(bmode, (2, 0, 1))
            self.clarius_data_struct.rf = np.transpose(rf_atgc, (2, 0, 1))
            
    ###################################################################################
    @staticmethod
    def extract_first_num(input_string: str) -> float | int | None:
        """
        Extracts the first number (integer or floating-point) from a string.
        Returns an int if the number is an integer, otherwise returns a float.
        If no number is found, returns None.
        """
        match = re.search(r"\d+\.\d+|\d+", input_string)  # Match float first, then integer
        if match:
            number = match.group()
            return float(number) if '.' in number else int(number)  # Convert appropriately
        return None
    
    ###################################################################################
    class YmlParser():
        """
        This class reads YAML file data related to ultrasound imaging parameters. 
        It extracts information from two YAML files:
        
        1. `*rf.yml` - Contains data such as sampling frequency, probe details, imaging parameters, 
        and transmission settings.
        2. `*env.tgc.yml` - Contains time gain compensation (TGC) data.

        The extracted data is used to generate new imaging data without TGC, 
        requiring TGC values for processing.
        """
        ###################################################################################
        
        def __init__(self, yml_path):
            
            self.path: str = yml_path
            self.valid_versions: list[str] = ['10.2.0-477',
                                              '10.3.0-486',
                                              '11.1.0-540',
                                              '11.2.0-556',
                                              '12.0.1-673',]
                                                          
            # rf.yml
            self.rf_software_version: str
            self.rf_iso_time_date: str
            self.rf_probe: dict
            self.rf_frames: int
            self.rf_frame_rate: str
            self.rf_transmit_frequency: str
            self.rf_imaging_depth: str
            self.rf_focal_depth: str
            self.rf_auto_gain: bool
            self.rf_mla: bool
            self.rf_tgc: dict
            self.rf_size: dict
            self.rf_type: str
            self.rf_compression: str
            self.rf_sampling_rate: float
            self.rf_delay_samples: int
            self.rf_speed_of_sound: float | None = None
            self.rf_lines: dict
            self.rf_focus: dict
            
            # env.tgc.yml
            self.frames: int
            self.timestamps: dict
            
            # Determine extension
            filename = os.path.basename(self.path)  # Get the filename only
            parts = filename.rsplit("_", 1)  # Split at the last underscore
            assert len(parts) >= 2, "Filename does not contain an underscore."
            self.extension = parts[-1]  # Get the last part after the underscore
            
            if self.extension in ("rf.yml", "env.yml"):      # env.yml has the same fields (for the env.raw B-mode)
                self.load_rf_yml()
            elif self.extension == "env.tgc.yml":
                self.load_env_tgc_yml()
            else:
                raise ValueError(f"Unsupported file extension: {self.extension}. Supported extensions are 'rf.yml', "
                                 "'env.yml' and 'env.tgc.yml'.")
            
        ###################################################################################
        
        def assess_software_version(self, software_version):
            """
            Checks if the current software version (from env.yml or rf.yml) 
            is in the list of valid versions.

            Logs an informational message if the version is valid and a warning if it is not.
            """
            if software_version in self.valid_versions:
                logging.info(f"Version {software_version} is valid.")
            else:
                logging.warning(f"Version {software_version} is not valid. This might cause some problems.")
    
        ###################################################################################
        
        def load_rf_yml(self):
            """
            Loads and parses an RF YAML file if the file extension is "rf.yml".
            The method reads the YAML file, extracts relevant fields, and maps them to class attributes.
            
            Attributes Populated:
            - software_version (str): Software version from the YAML file.
            - iso_time_date (str): ISO formatted timestamp.
            - probe_version (str): Version of the probe.
            - probe_elements (int): Number of probe elements.
            - probe_pitch (float): Probe pitch value.
            - probe_radius (float): Probe radius value.
            - frames (int): Number of frames in the file.
            - frame_rate (float): Frame rate value.
            - transmit_frequency (float): Transmit frequency.
            - imaging_depth (float): Imaging depth.
            - focal_depth (float): Focal depth.
            - auto_gain (bool): Whether auto gain is enabled.
            - mla (bool): Multi-line acquisition status.
            - tgc (dict): Time gain compensation settings.
            - size (dict): Size specifications.
            - type (str): Type information.
            - compression (str): Compression method.
            - sampling_rate (float): Sampling rate value.
            - delay_samples (int): Number of delay samples.
            - lines (dict): Line specifications.
            - focus (list): List of focus parameters.
            
            Raises:
            - Exception: If an error occurs while loading the YAML file.
            """
            try:
                with open(self.path, 'r') as file:
                    data = yaml.safe_load(file)

                # Mapping YAML fields to class attributes
                self.rf_software_version = data.get("software version", None)
                self.rf_iso_time_date = data.get("iso time/date", None)
                self.rf_probe = data.get("probe", {})
                self.rf_frames = data.get("frames", None)
                self.rf_frame_rate = data.get("frame rate", None)
                self.rf_transmit_frequency = data.get("transmit frequency", None)
                self.rf_imaging_depth = data.get("imaging depth", None)
                self.rf_focal_depth = data.get("focal depth", None)
                self.rf_auto_gain: bool = data.get("auto gain", None)
                self.rf_mla: bool = data.get("mla", None)
                self.rf_tgc = data.get("tgc", {})
                self.rf_size = data.get("size", {})
                self.rf_type = data.get("type", None)
                self.rf_compression = data.get("compression", None)
                self.rf_sampling_rate = data.get("sampling rate", None)
                self.rf_delay_samples = data.get("delay samples", None)
                # speed of sound (m/s), when the yml gives one (Clarius's scan converter reads "vsound" or
                # "speed of sound"; the files seen so far give none, so 1540 is used)
                sos = data.get("vsound", data.get("speed of sound", None))
                self.rf_speed_of_sound = ClariusParser.extract_first_num(str(sos)) if sos is not None else None
                self.rf_lines = data.get("lines", {})
                self.rf_focus = data.get("focus", [{}])
                self.assess_software_version(self.rf_software_version)
                
            except Exception as e:
                logging.error(f"Error loading YAML file: {e}")

        ###################################################################################

        def load_env_tgc_yml(self):
            """
            Loads and parses an environmental TGC YAML file if the file extension is "env.tgc.yml".
            The method reads the YAML file, extracts relevant fields, and maps them to class attributes.
            
            Attributes Populated:
            - frames (int): Number of frames specified in the file.
            - timestamps (dict): Dictionary mapping timestamps to lists of depth and dB values.
            Each entry in the list is a dictionary with:
                - depth (float): Depth value in millimeters.
                - dB (float): Gain value in decibels.
            
            Raises:
            - Exception: If an error occurs while loading the YAML file.
            """
            try:
                with open(self.path, 'r') as file:
                    lines = file.readlines()

                self.timestamps = {}
                current_timestamp = None
                self.frames = None

                for line in lines:
                    line = line.strip()

                    if line.startswith("frames:"):
                        self.frames = int(line.split(":")[1].strip())

                    elif line.startswith("timestamp:"):
                        # Extract timestamp value
                        current_timestamp = int(line.split(":")[1].strip())
                        self.timestamps[current_timestamp] = []

                    elif current_timestamp is not None and line.startswith("- {"):
                        # Extract depth and dB values
                        values = line.replace("- {", "").replace("}", "").split(", ")
                        depth = float(values[0].replace("mm", "").strip())
                        dB = float(values[1].replace("dB", "").strip())

                        # Store in list under the current timestamp
                        self.timestamps[current_timestamp].append({"depth": depth, "dB": dB})
                
            except Exception as e:
                logging.error(f"Error loading YAML file: {e}")

        ###################################################################################
        
    ###################################################################################
    class ParserVisualizations():
        """
        This class is responsible for visualizing the data processed by the ClariusParser.
        It includes methods to plot 1D signals, their FFTs, and 2D images of the envelope.
        """
        
        def __init__(self, rf_raw_data_3d: np.ndarray, rf_no_tgc_raw_data_3d: np.ndarray, default_frame: int, 
                     rf_sampling_rate: int, full_depth_mm: np.ndarray, delay_samples: int,
                     hilbert_transform_axis: int = 1):
            self.rf_raw_data_3d = rf_raw_data_3d
            self.rf_no_tgc_raw_data_3d = rf_no_tgc_raw_data_3d
            self.default_frame = default_frame
            self.hilbert_transform_axis = hilbert_transform_axis
            self.rf_sampling_rate = rf_sampling_rate
            self.full_depth_mm = full_depth_mm
            self.delay_samples = delay_samples
        
        ###################################################################################
          
        def image_envelope_2d(self, envelope_type: str, title: str, clip_fact: float, dyn_range: float) -> None:
            """
            Plots a 2D signal envelope in decibels.

            This function takes a 2D array representing a signal envelope, applies 
            a rotation and flipping transformation, converts it to a logarithmic 
            decibel scale, applies clipping and normalization, and displays it as an image plot.

            Args:
                envelope_type (str): 'TGC' or 'No TGC'
                title (str): The title of the plot.
                clip_fact (float): Clipping factor for dynamic range.
                dyn_range (float): Dynamic range in dB.

            Returns:
                None
            """
            logging.info("Starting the plot function.")
                        
            if envelope_type == "TGC":
                tgc_signal_2d = self.rf_raw_data_3d[:, :, self.default_frame]
                envelope = get_signal_envelope_xd(tgc_signal_2d, hilbert_transform_axis=self.hilbert_transform_axis)
            elif envelope_type == "No TGC":
                no_tgc_signal_2d = self.rf_no_tgc_raw_data_3d[:, :, self.default_frame]
                envelope = get_signal_envelope_xd(no_tgc_signal_2d, hilbert_transform_axis=self.hilbert_transform_axis)
            else:
                raise ValueError("Invalid envelope type. Use 'TGC' or 'No TGC'.")
            
            # Flip the rotated array horizontally
            rotated_flipped_array = self.rotate_flip(envelope)

            log_envelope_2d = 20 * np.log10(np.abs(1 + rotated_flipped_array))

            # Step 2: Clip and normalize
            clipped_max = clip_fact * np.amax(log_envelope_2d)
            log_envelope_2d = np.clip(log_envelope_2d, clipped_max - dyn_range, clipped_max)
            log_envelope_2d -= np.amin(log_envelope_2d)
            log_envelope_2d *= (255 / np.amax(log_envelope_2d))

            logging.debug("Calculated and normalized log envelope 2D.")

            plt.figure(figsize=(8, 6))
            plt.imshow(log_envelope_2d, cmap='gray', aspect='auto')
            plt.title(title)
            plt.colorbar()
            logging.info("Displayed 2D Signal Envelope.")

            plt.tight_layout()
            plt.show()
            logging.info("Plotting completed and displayed.")

        ###################################################################################

        def plot_1d_signal_and_fft(self, signal_type: str, title: str):
            """
            Plots a 1D signal and its corresponding FFT.
            
            Args:
                signal_type (str): Type of the signal to be plotted ('TGC' or 'No TGC').
                title (str): Title for the plots.
            """
            if signal_type == "TGC":
                tgc_signal_2d = self.rf_raw_data_3d[:, :, self.default_frame]
                signal_1d = tgc_signal_2d[tgc_signal_2d.shape[0] // 2, :]
            elif signal_type == "No TGC":
                no_tgc_signal_2d = self.rf_no_tgc_raw_data_3d[:, :, self.default_frame]
                signal_1d = no_tgc_signal_2d[no_tgc_signal_2d.shape[0] // 2, :]
            else:
                raise ValueError("Invalid signal type. Use 'TGC' or 'No TGC'.")
                
            sampling_rate_Hz = ClariusParser.extract_first_num(self.rf_sampling_rate) * 1e6
                            
            # Get envelope
            envelope_1d = get_signal_envelope_xd(signal_1d, hilbert_transform_axis=0)
            
            # Set trimmed imaging depth array in cm
            trimmed_depth_array_1d_cm = np.array(self.full_depth_mm[self.delay_samples:] * 0.1, dtype=np.float64)  # Convert mm to cm

            # Calculate FFT
            fft_signal = np.fft.fft(signal_1d)
            fft_magnitude = np.abs(fft_signal)

            # Frequency axis in MHz using the sampling frequency
            num_samples = len(signal_1d)
            freq_Hz = np.fft.fftfreq(num_samples, d=(1 / (sampling_rate_Hz)))  # Frequency in Hz

            # Only take positive frequencies
            positive_freq_indices = freq_Hz >= 0
            freq_positive_MHz = freq_Hz[positive_freq_indices] / 1e6
            fft_magnitude_positive = fft_magnitude[positive_freq_indices]

            # Create figure
            plt.figure(figsize=(14, 4))

            # Plot the original signal with envelope
            plt.subplot(1, 2, 1)  # 1 row, 2 columns, first subplot
            plt.plot(trimmed_depth_array_1d_cm, signal_1d, color='blue', label='Signal')  
            plt.plot(trimmed_depth_array_1d_cm, envelope_1d, color='red', linestyle='dashed', label='Envelope')  
            plt.title(f'1D Signal Plot {title}')
            plt.xlabel('Depth (cm)')  
            plt.ylabel('Amplitude')
            plt.legend()  # Add legend
            plt.grid(True)

            # Plot the positive FFT
            plt.subplot(1, 2, 2)  # 1 row, 2 columns, second subplot
            plt.plot(freq_positive_MHz, fft_magnitude_positive, color='green')  
            plt.title(f'FFT of Signal {title}')
            plt.xlabel('Frequency (MHz)')  
            plt.ylabel('Magnitude')
            plt.grid(True)

            plt.tight_layout()  
            plt.show()
            
        ###################################################################################
        @staticmethod
        def rotate_flip(two_dimension_array: np.ndarray) -> np.ndarray:
            """
            Rotates the input 2D array counterclockwise by 90 degrees and then flips it vertically.
            
            Args:
                two_dimension_array (np.ndarray): The input 2D array to be transformed.
            
            Returns:
                np.ndarray: The rotated and flipped 2D array.
            """
            # Rotate the input array counterclockwise by 90 degrees
            rotated_array = np.rot90(two_dimension_array)
            
            # Flip the rotated array horizontally
            rotated_flipped_array = np.flipud(rotated_array)
            
            return rotated_flipped_array
        
    ###################################################################################
    class ClariusInfoStruct(InfoStruct):
        """
        ClariusInfoStruct is a subclass of InfoStruct that represents information 
        about an ultrasound scan's data structure. 

        Attributes:
            samplesPerLine (int): The number of samples per line in the scan.
            numLines (int): The total number of lines in the scan.
            sampleSize (str): The size of each sample, typically represented as a string.
        """
        
        def __init__(self):
            """
            Initializes a ClariusInfoStruct object with essential attributes related 
            to ultrasound scan data structure.
            """
            super().__init__()
            
            self.samplesPerLine: int  # Number of samples per line
            self.numLines: int  # Total number of lines
            self.sampleSize: str  # Size of each sample
    
###################################################################################



# entrypoint function
###################################################################################

def clariusRfParser(imgFilename: str,
                    imgTgcFilename: str,
                    infoFilename: str, 
                    phantomFilename: str,
                    phantomTgcFilename: str,
                    phantomInfoFilename: str,
                    visualize: bool = False,
                    use_tgc: bool = False,
                    probe_at_bottom: bool | str | None = "auto") -> tuple:

    main_sample_obj    = ClariusParser(imgFilename, imgTgcFilename, infoFilename, visualize=visualize, use_tgc=use_tgc, probe_at_bottom=probe_at_bottom)
    phantom_sample_obj = ClariusParser(phantomFilename, phantomTgcFilename, phantomInfoFilename, visualize=visualize, use_tgc=use_tgc, probe_at_bottom=probe_at_bottom)

    imgData       = main_sample_obj.clarius_data_struct
    imgInfo       = main_sample_obj.clarius_info_struct
    refData       = phantom_sample_obj.clarius_data_struct
    refInfo       = phantom_sample_obj.clarius_info_struct

    # Geometry comes from the scan; the phantom should match it.
    scanConverted = main_sample_obj.scan_converted

    return imgData, imgInfo, refData, refInfo, scanConverted

###################################################################################

def clariusRfParserWrapper(img_folder: str, ref_folder: str, visualize: bool = False, use_tgc: bool = False,
                           probe_at_bottom: bool | str | None = "auto") \
    -> Tuple[DataOutputStruct, InfoStruct, DataOutputStruct, InfoStruct]:
    """Parse Clarius RF data. Entry-point of entire parser.

    Args:
        img_folder (str): The folder path containing the Clarius RF data files
        ref_folder (str): The folder path containing the Clarius RF phantom data files

    Returns:
        Tuple: Image data, image info, phantom data, and phantom info.
    """
    # Convert to Path objects
    img_folder = Path(img_folder)
    ref_folder = Path(ref_folder)
    
    # Find required files in image folder
    img_raw_files = list(img_folder.glob("*rf.raw"))
    img_tgc_files = list(img_folder.glob("*rf.tgc.yml"))     # per-frame RF gain (auto gain on); not env.tgc.yml
    img_info_files = list(img_folder.glob("*rf.yml"))
    
    # Find required files in reference folder
    ref_raw_files = list(ref_folder.glob("*rf.raw"))
    ref_tgc_files = list(ref_folder.glob("*rf.tgc.yml"))
    ref_info_files = list(ref_folder.glob("*rf.yml"))
    
    # Check if we found required files
    assert len(img_raw_files) == 1, f"Exactly 1 rf.raw file must be in {img_folder}, found {len(img_raw_files)}"
    assert len(img_info_files) == 1, f"Exactly 1 rf.yml file must be in {img_folder}, found {len(img_info_files)}"
    assert len(ref_raw_files) == 1, f"Exactly 1 rf.raw file must be in {ref_folder}, found {len(ref_raw_files)}"
    assert len(ref_info_files) == 1, f"Exactly 1 rf.yml file must be in {ref_folder}, found {len(ref_info_files)}"
    
    # Get paths
    img_raw = str(img_raw_files[0])
    img_info = str(img_info_files[0])
    ref_raw = str(ref_raw_files[0])
    ref_info = str(ref_info_files[0])
    if not len(img_tgc_files):
        img_tgc = None
    else:
        assert len(img_tgc_files) == 1, f"At most 1 rf.tgc.yml file may be in {img_folder}, found {len(img_tgc_files)}"
        img_tgc = str(img_tgc_files[0])
    if not len(ref_tgc_files):
        ref_tgc = None
    else:
        assert len(ref_tgc_files) == 1, f"At most 1 rf.tgc.yml file may be in {ref_folder}, found {len(ref_tgc_files)}"
        ref_tgc = str(ref_tgc_files[0])
    
    # Use the existing clariusRfParser function from clarius.py
    return clariusRfParser(
        imgFilename=img_raw,
        imgTgcFilename=img_tgc,
        infoFilename=img_info,
        phantomFilename=ref_raw,
        phantomTgcFilename=ref_tgc,
        phantomInfoFilename=ref_info,
        visualize=visualize,
        use_tgc=use_tgc,
        probe_at_bottom=probe_at_bottom
    ) 
    
def clarius_sampling_frequency(path: str) -> float:
    """Sampling frequency (Hz) from the rf.yml belonging to a Clarius scan path, without loading it.

    path: the *rf.raw (or any file in the capture folder), the capture folder, or a .tar
    (whose '<name>_extracted' folder must already exist, i.e. the scan was loaded once).
    """
    p = Path(path)
    if p.suffix == ".tar":
        folder = p.with_name(p.stem + "_extracted")
    elif p.is_dir():
        folder = p
    else:
        folder = p.parent
    ymls = sorted(folder.glob("*rf.yml")) if folder.is_dir() else []   # this folder only (a capture's output)
    if len(ymls) != 1:
        raise FileNotFoundError(f"Expected exactly 1 rf.yml for {path} (looked in {folder}), found {len(ymls)}")
    with open(ymls[0], "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip().lower().startswith("sampling rate"):
                m = re.search(r"([\d.]+)\s*([kMG]?)Hz", line)
                if m:
                    return float(m.group(1)) * {"": 1, "k": 1e3, "M": 1e6, "G": 1e9}[m.group(2)]
    raise ValueError(f"No 'sampling rate' entry in {ymls[0]}")


def clarius_software_version(path: str) -> str:
    """'software version' (e.g. '13.0.0-13049d') from the rf.yml belonging to a Clarius scan path, without loading
    it. path as clarius_sampling_frequency."""
    p = Path(path)
    folder = p.with_name(p.stem + "_extracted") if p.suffix == ".tar" else (p if p.is_dir() else p.parent)
    ymls = sorted(folder.glob("*rf.yml")) if folder.is_dir() else []
    if len(ymls) != 1:
        raise FileNotFoundError(f"Expected exactly 1 rf.yml for {path} (looked in {folder}), found {len(ymls)}")
    with open(ymls[0], "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip().lower().startswith("software version"):
                return line.split(":", 1)[1].strip()
    raise ValueError(f"No 'software version' entry in {ymls[0]}")

###################################################################################

# rf.yml entries that must agree between the sample and the reference (acquisition settings that change the
# spectra), plus "receive filter" (the focus zones' receive filters). Not compared: time stamp, frame count / rate,
# software version, the per-line list, size (the shape check covers it) and the rest of "focus" (its depth and
# transmit frequency repeat "focal depth" / "transmit frequency").
CLARIUS_COMPARED_SETTINGS = ("probe", "transmit frequency", "transmit pulse", "imaging depth", "focal depth",
                             "auto gain", "mla", "tgc", "sampling rate", "delay samples", "receive filter")

# probe versions Clarius reports differently for the same probe (same elements / pitch / radius): the pancreas study's
# C3 captures say "hd", its reference phantom captures "hd3"; the in vivo liver C3 captures say "hd3", the
# L1 phantom reference captures "v3". Each name maps to the one it is compared as.
CLARIUS_PROBE_VERSION_ALIASES = {"hd3": "hd", "v3": "hd"}


def _probe_key(probe):
    if not isinstance(probe, dict):
        return probe
    version = probe.get("version")
    return {**probe, "version": CLARIUS_PROBE_VERSION_ALIASES.get(str(version).lower(), version)}


def clarius_setting_equal(key: str, a, b) -> bool:
    """Two values of one compared setting agree (the probe version through CLARIUS_PROBE_VERSION_ALIASES)."""
    if key == "probe":
        return _probe_key(a) == _probe_key(b)
    return a == b


def clarius_rf_settings(path: str) -> dict:
    """The rf.yml acquisition settings (CLARIUS_COMPARED_SETTINGS) of a Clarius capture.

    path: the *rf.raw, its capture folder, or a .tar (as clarius_sampling_frequency).
    """
    p = Path(path)
    folder = p.with_name(p.stem + "_extracted") if p.suffix == ".tar" else (p if p.is_dir() else p.parent)
    ymls = sorted(folder.rglob("*rf.yml")) if p.suffix == ".tar" else sorted(folder.glob("*rf.yml"))
    if len(ymls) != 1:
        raise FileNotFoundError(f"Expected exactly 1 rf.yml for {path} (looked in {folder}), found {len(ymls)}")
    with open(ymls[0], "r", encoding="utf-8", errors="ignore") as f:
        data = yaml.safe_load(f) or {}
    out = {k: data.get(k) for k in CLARIUS_COMPARED_SETTINGS}
    filters = []
    for zone in data.get("focus") or []:
        for rx in (zone or {}).get("receive") or []:
            if rx not in filters:
                filters.append(rx)
    out["receive filter"] = filters or None
    return out


def _setting_text(value) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{k}: {v}" if v is not None else str(k) for k, v in value.items())
    if isinstance(value, list):
        return "; ".join(_setting_text(v) for v in value)
    return "not set" if value is None else str(value)


def clarius_settings_mismatches(scan_path: str, phantom_paths) -> list:
    """One line per rf.yml setting that differs between the sample and any reference capture."""
    sample = clarius_rf_settings(scan_path)
    refs = []
    for p in phantom_paths:
        q = Path(p)
        name = q.parent.name if q.suffix == ".raw" else q.stem
        refs.append((name, clarius_rf_settings(p)))
    out = []
    for key in CLARIUS_COMPARED_SETTINGS:
        differing = {}
        for name, settings in refs:
            if not clarius_setting_equal(key, settings[key], sample[key]):
                differing.setdefault(_setting_text(settings[key]), []).append(name)
        for value, names in differing.items():
            which = (names[0] if len(names) == 1 else "all reference captures" if len(names) == len(refs)
                     else f"{len(names)} of {len(refs)} reference captures: {', '.join(names)}")
            out.append(f"{key}: sample {_setting_text(sample[key])}, reference {value} [{which}]")
    return out

###################################################################################

def clariusRfPhantomParser(ref_folder: str, visualize: bool = False, use_tgc: bool = False,
                           probe_at_bottom: bool | str | None = "auto") -> Tuple[DataOutputStruct, InfoStruct]:
    """Parse one extra Clarius reference-phantom folder (no scan). Returns (refData, refInfo).

    Used for the 2nd..Nth reference file when several phantoms are averaged; the first is
    parsed together with the scan by clariusRfParserWrapper.
    """
    ref_folder = Path(ref_folder)
    raw_files = list(ref_folder.glob("*rf.raw"))
    info_files = list(ref_folder.glob("*rf.yml"))
    tgc_files = list(ref_folder.glob("*rf.tgc.yml"))      # per-frame RF gain (auto gain on); not env.tgc.yml
    assert len(raw_files) == 1, f"Exactly 1 rf.raw file must be in {ref_folder}, found {len(raw_files)}"
    assert len(info_files) == 1, f"Exactly 1 rf.yml file must be in {ref_folder}, found {len(info_files)}"
    assert len(tgc_files) <= 1, f"At most 1 rf.tgc.yml file may be in {ref_folder}, found {len(tgc_files)}"
    tgc = str(tgc_files[0]) if tgc_files else None
    obj = ClariusParser(str(raw_files[0]), tgc, str(info_files[0]), visualize=visualize,
                        use_tgc=use_tgc, probe_at_bottom=probe_at_bottom)
    return obj.clarius_data_struct, obj.clarius_info_struct

###################################################################################