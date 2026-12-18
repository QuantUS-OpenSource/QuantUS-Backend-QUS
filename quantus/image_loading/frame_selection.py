"""Cine frame selection: quick per-frame quality checks and keeping only the chosen frames.

frame_quality(image) -> FrameQuality
    Fast checks (a second or two for ~100 frames) to help spot poor frames before analysis:
      motion      1 - correlation of the frame's B-mode with its neighbouring frames (probe / tissue
                  motion or a frame that does not match the rest of the cine)
      level_db    mean echo power of the RF frame, dB relative to the median frame (gain changes,
                  loss of contact, dropouts)
    A frame is flagged (never excluded automatically) when a value is an outlier for this cine.

subset_frames(image, frames) -> UltrasoundRfImage
    A copy of the image with only those frames (rf_data, bmode, sc_bmode); reference phantom data and
    geometry are shared. image.frame_indices holds each kept frame's original 0-based cine index.
"""

import copy
from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np

MOTION_MIN = 0.10          # flagged motion must also exceed the cine's median by this much (1 - correlation)
LEVEL_MIN_DB = 3.0         # flagged echo level must also be this far (dB) from the median frame
OUTLIER_Z = 3.5            # robust z (median / MAD) beyond which a value is an outlier


@dataclass
class FrameQuality:
    motion: np.ndarray                       # (n,) 1 - mean correlation with the neighbouring frames
    level_db: np.ndarray                     # (n,) mean RF power, dB relative to the median frame
    motion_limit: float = np.inf             # flag thresholds used
    level_limit_db: float = np.inf
    flags: List[List[str]] = field(default_factory=list)   # reasons per frame ("motion", "echo level")

    @property
    def flagged(self) -> List[int]:
        return [k for k, f in enumerate(self.flags) if f]

    def reasons(self, k: int) -> str:
        """'motion, echo level' or '' for frame k (0-based position in this cine)."""
        return ", ".join(self.flags[k]) if 0 <= k < len(self.flags) else ""


def _robust_limit(values: np.ndarray, floor: float) -> float:
    """Upper outlier limit: median + max(OUTLIER_Z robust SD, floor)."""
    med = float(np.median(values))
    mad = 1.4826 * float(np.median(np.abs(values - med)))
    return med + max(OUTLIER_Z * mad, floor)


def frame_quality(image, axial_step: int = 4) -> FrameQuality:
    """Quick per-frame checks of a 2D cine (rf_data (frames, samples, lines)). See the module docstring."""
    rf = np.asarray(image.rf_data)
    if rf.ndim != 3:
        raise ValueError("frame_quality needs a 2D cine: rf_data of shape (frames, samples, lines)")
    n = rf.shape[0]

    # echo level: mean RF power per frame, dB vs the median frame
    power = np.array([np.mean(np.square(rf[k], dtype=np.float64)) for k in range(n)])
    with np.errstate(divide="ignore"):
        p_db = 10 * np.log10(np.maximum(power, 1e-30))
    level_db = p_db - float(np.median(p_db))

    # motion: correlation of each frame's B-mode (log envelope, decimated axially) with its neighbours
    bm = getattr(image, "bmode", None)
    bm = np.asarray(bm, dtype=np.float32) if bm is not None and np.ndim(bm) == 3 and len(bm) == n else None
    if bm is None:
        env = np.abs(rf[:, ::axial_step, :]).astype(np.float32)
        bm = 20 * np.log10(np.maximum(env, 1e-6))
    else:
        bm = bm[:, ::axial_step, :]
    flat = bm.reshape(n, -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(flat, axis=1)
    norm[norm == 0] = 1.0
    corr_next = np.einsum("ij,ij->i", flat[:-1], flat[1:]) / (norm[:-1] * norm[1:]) if n > 1 else np.array([])
    motion = np.zeros(n)
    for k in range(n):
        neighbours = ([corr_next[k - 1]] if k > 0 else []) + ([corr_next[k]] if k < n - 1 else [])
        motion[k] = 1 - float(np.mean(neighbours)) if neighbours else 0.0

    q = FrameQuality(motion=motion, level_db=level_db)
    if n >= 3:
        q.motion_limit = _robust_limit(motion, MOTION_MIN)
        q.level_limit_db = _robust_limit(np.abs(level_db), LEVEL_MIN_DB)
    q.flags = [[] for _ in range(n)]
    for k in range(n):
        if motion[k] > q.motion_limit:
            q.flags[k].append("motion")
        if abs(level_db[k]) > q.level_limit_db:
            q.flags[k].append("echo level")
    return q


def cine_frame_indices(image) -> np.ndarray:
    """Original 0-based cine index of each frame the image holds (all frames if it was never subset)."""
    idx = getattr(image, "frame_indices", None)
    if idx is not None:
        return np.asarray(idx, dtype=int)
    rf = getattr(image, "rf_data", None)
    n = rf.shape[0] if rf is not None and np.ndim(rf) == 3 else 1
    return np.arange(n)


def subset_frames(image, frames: Sequence[int]):
    """Copy of a 2D cine image keeping only `frames` (0-based positions in this image, any order;
    kept in ascending order). rf_data / bmode / sc_bmode stay 3D even for one frame; the reference
    phantom data and the geometry are shared with the original. frame_indices maps each kept frame to
    its original cine index (composes with an earlier subset)."""
    rf = np.asarray(image.rf_data)
    if rf.ndim != 3:
        raise ValueError("subset_frames needs a 2D cine: rf_data of shape (frames, samples, lines)")
    keep = sorted({int(f) for f in frames})
    if not keep:
        raise ValueError("Select at least one frame")
    if keep[0] < 0 or keep[-1] >= rf.shape[0]:
        raise ValueError(f"Frame positions must be between 0 and {rf.shape[0] - 1} (0-based)")
    out = copy.copy(image)
    out.rf_data = rf[keep]
    for name, ndim in (("bmode", 3), ("sc_bmode", 3), ("rf_tgc_db", 2)):    # per-frame arrays
        arr = getattr(image, name, None)
        if arr is not None and np.ndim(arr) == ndim and len(arr) == rf.shape[0]:
            setattr(out, name, np.asarray(arr)[keep])
    out.frame_indices = cine_frame_indices(image)[keep]
    return out


# ---------------------------------------------------------------- frame numbers in saved ROI files
# ROI files store frames as original 0-based cine indices ("Frame Numbering": "cine"), so they stay valid
# whichever frames were excluded. Positions are 0-based indices into the frames the image holds.
CINE_NUMBERING = "cine"
_FRAME_LIST_KEYS = ("Frames", "Accepted Frames", "Automatic ROI Frames Searched", "Frame ROIs Drawn By Hand",
                    "Frames Left Out")
_FRAME_DICT_KEYS = ("Frame Checks", "Frame ROIs", "Frame Use Set By Hand", "Frame Splines", "Frame ROI Shapes",
                    "Frame RF Masks",
                    "Liver Capsule Per Frame mm (frame: (shallowest depth, ROI top below capsule); None: off)")


def roi_frames_to_cine(image, info: dict) -> dict:
    """ROI info with frame positions -> original cine indices (for saving)."""
    out = dict(info)
    idx = cine_frame_indices(image)
    conv = lambda p: int(idx[int(p)])
    if out.get("Frame") is not None:
        out["Frame"] = conv(out["Frame"])
    if out.get("Frame Range") is not None:
        out["Frame Range"] = tuple(conv(p) for p in out["Frame Range"])
    for key in _FRAME_LIST_KEYS:
        if out.get(key) is not None:
            out[key] = [conv(p) for p in out[key]]
    for key in _FRAME_DICT_KEYS:
        if isinstance(out.get(key), dict):
            out[key] = {conv(p): v for p, v in out[key].items()}
    out["Frame Numbering"] = CINE_NUMBERING
    out["Cine Frames"] = [int(i) for i in idx]          # the frames that were included when this was saved
    return out


def roi_frames_to_positions(image, info: dict) -> dict:
    """ROI info as loaded -> frame positions in the image (files without "Frame Numbering": unchanged).
    Frames not held by the image are dropped from lists; "Frame" not held raises ValueError."""
    if not info or info.get("Frame Numbering") != CINE_NUMBERING:
        return info
    out = dict(info)
    pos = {int(c): k for k, c in enumerate(cine_frame_indices(image))}
    if out.get("Frame") is not None:
        f = int(out["Frame"])
        if f not in pos:
            raise ValueError(f"The ROI was drawn on cine frame {f + 1}, which is not among the frames included")
        out["Frame"] = pos[f]
    if out.get("Frame Range") is not None:
        lo, hi = (int(v) for v in out["Frame Range"])
        held = [pos[c] for c in sorted(pos) if lo <= c <= hi]
        out["Frame Range"] = (held[0], held[-1]) if held else None
    for key in _FRAME_LIST_KEYS:
        if out.get(key) is not None:
            out[key] = [pos[int(c)] for c in out[key] if int(c) in pos]
    for key in _FRAME_DICT_KEYS:
        if isinstance(out.get(key), dict):
            out[key] = {pos[int(c)]: v for c, v in out[key].items() if int(c) in pos}
    return out
