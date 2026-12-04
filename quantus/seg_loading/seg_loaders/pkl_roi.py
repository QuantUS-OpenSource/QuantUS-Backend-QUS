import pickle
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from ..decorators import extensions
from ...data_objs.seg import BmodeSeg
from ...data_objs.image import UltrasoundRfImage, as_path_list
from ...image_loading.frame_selection import roi_frames_to_positions

def rf_frame_shape(image_data: UltrasoundRfImage) -> tuple:
    """(samples, A-lines) of one RF frame."""
    rf = image_data.rf_data
    if rf.ndim not in (2, 3):
        raise ValueError("RF data must be 2D (or 2D + frames) for this parser.")
    return tuple(int(v) for v in rf.shape[-2:])


def rf_mask_from_spline(lines, samples, frame_shape: tuple) -> np.ndarray:
    """ROI mask on the RF grid (samples x A-lines) from a closed outline in RF indices: the polygon filled,
    boundary pixels included (how pkl_roi has always drawn the mask)."""
    mask = Image.new("L", (frame_shape[1], frame_shape[0]), 0)
    ImageDraw.Draw(mask).polygon([(float(x), float(y)) for x, y in zip(lines, samples)], outline=1, fill=1)
    return np.array(mask).astype(bool)


def rf_spline_from_sc(image_data: UltrasoundRfImage, x, y) -> tuple:
    """Scan-converted pixel outline (x, y) -> RF indices (A-lines, samples), interpolating xmap / ymap
    bilinearly over the pixels inside the sector (so an edge point is not pulled towards the zeros outside it).
    No scan conversion: (x, y) already are (A-line, sample)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if image_data.sc_bmode is None:
        return x, y
    from scipy.ndimage import map_coordinates
    xmap, ymap = np.asarray(image_data.xmap, float), np.asarray(image_data.ymap, float)
    sc = np.asarray(image_data.sc_bmode)
    sc = sc[0] if sc.ndim == 3 else sc
    valid = (sc > 0).astype(float) if sc.shape == xmap.shape else np.ones_like(xmap)
    coords = np.vstack([np.clip(y, 0, xmap.shape[0] - 1), np.clip(x, 0, xmap.shape[1] - 1)])
    w = map_coordinates(valid, coords, order=1)
    lines = map_coordinates(xmap * valid, coords, order=1)
    samples = map_coordinates(ymap * valid, coords, order=1)
    ok = w > 1e-6
    lines[ok] /= w[ok]
    samples[ok] /= w[ok]
    near = (np.rint(coords[0]).astype(int), np.rint(coords[1]).astype(int))   # no valid neighbour: nearest pixel
    lines[~ok], samples[~ok] = xmap[near][~ok], ymap[near][~ok]
    return lines, samples


def rf_roi_keys(image_data: UltrasoundRfImage, lines, samples, mask: np.ndarray = None) -> dict:
    """ROI pickle keys in RF indices (0-based), which pkl_roi uses ahead of "Spline X" / "Spline Y":
    "RF Spline A-lines" / "RF Spline Samples" (the outline), and "RF Mask" (bool, samples x A-lines, cropped to
    its bounding box) with "RF Mask Origin (sample, A-line)" and "RF Mask Frame Shape (samples, A-lines)".
    mask: the ROI's own mask on the RF grid (default: the outline filled, as pkl_roi draws it)."""
    shape = rf_frame_shape(image_data)
    if mask is None:
        mask = rf_mask_from_spline(lines, samples, shape)
    keys = {"RF Spline Samples": tuple(float(v) for v in samples),
            "RF Spline A-lines": tuple(float(v) for v in lines)}
    keys.update(rf_mask_keys(mask, shape))
    return keys


def rf_mask_keys(mask: np.ndarray, frame_shape: tuple, packed: bool = False) -> dict:
    """"RF Mask" (bool, cropped to its bounding box), "RF Mask Origin (sample, A-line)" and
    "RF Mask Frame Shape (samples, A-lines)" of a mask on the RF grid ({} if the mask is empty).
    packed: the crop as bits instead ("RF Mask Bits", np.packbits of the crop, row-major, with
    "RF Mask Crop Shape (samples, A-lines)"): 8x smaller, used for the per-frame masks of a cine; a full
    rectangle (fan / rectangle ROI) stores no bits, only "RF Mask Is Rectangle": True."""
    mask = np.asarray(mask, bool)[:frame_shape[0], :frame_shape[1]]
    r, c = np.nonzero(mask)
    if not r.size:
        return {}
    crop = mask[r.min():r.max() + 1, c.min():c.max() + 1]
    keys = {"RF Mask Origin (sample, A-line)": (int(r.min()), int(c.min())),
            "RF Mask Frame Shape (samples, A-lines)": tuple(int(v) for v in frame_shape)}
    if packed:
        keys["RF Mask Crop Shape (samples, A-lines)"] = tuple(int(v) for v in crop.shape)
        if crop.all():                       # a fan / rectangle: a full rectangle on the RF grid, no bits needed
            keys["RF Mask Is Rectangle"] = True
        else:
            keys["RF Mask Bits"] = np.packbits(crop, axis=None)
    else:
        keys["RF Mask"] = crop.copy()
    return keys


def save_roi_mat(pkl_path, roi_info: dict, vertices_mm=None) -> Path:
    """Write the ROI next to its pickle as <name>.mat for MATLAB: a struct ROI with fields
    (mask, sample_range, line_range, depth_range_mm, vertices_mm, fLow_MHz / fHigh_MHz / BW_MHz,
    image_size, shape, title, created) plus the RF outline. MATLAB conventions: indices 1-based, mask logical
    over the full RF frame (samples x A-lines), frames 1-based. Needs the RF keys of rf_roi_keys in roi_info.
    vertices_mm: outline as (lateral mm, depth mm); default roi_info["ROI Outline mm"] if saved."""
    from scipy.io import savemat
    shape = tuple(int(v) for v in roi_info["RF Mask Frame Shape (samples, A-lines)"])
    mask = saved_rf_mask(roi_info, shape).astype(bool)
    r, c = np.nonzero(mask)
    roi = {
        "mask": mask,
        "sample_range": np.array([r.min() + 1, r.max() + 1], dtype=float),
        "line_range": np.array([c.min() + 1, c.max() + 1], dtype=float),
        "image_size": np.array(shape, dtype=float),
        "rf_spline_samples": np.asarray(roi_info["RF Spline Samples"], float) + 1,
        "rf_spline_lines": np.asarray(roi_info["RF Spline A-lines"], float) + 1,
        "title": str(roi_info.get("Scan Name", "")),
        "created": str(roi_info.get("Created", "")),
        "source": str(roi_info.get("Source", "QuantUS")),
        "shape": "drawn" if roi_info.get("ROI Shape") == "drawn" else
                 ("sector_or_rectangle" if mask[r.min():r.max() + 1, c.min():c.max() + 1].all() else "drawn"),
    }
    if roi_info.get("Depth Range mm") is not None:
        roi["depth_range_mm"] = np.asarray(roi_info["Depth Range mm"], float)
    if vertices_mm is None and roi_info.get("ROI Outline mm") is not None:
        vertices_mm = roi_info["ROI Outline mm"]
    if vertices_mm is not None:
        roi["vertices_mm"] = np.column_stack([np.asarray(vertices_mm[0], float), np.asarray(vertices_mm[1], float)])
    band = roi_info.get("Band MHz")
    if band is not None:
        roi.update({"fLow_MHz": float(band[0]), "fHigh_MHz": float(band[1]), "BW_MHz": float(band[1] - band[0])})
    for key, field in (("Liver Capsule Shallowest Depth mm (shown frame, inside the dashed sector; None: off)",
                        "capsule_depth_mm"),
                       ("ROI Top Below Liver Capsule mm (closest beam line, along the beam; None: off)",
                        "roi_top_below_capsule_mm")):
        if roi_info.get(key) is not None:          # Guided / Automatic ROI with the liver capsule option on
            roi[field] = float(roi_info[key])
    if roi_info.get("All Rows Usable") is not None:
        roi["AllRowsUsable"] = bool(roi_info["All Rows Usable"])
    bandpass = roi_info.get("RF Bandpass")           # zero-phase Butterworth band-pass applied to the RF (manual ROI)
    if bandpass:
        roi.update({"bandpass_low_MHz": float(bandpass["low_mhz"]), "bandpass_high_MHz": float(bandpass["high_mhz"]),
                    "bandpass_order": float(bandpass.get("order", 4)),
                    "bandpass_reference": bool(bandpass.get("reference", True))})
    if roi_info.get("Frame") is not None:
        roi["frame"] = float(roi_info["Frame"]) + 1
    if roi_info.get("Frames"):
        roi["frames"] = np.asarray(roi_info["Frames"], float) + 1
    per_frame = roi_info.get("Liver Capsule Per Frame mm (frame: (shallowest depth, ROI top below capsule); None: off)")
    if per_frame and roi_info.get("Frames"):
        # one value per analysed frame, in the order of ROI.frames (NaN: not measured)
        vals = [per_frame.get(f, per_frame.get(int(f), (None, None))) for f in roi_info["Frames"]]
        roi["frame_capsule_depth_mm"] = np.array([np.nan if v[0] is None else v[0] for v in vals], dtype=float)
        roi["frame_roi_top_below_capsule_mm"] = np.array([np.nan if v[1] is None else v[1] for v in vals], dtype=float)
    frame_masks = roi_info.get("Frame RF Masks")
    if frame_masks and roi_info.get("Frames"):
        # one mask per analysed frame, in the order of ROI.frames: samples x A-lines x frames (logical), plus each
        # frame's [first last] sample and A-line (1-based; for a fan / rectangle that is the whole ROI)
        stack, s_rng, l_rng = [], [], []
        for f in roi_info["Frames"]:
            m = saved_rf_mask(frame_masks.get(f, frame_masks.get(int(f), {})), shape)
            m = mask if m is None else m.astype(bool)
            fr, fc = np.nonzero(m)
            stack.append(m)
            s_rng.append([fr.min() + 1, fr.max() + 1])
            l_rng.append([fc.min() + 1, fc.max() + 1])
        roi["frame_masks"] = np.stack(stack, axis=2)
        roi["frame_sample_ranges"] = np.array(s_rng, dtype=float)
        roi["frame_line_ranges"] = np.array(l_rng, dtype=float)
    path = Path(pkl_path).with_suffix(".mat")
    savemat(str(path), {"ROI": roi}, do_compression=True)
    return path


def saved_rf_mask(roi_info: dict, frame_shape: tuple):
    """The saved "RF Mask" (or packed "RF Mask Bits") pasted into a full frame, or None (not saved / saved for a
    different RF size)."""
    crop = roi_info.get("RF Mask")
    if crop is None and roi_info.get("RF Mask Is Rectangle"):
        crop = np.ones(roi_info["RF Mask Crop Shape (samples, A-lines)"], bool)
    elif crop is None and roi_info.get("RF Mask Bits") is not None:
        h, w = roi_info["RF Mask Crop Shape (samples, A-lines)"]
        crop = np.unpackbits(np.asarray(roi_info["RF Mask Bits"], np.uint8), count=h * w).reshape(h, w)
    if crop is None or tuple(roi_info.get("RF Mask Frame Shape (samples, A-lines)", ())) != tuple(frame_shape):
        return None
    r0, c0 = roi_info["RF Mask Origin (sample, A-line)"]
    full = np.zeros(frame_shape, dtype=np.uint8)
    full[r0:r0 + crop.shape[0], c0:c0 + crop.shape[1]] = np.asarray(crop, bool)
    return full


@extensions(".pkl", ".pickle")
def pkl_roi(image_data: UltrasoundRfImage, seg_path: str, **kwargs) -> BmodeSeg:
    """
    Function for loading ROI data from a pickle file saved from the QuantUS UI.
    All ROI data is exported in the same coordinates as the RF data.

    Cine ROIs: seg.frame_masks = {frame position: mask} for every analysed frame ("Frame RF Masks" holds the
    frames whose ROI differs from the main one, packed as bits; the others are seg_mask).
    The mask is "RF Mask" (RF indices) when the file has one for this RF size; the outline is
    "RF Spline A-lines" / "RF Spline Samples" (RF indices, 0-based) when present; otherwise both come from
    "Spline X" / "Spline Y" (scan-converted pixels when the image is scan converted, mapped to RF indices
    through xmap / ymap; RF indices otherwise). See rf_roi_keys.
    
    Kwargs:
        assert_scan (bool): If True, assert that the scan file name matches the ROI file name.
        assert_phantom (bool): If True, assert that the phantom file name matches the ROI file name.
    """
    out = BmodeSeg()
    
    with open(seg_path, "rb") as f:
        roi_info: dict = pickle.load(f)
    # frames saved as original cine numbers (Guided / Automatic ROI) -> positions among the frames held
    roi_info = roi_frames_to_positions(image_data, roi_info)
    
    if kwargs.get("assert_scan"):
        assert roi_info["Image Name"] == Path(kwargs["scan_path"]).name, 'Scan file name mismatch'
    if kwargs.get("assert_phantom"):
        phantom_name = Path(as_path_list(kwargs["phantom_path"])[0]).name
        assert roi_info["Phantom Name"] == phantom_name, 'Phantom file name mismatch'
    
    spline_x = np.array(roi_info["Spline X"])
    spline_y = np.array(roi_info["Spline Y"])
    if "RF Spline Samples" in roi_info and "RF Spline A-lines" in roi_info:
        # outline saved in RF indices (0-based A-line, sample): used as is, so the ROI does not move when the
        # scan conversion changes; Spline X / Y stays for drawing on the scan-converted image
        if image_data.sc_bmode is not None:
            out.sc_splines = [spline_x, spline_y]
        spline_x = np.array(roi_info["RF Spline A-lines"], dtype=float)
        spline_y = np.array(roi_info["RF Spline Samples"], dtype=float)
    elif image_data.sc_bmode is not None:
        # Define the ROI spline on the same coordinates as the RF data
        rf_spline_x = np.array([image_data.xmap[int(y), int(x)] for x, y in zip(spline_x, spline_y)])
        rf_spline_y = np.array([image_data.ymap[int(y), int(x)] for x, y in zip(spline_x, spline_y)])
        out.sc_splines = [spline_x, spline_y]
        spline_x = rf_spline_x; spline_y = rf_spline_y
    
    frame_shape = rf_frame_shape(image_data)
    saved = saved_rf_mask(roi_info, frame_shape)
    if saved is not None:
        out.seg_mask = saved
    else:
        out.seg_mask = rf_mask_from_spline(spline_x, spline_y, frame_shape).astype(np.uint8)
    out.splines = [spline_x, spline_y]
    out.frame = roi_info.get("Frame", 0)
    # cine: each analysed frame's mask ({frame position: samples x A-lines mask}); "Frame RF Masks" holds only the
    # frames whose ROI differs from the main one, the others use seg_mask
    out.frame_masks = {}
    own = roi_info.get("Frame RF Masks")
    if own is not None:
        for f in roi_info.get("Frames") or []:
            m = saved_rf_mask(own[f], frame_shape) if f in own else None
            out.frame_masks[int(f)] = out.seg_mask if m is None else m
    out.seg_name = Path(seg_path).stem
    
    return out