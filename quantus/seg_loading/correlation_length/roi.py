"""Interactive ROI support for the power check.

A box dragged on the B-mode (Cartesian mm) becomes a block of RF samples x lines ("sector" ROI:
an annular sector on curvilinear probes, a rectangle on linear ones);
roi_band_check (first_pass.py) gives its band. The accepted ROI
is saved in the QuantUS UI's ROI pickle format, so the standard `pkl_roi` segmentation loader
turns it into the segmentation (scan-converted outline for sector images, RF line/sample outline
otherwise, as the manual ROI drawing does).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

from .first_pass import FirstPassIntersect, ROIBand, inpolygon, roi_band_check


@dataclass
class SectorROI:
    """RF sample rows r1..r2 x lines l1..l2 (0-based, inclusive) and its Cartesian outline (mm)."""
    rows: tuple
    lines: tuple
    x_mm: np.ndarray
    z_mm: np.ndarray
    depth_range_mm: tuple
    band: Optional[ROIBand] = field(default=None, repr=False)
    band_error: Optional[str] = None

    @property
    def mask_shape_ok(self) -> bool:
        return self.rows[1] >= self.rows[0] and self.lines[1] >= self.lines[0]

    def mask(self, n_samples: int, n_lines: int) -> np.ndarray:
        m = np.zeros((n_samples, n_lines), dtype=bool)
        m[self.rows[0]:self.rows[1] + 1, self.lines[0]:self.lines[1] + 1] = True
        return m


def sector_roi_from_box(axial_mm: np.ndarray, lateral_mm: np.ndarray, x0: float, x1: float, z0: float,
                        z1: float) -> SectorROI:
    """Box (lateral x0..x1, depth z0..z1 mm) -> block of RF rows x lines ('sector').

    Rows: the samples on the centre line nearest the box top / bottom. Lines: those whose lateral
    position at the middle row lies inside the box (the nearest one if none). Outline: along the
    top row, down the last line, back along the bottom row, up the first line.
    """
    axial = np.asarray(axial_mm, dtype=float)
    lateral = np.asarray(lateral_mm, dtype=float)
    n_lines = axial.shape[1]
    mid = int(np.sign(n_lines / 2) * np.floor(abs(n_lines / 2) + 0.5)) - 1
    centre = axial[:, mid]
    za, zb = sorted((z0, z1))
    xa, xb = sorted((x0, x1))
    r1, r2 = int(np.argmin(np.abs(centre - za))), int(np.argmin(np.abs(centre - zb)))
    if r2 < r1:
        r1, r2 = r2, r1
    rm = int(np.floor((r1 + r2) / 2 + 0.5))
    inside = np.nonzero((lateral[rm] >= xa) & (lateral[rm] <= xb))[0]
    if inside.size == 0:
        inside = np.array([int(np.argmin(np.abs(lateral[rm] - (xa + xb) / 2)))])
    l1, l2 = int(inside.min()), int(inside.max())
    return sector_roi_from_rows_lines(axial, lateral, (r1, r2), (l1, l2))


def sector_roi_from_rows_lines(axial_mm: np.ndarray, lateral_mm: np.ndarray, rows, lines) -> SectorROI:
    """SectorROI for RF rows r1..r2 x lines l1..l2 (0-based, inclusive), e.g. read back from an ROI
    pickle: outline along the top row, down the last line, back along the bottom row, up the first.
    depth_range_mm: rows r1 / r2 on the centre line."""
    axial = np.asarray(axial_mm, dtype=float)
    lateral = np.asarray(lateral_mm, dtype=float)
    n_rows, n_lines = axial.shape
    (r1, r2), (l1, l2) = sorted(int(v) for v in rows), sorted(int(v) for v in lines)
    if not (0 <= r1 <= r2 < n_rows and 0 <= l1 <= l2 < n_lines):
        raise ValueError(f"ROI rows {r1}-{r2} / lines {l1}-{l2} outside the {n_rows} x {n_lines} RF frame")
    mid = int(np.sign(n_lines / 2) * np.floor(abs(n_lines / 2) + 0.5)) - 1
    cols = np.arange(l1, l2 + 1)
    rr = np.arange(r1, r2 + 1)
    xo = np.concatenate([lateral[r1, cols], lateral[rr, l2], lateral[r2, cols[::-1]], lateral[rr[::-1], l1]])
    zo = np.concatenate([axial[r1, cols], axial[rr, l2], axial[r2, cols[::-1]], axial[rr[::-1], l1]])
    return SectorROI(rows=(r1, r2), lines=(l1, l2), x_mm=xo, z_mm=zo,
                     depth_range_mm=(float(axial[r1, mid]), float(axial[r2, mid])))


FULL_WINDOWS = True   # default: an ROI's band uses only the first-pass windows lying entirely inside it


def blocks_in_roi(fp, roi: SectorROI, full_windows: bool = FULL_WINDOWS) -> np.ndarray:
    """First-pass windows (n_depths, n_blocks) an ROI's band uses: full_windows -- those lying entirely inside the
    ROI's rows x lines (window samples x block lines); otherwise those whose centre is inside it (the edge
    windows then reach about half a window outside the ROI)."""
    if not full_windows:
        return inpolygon(fp.block_x, fp.block_z, roi.x_mm, roi.z_mm)
    half = (int(fp.window_samples) - 1) // 2
    rows = np.asarray(fp.rows, int)
    start = np.asarray(fp.block_start, int).ravel()
    n_lines = int(fp.block_lines)
    m = getattr(roi, "rf_mask", None)
    if m is not None:                                 # a drawn ROI: the whole window inside its mask
        integ = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.int64)
        integ[1:, 1:] = m.cumsum(0).cumsum(1)
        r0 = np.clip(rows - half, 0, m.shape[0])
        r1 = np.clip(rows + half + 1, 0, m.shape[0])
        c0 = np.clip(start, 0, m.shape[1])
        c1 = np.clip(start + n_lines, 0, m.shape[1])
        total = (integ[r1[:, None], c1[None, :]] - integ[r0[:, None], c1[None, :]]
                 - integ[r1[:, None], c0[None, :]] + integ[r0[:, None], c0[None, :]])
        full = ((r1 - r0) == 2 * half + 1)[:, None] & ((c1 - c0) == n_lines)[None, :]
        return full & (total == (2 * half + 1) * n_lines)
    (r1, r2), (l1, l2) = roi.rows, roi.lines
    return (((rows - half >= r1) & (rows + half <= r2))[:, None]
            & ((start >= l1) & (start + n_lines - 1 <= l2))[None, :])


def check_sector_roi(intersect: FirstPassIntersect, roi: SectorROI, require_all_blocks: bool = False,
                     full_windows: bool = FULL_WINDOWS) -> SectorROI:
    """Fill roi.band with roi_band_check on its outline (roi.band_error if no blocks inside).
    require_all_blocks: a depth row is usable only if every first-pass block of it inside the ROI is usable
    (usable_both_2d) as well as its averaged spectrum.
    full_windows: use only the windows lying entirely inside the ROI (blocks_in_roi)."""
    try:
        roi.band, roi.band_error = roi_band_check(intersect, roi.x_mm, roi.z_mm,
                                                  require_all_blocks=require_all_blocks,
                                                  inside=blocks_in_roi(intersect.sample, roi, full_windows)), None
    except ValueError as e:
        roi.band, roi.band_error = None, str(e)
    return roi


def rf_outline_points(roi: SectorROI, max_per_side: int = 100) -> tuple:
    """Closed outline of the ROI in RF coordinates (lines, samples): top row, last line, bottom
    row, first line, each side with at most max_per_side points, corners included."""
    (r1, r2), (l1, l2) = roi.rows, roi.lines

    def side(a, b):
        n = min(abs(b - a) + 1, max_per_side)
        return np.linspace(a, b, n)

    top, right = side(l1, l2), side(r1, r2)
    x = np.concatenate([top, np.full(right.size, l2), top[::-1], np.full(right.size, l1)])
    y = np.concatenate([np.full(top.size, r1), right, np.full(top.size, r2), right[::-1]])
    return x, y


@dataclass
class ShapeROI:
    """A drawn ROI (points / freehand): its outline (lateral, depth mm), its RF-grid mask, and the RF rows / lines
    it spans (bounding). Used like a SectorROI (rows, lines, x_mm, z_mm, depth_range_mm, band)."""
    rows: tuple
    lines: tuple
    x_mm: np.ndarray
    z_mm: np.ndarray
    depth_range_mm: tuple
    rf_mask: np.ndarray = field(repr=False, default=None)
    band: Optional[ROIBand] = field(default=None, repr=False)
    band_error: Optional[str] = None

    @property
    def mask_shape_ok(self) -> bool:
        return self.rf_mask is not None and bool(self.rf_mask.any())

    def mask(self, n_samples: int, n_lines: int) -> np.ndarray:
        return self.rf_mask[:n_samples, :n_lines]


def inside_outline(x_mm, z_mm, lateral_mm: np.ndarray, axial_mm: np.ndarray) -> np.ndarray:
    """Points (lateral, axial mm arrays of any shape) inside the closed outline (x, z mm). Only the points in the
    outline's bounding box are tested (the same result; the point-in-polygon test is the slow part)."""
    from matplotlib.path import Path as MplPath
    lateral, axial = np.asarray(lateral_mm, float), np.asarray(axial_mm, float)
    x, z = np.asarray(x_mm, float), np.asarray(z_mm, float)
    inside = np.zeros(axial.shape, bool)
    box = (lateral >= x.min()) & (lateral <= x.max()) & (axial >= z.min()) & (axial <= z.max())
    if box.any():
        inside[box] = MplPath(np.column_stack([x, z])).contains_points(np.column_stack([lateral[box], axial[box]]))
    return inside


def shape_roi(axial_mm: np.ndarray, lateral_mm: np.ndarray, x_mm, z_mm) -> ShapeROI:
    """ShapeROI of a closed outline (lateral, depth mm) on the RF grid of positions_from_image."""
    axial, lateral = np.asarray(axial_mm, float), np.asarray(lateral_mm, float)
    x, z = np.asarray(x_mm, float), np.asarray(z_mm, float)
    inside = inside_outline(x, z, lateral, axial)
    r, c = np.nonzero(inside)
    if r.size == 0:                                   # smaller than one sample: the nearest one
        i = int(np.argmin((lateral - x.mean()) ** 2 + (axial - z.mean()) ** 2))
        r, c = np.unravel_index(i, axial.shape)
        r, c = np.atleast_1d(r), np.atleast_1d(c)
        inside[r, c] = True
    return ShapeROI(rows=(int(r.min()), int(r.max())), lines=(int(c.min()), int(c.max())), x_mm=x, z_mm=z,
                    depth_range_mm=(float(z.min()), float(z.max())), rf_mask=inside)


def is_shape_spec(spec) -> bool:
    """An ROI spec ("shape", x mm tuple, z mm tuple) -- a drawn ROI -- rather than a box (x0, x1, z0, z1 mm)."""
    return isinstance(spec, tuple) and len(spec) == 3 and spec[0] == "shape"


_SPEC_CACHE: dict = {}


def roi_from_spec(axial_mm: np.ndarray, lateral_mm: np.ndarray, spec):
    """The ROI of a spec: a box (x0, x1, z0, z1 mm) -> sector_roi_from_box (a fan on a curvilinear probe); a
    ("shape", x, z) spec -> shape_roi (masks cached: a cine check evaluates the same shape on every frame). A new
    object each time (its band is filled per frame)."""
    if not is_shape_spec(spec):
        return sector_roi_from_box(axial_mm, lateral_mm, *spec)
    key = (spec, id(axial_mm), np.asarray(axial_mm).shape)
    if key not in _SPEC_CACHE:
        if len(_SPEC_CACHE) > 16:
            _SPEC_CACHE.clear()
        _SPEC_CACHE[key] = shape_roi(axial_mm, lateral_mm, spec[1], spec[2])
    s = _SPEC_CACHE[key]
    return ShapeROI(rows=s.rows, lines=s.lines, x_mm=s.x_mm, z_mm=s.z_mm, depth_range_mm=s.depth_range_mm,
                    rf_mask=s.rf_mask)


def roi_spline_for_pkl(image_data, roi: SectorROI, max_points: int = 600) -> tuple:
    """Spline (X, Y) in the coordinates the `pkl_roi` loader expects for this image.

    No scan conversion: RF (line, sample). Scan-converted image (sc_bmode set): the ROI's
    Cartesian outline (mm) mapped to scan-converted pixels with the affine map fitted from
    xmap / ymap and the RF sample positions (smooth outline; pkl_roi's xmap / ymap lookup lands on
    the ROI's lines and samples). Falls back to the nearest scan-converted pixel of each RF
    outline point if the image geometry is not available or the fit is poor.
    """
    if isinstance(roi, ShapeROI):                     # a drawn ROI: its own outline
        return _shape_spline_for_pkl(image_data, roi, max_points)
    x, y = rf_outline_points(roi)
    if getattr(image_data, "sc_bmode", None) is None:
        return x, y
    mapped = _sc_pixels_from_mm(image_data, roi.x_mm, roi.z_mm, max_points)
    if mapped is not None:
        return mapped
    return _nearest_sc_pixels(image_data, x, y)


def _shape_spline_for_pkl(image_data, roi: "ShapeROI", max_points: int) -> tuple:
    """A drawn ROI's outline in pkl_roi coordinates: scan-converted pixels (affine fit), else RF (line, sample)
    from the positions grid."""
    if getattr(image_data, "sc_bmode", None) is not None:
        mapped = _sc_pixels_from_mm(image_data, roi.x_mm, roi.z_mm, max_points)
        if mapped is not None:
            return mapped
    from .correlation import positions_from_image
    rf = np.asarray(image_data.rf_data)
    axial, lateral = positions_from_image(image_data, *rf.shape[-2:])
    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack([lateral.ravel(), axial.ravel()]))
    _, idx = tree.query(np.column_stack([roi.x_mm, roi.z_mm]))
    samples, lines = np.unravel_index(idx, axial.shape)
    if getattr(image_data, "sc_bmode", None) is not None:
        return _nearest_sc_pixels(image_data, lines.astype(float), samples.astype(float))
    return lines.astype(float), samples.astype(float)


def rf_spline_points(image_data, roi) -> tuple:
    """The ROI outline in RF indices (A-lines, samples), 0-based, independent of scan conversion. Box / fan
    ROI: its rows and lines exactly (rf_outline_points). Drawn ROI: each outline point's nearest RF sample."""
    if not isinstance(roi, ShapeROI):
        return rf_outline_points(roi)
    from scipy.spatial import cKDTree
    from .correlation import positions_from_image
    rf = np.asarray(image_data.rf_data)
    axial, lateral = positions_from_image(image_data, *rf.shape[-2:])
    tree = cKDTree(np.column_stack([lateral.ravel(), axial.ravel()]))
    _, idx = tree.query(np.column_stack([roi.x_mm, roi.z_mm]))
    samples, lines = np.unravel_index(idx, axial.shape)
    return lines.astype(float), samples.astype(float)


def rf_spline_keys(image_data, roi) -> dict:
    """The ROI in RF indices for an ROI pickle (pkl_roi.rf_roi_keys: outline + mask), which `pkl_roi` uses ahead
    of "Spline X" / "Spline Y" (scan-converted pixels on curvilinear probes, so a change in the scan conversion
    would otherwise move a saved ROI). Mask: a box / fan ROI = its rows x lines (a rectangle on the RF grid);
    a drawn ROI = its own RF mask (the samples inside the outline)."""
    from ..seg_loaders.pkl_roi import rf_frame_shape, rf_roi_keys
    lines, samples = rf_spline_points(image_data, roi)
    if isinstance(roi, ShapeROI):
        mask = roi.rf_mask
    else:
        mask = np.zeros(rf_frame_shape(image_data), bool)
        (r1, r2), (l1, l2) = roi.rows, roi.lines
        mask[r1:r2 + 1, l1:l2 + 1] = True
    return rf_roi_keys(image_data, lines, samples, mask=mask)


def frame_rf_mask_keys(image_data, info: dict, main_mask: np.ndarray) -> dict:
    """"Frame RF Masks" for a cine ROI pickle: {frame: rf_mask_keys(packed)} for the frames in info["Frames"]
    whose mask differs from the main ROI's (same frame numbering; frames left out use the main "RF Mask", which
    keeps the file small). A frame's own ROI as the Measured from the Data page reads it: a drawn shape in
    "Frame ROI Shapes" (outline_mm), else a box / fan in "Frame ROIs" (box_mm), else the main ROI (main_mask).
    {} without "Frames"."""
    from ..seg_loaders.pkl_roi import rf_frame_shape, rf_mask_keys
    frames = info.get("Frames") or []
    if not frames:
        return {}
    shape = rf_frame_shape(image_data)
    boxes, shapes = info.get("Frame ROIs") or {}, info.get("Frame ROI Shapes") or {}
    grid = None
    out = {}
    for f in frames:
        f = int(f)
        mask = main_mask
        if f in shapes or f in boxes:
            if grid is None:
                from .correlation import positions_from_image
                grid = positions_from_image(image_data, *shape)
            if f in shapes:
                mask = shape_roi(*grid, *shapes[f]["outline_mm"]).rf_mask
            elif boxes[f].get("box_mm") is not None:
                roi = sector_roi_from_box(*grid, *boxes[f]["box_mm"])
                mask = np.zeros(shape, bool)
                mask[roi.rows[0]:roi.rows[1] + 1, roi.lines[0]:roi.lines[1] + 1] = True
        if main_mask is not None and mask is main_mask:
            continue                                   # the main ROI: not stored again
        if main_mask is not None and np.array_equal(np.asarray(mask, bool), np.asarray(main_mask, bool)):
            continue
        out[f] = rf_mask_keys(mask, shape, packed=True)
    return {"Frame RF Masks": out}


def _sc_valid_pixels(image_data):
    xmap = np.asarray(image_data.xmap, dtype=float)
    ymap = np.asarray(image_data.ymap, dtype=float)
    sc = np.asarray(image_data.sc_bmode)
    sc = sc[0] if sc.ndim == 3 else sc
    valid = np.isfinite(xmap) & np.isfinite(ymap)
    if sc.shape == xmap.shape:
        valid &= sc > 0  # inside the sector (outside is zero)
    iy, ix = np.nonzero(valid)
    return xmap, ymap, iy, ix


def sc_affine(image_data, max_residual_px: float = 3.0):
    """(cx, cy): scan-converted pixel x = [lateral mm, axial mm, 1] @ cx, y = ... @ cy (pixel centres at
    integers), fitted on the sector pixels; None if it can't be fitted or does not fit to within
    max_residual_px. Axial / lateral mm as positions_from_image."""
    try:
        from .correlation import positions_from_image

        xmap, ymap, iy, ix = _sc_valid_pixels(image_data)
        if iy.size < 10:
            return None
        if iy.size > 20000:
            pick = np.random.default_rng(0).choice(iy.size, 20000, replace=False)
            iy, ix = iy[pick], ix[pick]
        rf = np.asarray(image_data.rf_data)
        n_samples, n_lines = rf.shape[-2:]
        axial, lateral = positions_from_image(image_data, n_samples, n_lines)
        lines = np.clip(np.round(xmap[iy, ix]).astype(int), 0, n_lines - 1)
        samples = np.clip(np.round(ymap[iy, ix]).astype(int), 0, n_samples - 1)
        a = np.column_stack([lateral[samples, lines], axial[samples, lines], np.ones(iy.size)])
        cx, *_ = np.linalg.lstsq(a, ix.astype(float), rcond=None)
        cy, *_ = np.linalg.lstsq(a, iy.astype(float), rcond=None)
        if max(np.percentile(np.abs(a @ cx - ix), 99), np.percentile(np.abs(a @ cy - iy), 99)) > max_residual_px:
            return None
    except Exception:
        return None
    return cx, cy


def _sc_pixels_from_mm(image_data, x_mm, z_mm, max_points: int, max_residual_px: float = 3.0):
    """Affine map (lateral, axial mm) -> scan-converted (x, y) pixel fitted on the sector pixels;
    None if it can't be fitted or does not fit to within max_residual_px."""
    fit = sc_affine(image_data, max_residual_px)
    if fit is None:
        return None
    cx, cy = fit
    xmap = np.asarray(image_data.xmap)
    x_mm, z_mm = np.asarray(x_mm, float), np.asarray(z_mm, float)
    if x_mm.size > max_points:
        keep = np.unique(np.linspace(0, x_mm.size - 1, max_points).round().astype(int))
        x_mm, z_mm = x_mm[keep], z_mm[keep]
    b = np.column_stack([x_mm, z_mm, np.ones(x_mm.size)])
    h, w = xmap.shape
    # +0.5: pkl_roi looks the pixel up with int() (floor); this makes it the nearest pixel
    return np.clip(b @ cx + 0.5, 0, w - 1), np.clip(b @ cy + 0.5, 0, h - 1)


def _nearest_sc_pixels(image_data, x, y) -> tuple:
    """For each RF outline point (line x, sample y), the scan-converted pixel whose (xmap, ymap)
    is nearest."""
    from scipy.spatial import cKDTree

    xmap, ymap, iy, ix = _sc_valid_pixels(image_data)
    if iy.size == 0:  # e.g. sc_bmode not in positive units: use every mapped pixel
        iy, ix = np.nonzero(np.isfinite(xmap) & np.isfinite(ymap))
    # one scan-converted pixel spans ~1 line laterally but many samples axially: compare in units
    # of the sc pixel footprint so neither direction dominates the nearest-neighbour search
    s = _samples_per_sc_pixel(image_data)
    tree = cKDTree(np.column_stack([xmap[iy, ix], ymap[iy, ix] / s]))
    _, idx = tree.query(np.column_stack([x, y / s]))
    return ix[idx].astype(float), iy[idx].astype(float)


def _samples_per_sc_pixel(image_data) -> float:
    """RF samples per scan-converted pixel along the beam (sc axial pixel / RF sample spacing)."""
    ax_res = float(getattr(image_data, "axial_res", 0) or 0)
    sc_res = float(getattr(image_data, "sc_axial_res", 0) or 0)
    return max(1.0, sc_res / ax_res) if ax_res > 0 and sc_res > 0 else 1.0


def save_roi_pkl(path, image_data, roi: SectorROI, frame: int = 0, extra: Optional[dict] = None) -> Path:
    """Save the ROI in the QuantUS UI ROI pickle format (Spline X / Y, Scan Name, Phantom Name,
    Frame) plus the first-pass details, for the `pkl_roi` loader."""
    sx, sy = roi_spline_for_pkl(image_data, roi)
    info = {
        "Spline X": tuple(float(v) for v in sx), "Spline Y": tuple(float(v) for v in sy),   # plain floats: smaller
        "Scan Name": getattr(image_data, "scan_name", ""), "Phantom Name": getattr(image_data, "phantom_name", ""),
        "Frame": int(frame),
        "Source": "QuantUS Guided ROI",
        "Created": datetime.now().isoformat(timespec="seconds"),
        "RF Rows": tuple(int(v) for v in roi.rows), "RF Lines": tuple(int(v) for v in roi.lines),
        "Depth Range mm": tuple(float(v) for v in roi.depth_range_mm),
        **rf_spline_keys(image_data, roi),
    }
    if roi.band is not None:
        lo, hi = float(roi.band.f_low_roi), float(roi.band.f_high_roi)
        # no shared band (e.g. kept anyway after the ROI check): save None, not a reversed band
        info.update({"Band MHz": (lo, hi) if valid_band((lo, hi)) else None,
                     "All Rows Usable": roi.band.all_rows_usable})
    if extra:
        info.update(extra)
    from ..seg_loaders.pkl_roi import saved_rf_mask, rf_frame_shape
    info.update(frame_rf_mask_keys(image_data, info, saved_rf_mask(info, rf_frame_shape(image_data))))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(info, f)
    from ..seg_loaders.pkl_roi import save_roi_mat
    save_roi_mat(path, info, vertices_mm=(roi.x_mm, roi.z_mm))    # <name>.mat for MATLAB (ROI struct)
    return path


def valid_band(band) -> bool:
    """A usable (f_low, f_high) MHz band: two finite values with f_high > f_low."""
    try:
        lo, hi = (float(v) for v in band)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(lo) and np.isfinite(hi) and hi > lo)


def load_roi_pkl_info(path) -> Optional[dict]:
    """The first-pass details saved with a Power Guided ROI (save_roi_pkl): RF Rows, RF Lines,
    Depth Range mm, Band MHz, ... None if the file is not such an ROI (e.g. a hand-drawn ROI)."""
    try:
        with open(path, "rb") as f:
            info = pickle.load(f)
    except Exception:
        return None
    if not isinstance(info, dict) or not all(k in info for k in ("RF Rows", "RF Lines", "Depth Range mm")):
        return None
    return info


def mask_outline(mask: np.ndarray, axial_mm: np.ndarray, lateral_mm: np.ndarray, row_step: int = 1) -> list:
    """Outer edge(s) of a mask on the RF grid (samples x lines) as (lateral, axial) mm polylines: the 0.5 contour of
    the mask (padded so edges at the image border close). row_step: axial decimation (speed)."""
    import contourpy

    m = np.asarray(mask, float)[::max(1, int(row_step))]
    if not m.any():
        return []
    x = np.pad(np.asarray(lateral_mm, float)[::max(1, int(row_step))], 1, mode="edge")
    z = np.pad(np.asarray(axial_mm, float)[::max(1, int(row_step))], 1, mode="edge")
    gen = contourpy.contour_generator(x, z, np.pad(m, 1))
    return [np.asarray(line) for line in gen.lines(0.5) if len(line) > 2]


def used_windows_mask(fp, inside: np.ndarray, shape) -> np.ndarray:
    """RF-grid mask (samples x lines) of the first-pass windows marked in inside (n_depths, n_blocks): the region
    an ROI's band check actually uses."""
    mask = np.zeros(tuple(shape), bool)
    half = (int(fp.window_samples) - 1) // 2
    starts = np.asarray(fp.block_start, int).ravel()
    n_lines = int(fp.block_lines)
    for d, b in zip(*np.nonzero(np.asarray(inside, bool))):
        r = int(fp.rows[d])
        mask[max(0, r - half):r + half + 1, starts[b]:starts[b] + n_lines] = True
    return mask


def used_windows_outline(fp, inside: np.ndarray, axial_mm: np.ndarray, lateral_mm: np.ndarray,
                         row_step: int = 1) -> list:
    """Outer edge of the first-pass windows (depth row x lateral block) marked in inside (n_depths, n_blocks) --
    e.g. the blocks of an ROI's band check -- as (lateral, axial) mm polylines (mask_outline)."""
    return mask_outline(used_windows_mask(fp, inside, np.asarray(axial_mm).shape), axial_mm, lateral_mm, row_step)
