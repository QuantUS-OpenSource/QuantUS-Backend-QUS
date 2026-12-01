"""Sample vs reference acquisition settings (Clarius rf.yml) and trimming RF to a shared depth.

The multitaper spectra are computed on the same window grid in the sample and the reference, so
the two RF arrays must have the same shape. A sample and reference taken at slightly different
imaging depths (e.g. C3 Liver 99.6 mm / 2592 samples vs reference 100.2 mm / 2608 samples) can
be trimmed to the shorter one: if both have the same number of lines, sampling rate and delay
samples, RF sample i lies at the same depth in both, so dropping the extra samples at the bottom
changes nothing above it.

compare_acquisitions(image) lists depth, focus and the other settings side by side and says
whether trimming is possible; trim_to_common_depth() does it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

# differences below these are reported but not highlighted
DEPTH_TOL_MM = 0.05
FOCUS_TOL_MM = 1.0
FREQ_TOL_MHZ = 0.05


@dataclass
class AcquisitionSettings:
    """The settings of one Clarius RF file that matter for comparing sample and reference."""
    path: Optional[Path] = None
    imaging_depth_mm: Optional[float] = None
    focal_depth_mm: Optional[float] = None
    transmit_mhz: Optional[float] = None
    sampling_mhz: Optional[float] = None
    delay_samples: Optional[int] = None
    samples_per_line: Optional[int] = None
    n_lines: Optional[int] = None
    tgc: Tuple[Tuple[float, float], ...] = ()      # (depth mm, gain dB) points
    probe: Optional[str] = None
    software: Optional[str] = None


def _num(text: str, key: str) -> Optional[float]:
    m = re.search(rf"^\s*{re.escape(key)}:\s*([-+]?\d*\.?\d+)", text, flags=re.MULTILINE)
    return float(m.group(1)) if m else None


def find_rf_yml(path) -> Optional[Path]:
    """The rf.yml for a Clarius scan / reference path: <file>.yml next to an _rf.raw, the *rf.yml in
    a folder, or in <name>_extracted next to a .tar. None if there is none."""
    if not path:
        return None
    p = Path(path)
    if p.suffix == ".raw" and p.with_suffix(".yml").is_file():
        return p.with_suffix(".yml")
    folder = p.with_name(p.stem + "_extracted") if p.suffix == ".tar" else (p if p.is_dir() else p.parent)
    ymls = sorted(folder.glob("*rf.yml")) if folder.is_dir() else []
    return ymls[0] if ymls else None


def read_rf_yml(path) -> AcquisitionSettings:
    """Parse the settings above from a Clarius rf.yml (missing keys stay None)."""
    yml = Path(path)
    text = yml.read_text(encoding="utf-8", errors="ignore")
    s = AcquisitionSettings(path=yml)
    s.imaging_depth_mm = _num(text, "imaging depth")
    s.focal_depth_mm = _num(text, "focal depth")
    s.transmit_mhz = _num(text, "transmit frequency")
    s.sampling_mhz = _num(text, "sampling rate")
    d = _num(text, "delay samples")
    s.delay_samples = int(d) if d is not None else None
    m = re.search(r"samples per line:\s*(\d+)", text)
    s.samples_per_line = int(m.group(1)) if m else None
    m = re.search(r"number of lines:\s*(\d+)", text)
    s.n_lines = int(m.group(1)) if m else None
    m = re.search(r"^tgc:\s*\n((?:\s*-\s*\{[^}]*\}\s*\n?)+)", text, flags=re.MULTILINE)
    if m:
        s.tgc = tuple((float(a), float(b)) for a, b in
                      re.findall(r"\{\s*([-+]?\d*\.?\d+)\s*mm\s*,\s*([-+]?\d*\.?\d+)\s*dB\s*\}", m.group(1)))
    m = re.search(r"^\s*version:\s*(\S+)", text, flags=re.MULTILINE)
    s.probe = m.group(1) if m else None
    m = re.search(r"^software version:\s*(\S+)", text, flags=re.MULTILINE)
    s.software = m.group(1) if m else None
    return s


def _settings_for(path) -> AcquisitionSettings:
    yml = find_rf_yml(path)
    if yml is None:
        return AcquisitionSettings()
    try:
        return read_rf_yml(yml)
    except OSError:
        return AcquisitionSettings()


@dataclass
class ComparisonRow:
    name: str
    sample: str
    reference: str
    differs: bool          # highlight: values differ beyond the tolerance


@dataclass
class AcquisitionComparison:
    sample: AcquisitionSettings
    references: List[AcquisitionSettings]
    sample_shape: Tuple[int, int]               # RF (samples, lines) as loaded
    reference_shape: Tuple[int, int]
    rows: List[ComparisonRow] = field(default_factory=list)
    can_trim: bool = False
    trim_reason: str = ""                       # why trimming is not possible ("" if it is)
    common_samples: int = 0
    common_depth_mm: Optional[float] = None     # depth of the last shared sample (from the first sample)
    removed_mm: float = 0.0                     # depth dropped from the deeper one
    deeper: str = ""                            # "sample" / "reference" / ""

    @property
    def same_size(self) -> bool:
        return tuple(self.sample_shape) == tuple(self.reference_shape)

    def trim_summary(self) -> str:
        if self.same_size:
            return "Sample and reference RF are the same size."
        if not self.can_trim:
            return f"Cannot trim: {self.trim_reason}"
        n = abs(self.sample_shape[0] - self.reference_shape[0])
        return (f"Trim both to {self.common_samples} samples ({self.common_depth_mm / 10:.2f} cm): "
                f"the {self.deeper} loses {n} samples ({self.removed_mm:.2f} mm) at the bottom.")


def _cm(mm):
    return None if mm is None else float(mm) / 10.0


def _fmt(v, unit="", digits=2) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}{unit}"
    return f"{v}{unit}"


def _tgc_text(tgc) -> str:
    return ", ".join(f"{g:g} dB @ {d:g} mm" for d, g in tgc) if tgc else "—"


def compare_acquisitions(image, axial_res_mm: Optional[float] = None) -> AcquisitionComparison:
    """Sample vs reference settings for a loaded image (rf.yml next to image.scan_path and each of
    image.phantom_paths) and whether the RF can be trimmed to a shared depth. axial_res_mm: depth
    per RF sample (default image.axial_res) for the trimmed depths."""
    smp_rf = np.asarray(image.rf_data)
    smp_shape = tuple(int(v) for v in smp_rf.shape[-2:])
    ref_shape = tuple(int(v) for v in np.asarray(image.get_phantom_frames()).shape[-2:])
    smp = _settings_for(getattr(image, "scan_path", None))
    refs = [_settings_for(p) for p in (getattr(image, "phantom_paths", None) or [])] or [AcquisitionSettings()]
    ref = refs[0]
    dz = float(axial_res_mm if axial_res_mm is not None else image.axial_res)

    def differs(a, b, tol):
        return a is not None and b is not None and abs(a - b) > tol

    rows = [
        # depths shown in cm (positions / depths in cm, window sizes in mm, as the QuantUS ROI screens)
        ComparisonRow("Imaging depth", _fmt(_cm(smp.imaging_depth_mm), " cm", 3),
                      _fmt(_cm(ref.imaging_depth_mm), " cm", 3),
                      differs(smp.imaging_depth_mm, ref.imaging_depth_mm, DEPTH_TOL_MM)),
        ComparisonRow("Focal depth", _fmt(_cm(smp.focal_depth_mm), " cm", 3), _fmt(_cm(ref.focal_depth_mm), " cm", 3),
                      differs(smp.focal_depth_mm, ref.focal_depth_mm, FOCUS_TOL_MM)),
        ComparisonRow("RF size (samples x lines)", f"{smp_shape[0]} x {smp_shape[1]}",
                      f"{ref_shape[0]} x {ref_shape[1]}", smp_shape != ref_shape),
        ComparisonRow("Transmit frequency", _fmt(smp.transmit_mhz, " MHz"), _fmt(ref.transmit_mhz, " MHz"),
                      differs(smp.transmit_mhz, ref.transmit_mhz, FREQ_TOL_MHZ)),
        ComparisonRow("Sampling rate", _fmt(smp.sampling_mhz, " MHz", 0), _fmt(ref.sampling_mhz, " MHz", 0),
                      differs(smp.sampling_mhz, ref.sampling_mhz, 1e-6)),
        ComparisonRow("Delay samples", _fmt(smp.delay_samples), _fmt(ref.delay_samples),
                      smp.delay_samples is not None and ref.delay_samples is not None
                      and smp.delay_samples != ref.delay_samples),
        ComparisonRow("TGC", _tgc_text(smp.tgc), _tgc_text(ref.tgc), bool(smp.tgc and ref.tgc and smp.tgc != ref.tgc)),
        ComparisonRow("Probe / software", f"{smp.probe or '—'} / {smp.software or '—'}",
                      f"{ref.probe or '—'} / {ref.software or '—'}",
                      (smp.probe, smp.software) != (ref.probe, ref.software)
                      and None not in (smp.probe, ref.probe)),
    ]
    if len(refs) > 1:   # the reference files should all match the first; flag any that do not
        depths = {r.imaging_depth_mm for r in refs}
        focus = {r.focal_depth_mm for r in refs}
        if len(depths) > 1 or len(focus) > 1:
            rows.append(ComparisonRow("Reference files", "", f"{len(refs)} files differ in depth / focus", True))

    cmp_ = AcquisitionComparison(sample=smp, references=refs, sample_shape=smp_shape, reference_shape=ref_shape,
                                 rows=rows)
    n = min(smp_shape[0], ref_shape[0])
    cmp_.common_samples = n
    cmp_.common_depth_mm = (n - 1) * dz
    if not cmp_.same_size:
        cmp_.removed_mm = abs(smp_shape[0] - ref_shape[0]) * dz
        cmp_.deeper = "sample" if smp_shape[0] > ref_shape[0] else ("reference" if ref_shape[0] > smp_shape[0] else "")
    reasons = []
    if smp_shape[1] != ref_shape[1]:
        reasons.append(f"different number of lines ({smp_shape[1]} vs {ref_shape[1]})")
    if differs(smp.sampling_mhz, ref.sampling_mhz, 1e-6):
        reasons.append("different sampling rates")
    if smp.delay_samples is not None and ref.delay_samples is not None and smp.delay_samples != ref.delay_samples:
        reasons.append("different delay samples (RF samples start at different depths)")
    cmp_.trim_reason = "; ".join(reasons)
    cmp_.can_trim = not reasons
    return cmp_


def trim_to_common_depth(rf_reference: np.ndarray, rf_sample: np.ndarray):
    """Both RF arrays cut to the shorter number of samples (rows dropped at the bottom).
    rf_reference: (frames, samples, lines); rf_sample: (samples, lines). Lines must match."""
    if rf_reference.shape[-1] != rf_sample.shape[-1]:
        raise ValueError(f"Cannot trim: sample has {rf_sample.shape[-1]} lines, reference {rf_reference.shape[-1]}")
    n = min(rf_reference.shape[-2], rf_sample.shape[-2])
    return rf_reference[..., :n, :], rf_sample[..., :n, :]
