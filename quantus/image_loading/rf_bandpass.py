"""Zero-phase Butterworth band-pass filtering of the RF held by a 2D UltrasoundRfImage.

Used to suppress out-of-band energy (e.g. coverslip reverberation / clutter) before spectral analysis. The
filter runs forward and backward along each beam line (sosfiltfilt), so it does not shift echoes in depth;
its magnitude response is |H(f)|^2 of the Butterworth design.

Filter the reference with the same filter as the sample (reference=True, the default): QUS estimates use the
sample / reference spectral ratio, where the filter response then cancels inside the passband. Filtering the
sample only multiplies the normalised spectrum by |H(f)|^2 and biases attenuation / backscatter near the cut-offs.

apply_rf_bandpass keeps the unfiltered arrays on the image, so it can be called again with other settings (or
None to remove the filter) without filtering twice. Arrays replaced elsewhere meanwhile (e.g. a new reference
frame selection) are taken as the new unfiltered data.
"""

import weakref
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfiltfilt, sosfreqz

AXIAL_AXIS = -2   # 2D RF: (samples, lines) or (frames, samples, lines)
# image -> {"filtered": arrays set by apply_rf_bandpass, "original": the arrays they replaced}. Kept off the image so
# copies of it (e.g. the analysis step's deepcopy) do not duplicate the unfiltered RF.
_STATE = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class RfBandpass:
    low_mhz: float
    high_mhz: float
    order: int = 4
    reference: bool = True   # also filter the reference phantom RF (recommended)

    def sos(self, fs_mhz: float) -> np.ndarray:
        nyquist = fs_mhz / 2
        if not fs_mhz > 0:
            raise ValueError("The sampling frequency is unknown, so the RF cannot be band-pass filtered.")
        if not 0 < self.low_mhz < self.high_mhz < nyquist:
            raise ValueError(f"Band-pass cut-offs must satisfy 0 < low < high < {nyquist:.2f} MHz (Nyquist); "
                             f"got {self.low_mhz:g} - {self.high_mhz:g} MHz.")
        return butter(int(self.order), [self.low_mhz, self.high_mhz], btype="bandpass", fs=fs_mhz, output="sos")

    def response_db(self, freq_mhz: np.ndarray, fs_mhz: float) -> np.ndarray:
        """Magnitude response of the zero-phase (forward-backward) filter, dB, at freq_mhz."""
        _, h = sosfreqz(self.sos(fs_mhz), worN=np.asarray(freq_mhz, float), fs=fs_mhz)
        with np.errstate(divide="ignore"):
            return 40 * np.log10(np.abs(h))     # |H|^2 in dB

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> Optional["RfBandpass"]:
        return None if not d else cls(float(d["low_mhz"]), float(d["high_mhz"]), int(d.get("order", 4)),
                                      bool(d.get("reference", True)))

    def describe(self) -> str:
        return (f"Butterworth band-pass {self.low_mhz:g}-{self.high_mhz:g} MHz, order {self.order}, zero-phase"
                + ("" if self.reference else " (sample only)"))


def bandpass_rf(rf: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """rf (samples, lines) or (frames, samples, lines) filtered along the samples, one frame at a time."""
    rf = np.asarray(rf)
    if rf.ndim not in (2, 3):
        raise ValueError(f"Expected 2D RF (samples, lines) or (frames, samples, lines); got shape {rf.shape}")
    out = np.empty(rf.shape, dtype=np.result_type(rf.dtype, np.float32))
    if rf.ndim == 2:
        out[...] = sosfiltfilt(sos, rf, axis=0)
    else:
        for i in range(rf.shape[0]):
            out[i] = sosfiltfilt(sos, rf[i], axis=0)
    return out


def _fs_mhz(image) -> float:
    return float(getattr(image, "sampling_frequency", 0) or 0) / 1e6


_FIELDS = ("rf_data", "phantom_rf_frames", "phantom_rf_data", "bmode", "sc_bmode")


def _unfiltered(image) -> dict:
    """Every array apply_rf_bandpass may replace, as loaded (an array replaced elsewhere since counts as loaded)."""
    current = {k: getattr(image, k, None) for k in _FIELDS}
    state = _STATE.get(image)
    if state is None:
        return current
    return {k: state["original"][k] if current[k] is state["filtered"][k] else current[k] for k in _FIELDS}


def unfiltered_rf(image) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """(rf_data, phantom_rf_frames, phantom_rf_data) as loaded, i.e. without the band-pass filter."""
    u = _unfiltered(image)
    return u["rf_data"], u["phantom_rf_frames"], u["phantom_rf_data"]


def unfiltered_phantom_frames(image) -> np.ndarray:
    """All reference frames (n, samples, lines) without the band-pass filter (as get_phantom_frames)."""
    _, frames, data = unfiltered_rf(image)
    return np.asarray(frames) if frames is not None else np.asarray(data)[None]


def apply_rf_bandpass(image, bandpass: Optional[RfBandpass]) -> None:
    """Filter image.rf_data (and the reference RF, if bandpass.reference) in place; None restores the loaded RF.
    The B-mode (bmode, and sc_bmode if set) is rebuilt from the filtered RF when the loader can (a
    bmode_from_rf(rf) -> (bmode, sc_bmode or None) method, e.g. Vevo F2); otherwise it is left as loaded.
    Sets image.rf_bandpass to the filter used (or None)."""
    if getattr(image, "spatial_dims", 2) != 2:
        raise ValueError("The RF band-pass filter is for 2D data only.")
    original = _unfiltered(image)
    new = dict(original)
    if bandpass is not None:
        sos = bandpass.sos(_fs_mhz(image))
        new["rf_data"] = bandpass_rf(original["rf_data"], sos)
        if bandpass.reference:
            for k in ("phantom_rf_frames", "phantom_rf_data"):
                new[k] = None if original[k] is None else bandpass_rf(original[k], sos)
        rebuild = getattr(image, "bmode_from_rf", None)
        if callable(rebuild):
            bmode, sc_bmode = rebuild(new["rf_data"])
            new["bmode"] = bmode
            if sc_bmode is not None and original["sc_bmode"] is not None:
                new["sc_bmode"] = sc_bmode
    for k in _FIELDS:
        if k in ("bmode", "sc_bmode") and not hasattr(image, k):
            continue
        setattr(image, k, new[k])
    if bandpass is None:
        _STATE.pop(image, None)
    else:
        _STATE[image] = {"filtered": new, "original": original}
    image.rf_bandpass = bandpass
    image.bmode_bandpassed = bandpass is not None and callable(getattr(image, "bmode_from_rf", None))
