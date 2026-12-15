import numpy as np

from scipy.signal import hilbert
from scipy.special import digamma, polygamma
from ..decorators import *
from ....data_objs.analysis_config import RfAnalysisConfig
from ....data_objs.analysis import Window
from ....data_objs.image import UltrasoundRfImage


def nakagami_mle_fit(envelope: np.ndarray, iters: int = 12) -> tuple:
    """Maximum-likelihood Nakagami fit of envelope samples, all pooled: (m, omega), or (nan, nan) if fewer than two
    positive samples.

    Omega = mean(I) and m solves log(m) - psi(m) = log(mean(I)) - mean(log(I)), with I = envelope^2 (the Nakagami
    intensity is gamma distributed with shape m), as MATLAB mle(x, 'Nakagami') and the lab's NakagamiMLE.m. Solved
    with Minka's generalized Newton iteration (converges in a few steps, no upper limit on m; NakagamiMLE.m bisects
    on [0.05, 4] to +-0.005). Samples <= 0 are left out (log(0))."""
    r = np.asarray(envelope, dtype=np.float64).ravel()
    r = r[np.isfinite(r) & (r > 0)]
    if r.size < 2:
        return np.nan, np.nan
    intensity = r * r
    omega = float(intensity.mean())
    s = np.log(omega) - float(np.log(intensity).mean())   # >= 0 (Jensen); 0 only if every sample is equal
    if not s > 1e-12:
        return np.inf, omega
    m = (3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)   # Minka's starting point
    for _ in range(iters):
        g = np.log(m) - digamma(m) - s
        m = 1 / (1 / m + g / (m * m * (1 / m - polygamma(1, m))))
    return float(m), omega


@supported_spatial_dims(2)
@output_vars("nak_omega_mle", "nak_m_mle")
@phantom_window("none")   # does not read the reference RF
def nakagami_mle(scan_rf_window: np.ndarray, phantom_rf_window: np.ndarray,
                 window: Window, config: RfAnalysisConfig,
                 image_data: UltrasoundRfImage, **kwargs) -> None:
    """Nakagami parameters by maximum likelihood over every envelope sample of the window, pooled.

    The envelope is |hilbert(RF)| along depth, as in nakagami_params (the moment estimator, per depth row). That
    one averages a per-row moment estimate of m over the rows; this one fits m and omega to all of the window's
    samples at once (MATLAB nakagami_map.m / NakagamiMLE.m), which is less biased and less noisy.
    """
    r = np.abs(hilbert(scan_rf_window, axis=0))
    m, omega = nakagami_mle_fit(r)
    window.results.nak_omega_mle = omega
    window.results.nak_m_mle = m
