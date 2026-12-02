from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from ..decorators import *
from ....data_objs.analysis import ParamapAnalysisBase

MAX_LINES = 300


@dependencies('compute_power_spectra')
def plot_ps_window_data(analysis_obj: ParamapAnalysisBase, dest_folder: str, **kwargs) -> None:
    """Plots the normalized power spectrum of each window in the ROI, their average, and the frequency band
    used for analysis. With lizzi_feleppa results (ss, si) the average line of best fit is drawn too.
    """
    
    assert Path(dest_folder).is_dir(), "plot_ps_data visualization: Power spectrum plot output folder doesn't exist"
    assert hasattr(analysis_obj.windows[0].results, 'nps'), "Normalized power spectrum not found in results"
    assert hasattr(analysis_obj.windows[0].results, 'f'), "Frequency not found in results"
    has_fit = all(hasattr(analysis_obj.windows[0].results, a) for a in ('ss', 'si'))

    fig, ax = plt.subplots()

    nps_arr = [window.results.nps for window in analysis_obj.windows]
    av_nps = np.mean(nps_arr, axis=0)
    f = analysis_obj.windows[0].results.f

    # the average uses every window; at most MAX_LINES of them (evenly spaced) are drawn, so a dense grid (thousands
    # of windows) still plots quickly
    shown = nps_arr if len(nps_arr) <= MAX_LINES else [nps_arr[i] for i in
                                                       np.linspace(0, len(nps_arr) - 1, MAX_LINES).astype(int)]
    for nps in shown[:-1]:
        ax.plot(f/1e6, nps, c="b", alpha=0.2, lw=0.6)
    ax.plot(f/1e6, shown[-1], c="b", alpha=0.2, lw=0.6,
            label="Window NPS" if len(shown) == len(nps_arr) else f"Window NPS ({len(shown)} of {len(nps_arr)})")
    ax.plot(f/1e6, av_nps, color="r", label="Av NPS")
    if has_fit:
        ss_mean = np.mean(np.array([window.results.ss for window in analysis_obj.windows])/1e6)
        si_mean = np.mean([window.results.si for window in analysis_obj.windows])
        x = np.linspace(min(f), max(f), 100)
        ax.plot(x/1e6, ss_mean*x + si_mean, c="orange", label="Av LOBF")
    ax.plot(2*[analysis_obj.config.analysis_freq_band[0]/1e6], [np.amin(nps_arr), np.amax(nps_arr)], c="purple")
    ax.plot(2*[analysis_obj.config.analysis_freq_band[1]/1e6], [np.amin(nps_arr), np.amax(nps_arr)], c="purple", label="Analysis Band")
    ax.set_title("Normalized Power Spectra")
    ax.legend()
    ax.set_xlabel("Frequency (MHz)")
    ax.set_ylabel("Power (dB)")
    ax.set_ylim([np.amin(nps_arr), np.amax(nps_arr)])
    ax.set_xlim([min(f)/1e6, max(f)/1e6])
    
    fig.savefig(Path(dest_folder) / 'nps_plot.png', bbox_inches='tight', pad_inches=0)
    plt.close(fig)
