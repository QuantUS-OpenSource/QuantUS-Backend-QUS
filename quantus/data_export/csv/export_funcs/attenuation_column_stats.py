from typing import Dict

from ..decorators import required_kwargs
from ....data_objs.visualizations import ParamapDrawingBase


@required_kwargs()
def attenuation_column_stats(visualizations_obj: ParamapDrawingBase, data_dict: Dict[str, str], **kwargs) -> None:
    """Export the scan-level values of the "attenuation_column" aggregate analysis function: mean and median over
    the window columns of the attenuation at the wanted frequency (dB/cm), the attenuation slope (dB/cm/MHz) and
    the specific attenuation (dB/cm/MHz), the power law a * f^b (mean / median over the columns, and the fit of the
    mean column curve), the wanted frequency (MHz) and the number of columns used."""
    agg = visualizations_obj.analysis_obj.aggregate_results
    assert hasattr(agg, "att_col_n_columns"), "Must run \"attenuation_column\" aggregate analysis function to use this"
    for name in ("att_col_mean_ac", "att_col_median_ac", "att_col_mean_slope", "att_col_median_slope",
                 "att_col_mean_specific", "att_col_median_specific", "att_col_mean_pl_a", "att_col_median_pl_a",
                 "att_col_mean_pl_b", "att_col_median_pl_b", "att_col_curve_pl_a", "att_col_curve_pl_b",
                 "att_col_wanted_freq", "att_col_n_columns"):
        data_dict[name] = [getattr(agg, name)]
