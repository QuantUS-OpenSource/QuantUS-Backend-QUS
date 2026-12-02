from typing import Dict

from ..decorators import required_kwargs
from ....data_objs.visualizations import ParamapDrawingBase


@required_kwargs()
def attenuation_block_stats(visualizations_obj: ParamapDrawingBase, data_dict: Dict[str, str], **kwargs) -> None:
    """Export the scan-level values of the "attenuation_block" aggregate analysis function: mean and median over the
    depth blocks of the attenuation at the wanted frequency (dB/cm), the attenuation slope (dB/cm/MHz), the specific
    attenuation (dB/cm/MHz) and the power law a * f^b, the wanted frequency (MHz) and the number of blocks."""
    agg = visualizations_obj.analysis_obj.aggregate_results
    assert hasattr(agg, "att_blk_n_blocks"), "Must run \"attenuation_block\" aggregate analysis function to use this"
    for name in ("att_blk_mean_ac", "att_blk_median_ac", "att_blk_mean_slope", "att_blk_median_slope",
                 "att_blk_mean_specific", "att_blk_median_specific", "att_blk_mean_pl_a", "att_blk_median_pl_a",
                 "att_blk_mean_pl_b", "att_blk_median_pl_b", "att_blk_wanted_freq", "att_blk_min_depth_mm",
                 "att_blk_n_blocks"):
        data_dict[name] = [getattr(agg, name)]
