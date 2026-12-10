import copy
import dataclasses
import logging
import pickle
from concurrent.futures.process import BrokenProcessPool

import numpy as np

from .data_objs import UltrasoundRfImage, BmodeSeg, RfAnalysisConfig, \
        ParamapAnalysisBase, ParamapDrawingBase, BaseDataExport
from .image_loading.utc_loaders.options import get_scan_loaders
from .seg_loading.options import get_seg_loaders
from .analysis_config.utc_config.options import get_config_loaders, get_required_kwargs
from .analysis.options import get_analysis_types
from .visualizations.options import get_visualization_types
from .data_export.options import get_data_export_types
from .reference_phantoms import expand_reference_phantom_kwargs
from .data_objs.image import check_reference
from .plugin_utils import get_plugin_params

DESCRIPTION = """
QuantUS | Custom US Analysis Workflows
"""

def scan_loading_step(scan_type: str, scan_path: str, phantom_path: str, **scan_loader_kwargs) -> UltrasoundRfImage:
    """Load the scan data using the specified scan loader.

    Args:
        scan_type (str): The type of scan loader to use.
        scan_path (str): Path to the scan file.
        phantom_path (str): Path to the phantom file.
        **scan_loader_kwargs: Additional keyword arguments for the scan loader.

    Returns:
        UltrasoundRfImage: Loaded ultrasound RF image data.
    """
    scan_loaders = get_scan_loaders()
    
    # Find the scan loader
    try:
        scan_loader = scan_loaders[scan_type]['cls']
        assertions = [scan_path.endswith(ext) for ext in scan_loaders[scan_type]['file_exts']]
        assert max(assertions), f"Scan file must end with {', '.join(scan_loaders[scan_type]['file_exts'])}"
    except KeyError:
        print(f'Parser "{scan_type}" is not available!')
        print(f"Available parsers: {', '.join(scan_loaders.keys())}")
        return 1
    
    # a reference that does not match the sample (fewer samples / A-lines, different acquisition settings): each
    # difference is logged as a warning (the GUI asks the user before the analysis; the analysis skips windows
    # outside a smaller reference); strict_reference_check=True refuses it instead
    allow_mismatch = not bool(scan_loader_kwargs.pop('strict_reference_check', False))
    scan_loader_kwargs.pop('allow_reference_mismatch', None)          # accepted and ignored (a warning by default)
    image_data: UltrasoundRfImage = scan_loader(scan_path, phantom_path, **scan_loader_kwargs)
    image_data.spatial_dims = scan_loaders[scan_type]['spatial_dims']
    check_reference(image_data, allow_mismatch)
    return image_data

def seg_loading_step(seg_type: str, image_data: UltrasoundRfImage, seg_path: str, 
                     scan_path: str, phantom_path: str, **seg_loader_kwargs) -> BmodeSeg:
    """Load the segmentation data using the specified segmentation loader.

    Args:
        seg_type (str): The type of segmentation loader to use.
        image_data (UltrasoundRfImage): Loaded ultrasound RF image data.
        seg_path (str): Path to the segmentation file.
        scan_path (str): Path to the scan file.
        phantom_path (str): Path to the phantom file.
        **seg_loader_kwargs: Additional keyword arguments for the segmentation loader.

    Returns:
        BmodeSeg: Loaded segmentation data.
    """
    seg_loaders = get_seg_loaders()
    
    # Find the segmentation loader
    try:
        seg_loader = seg_loaders[seg_type]['func']
        assertions = [seg_path.endswith(ext) for ext in seg_loaders[seg_type]['exts']]
        assert not len(assertions) or max(assertions), f"Segmentation file must end with {', '.join(seg_loaders[seg_type]['exts'])}"
    except KeyError:
        print(f'Segmentation loader "{seg_type}" is not available!')
        print(f"Available segmentation loaders: {', '.join(seg_loaders.keys())}")
        return 1
    
    return seg_loader(image_data, seg_path, scan_path=scan_path, phantom_path=phantom_path, **seg_loader_kwargs)

def analysis_config_step(config_type: str, config_path: str, scan_path: str, phantom_path: str, **config_kwargs) -> RfAnalysisConfig:
    """Load the analysis configuration using the specified config loader.

    Args:
        config_type (str): The type of config loader to use.
        config_path (str): Path to the config file.
        scan_path (str): Path to the scan file.
        phantom_path (str): Path to the phantom file.
        **config_kwargs: Additional keyword arguments for the config loader.

    Returns:
        RfAnalysisConfig: Loaded analysis configuration.
    """
    config_loaders = get_config_loaders()

    # Find the config loader
    try:
        config_loader = config_loaders[config_type]
        assertions = [config_path.endswith(ext) for ext in config_loader.supported_extensions]
        assert not len(assertions) or max(assertions), f"Config file must end with {', '.join(config_loader.supported_extensions)}"

        req_kwargs = get_required_kwargs(config_loader)
        for kwarg in req_kwargs:
            if kwarg not in config_kwargs:
                raise ValueError(f"config_kwargs: Missing required keyword argument '{kwarg}' for config loader '{config_type}'.")
    except KeyError:
        print(f'Analysis config loader "{config_type}" is not available!')
        print(f"Available analysis config loaders: {', '.join(config_loaders.keys())}")
        return 1
    
    return config_loader(config_path, scan_path=scan_path, phantom_path=phantom_path, **config_kwargs)

def analysis_step(analysis_type: str, image_data: UltrasoundRfImage, config: RfAnalysisConfig,
                  seg_data: BmodeSeg, analysis_funcs: list, **analysis_kwargs) -> ParamapAnalysisBase:
    """Perform analysis using the specified analysis type.
    
    Args:
        analysis_type (str): The type of analysis to perform.
        image_data (UltrasoundRfImage): Loaded ultrasound RF image data.
        config (RfAnalysisConfig): Loaded analysis configuration.
        seg_data (BmodeSeg): Loaded segmentation data.
        analysis_funcs (list): List of analysis functions to apply.
        **analysis_kwargs: Additional keyword arguments for the analysis.
    Returns:
        ParamapAnalysisBase: Analysis object containing the results.
    """
    all_analysis_types, all_analysis_funcs = get_analysis_types()
    # `reference_phantom: <name>` fills ref_atten*/ref_bsc_path/cirs_* from quantus/reference_phantoms
    analysis_kwargs = expand_reference_phantom_kwargs(analysis_kwargs)
    
    # Find the analysis class
    try:
        analysis_class = all_analysis_types[analysis_type]
    except KeyError:
        print(f'Analysis type "{analysis_type}" is not available!')
        print(f"Available analysis types: {', '.join(all_analysis_types.keys())}")
        return 1
    
    # Check analysis setup
    for name in analysis_funcs:   
        if name not in all_analysis_funcs[analysis_type]:
            raise ValueError(f"Function '{name}' not found in {analysis_type} analysis type.\nAvailable functions: {', '.join(all_analysis_funcs[analysis_type].keys())}")
        # a missing setting takes the method's declared default; only one without a default is an error
        func = all_analysis_funcs[analysis_type][name]
        for param in get_plugin_params(func, 'required_kwargs', 'default_kwarg_vals'):
            if param.name not in analysis_kwargs:
                if not param.has_default:
                    raise ValueError(f"analysis_kwargs: Missing required keyword argument '{param.name}' for "
                                     f"function '{name}' in {analysis_type} analysis type.")
                analysis_kwargs[param.name] = param.default
        supported_spatial_dims = all_analysis_funcs[analysis_type][name].supported_spatial_dims if hasattr(all_analysis_funcs[analysis_type][name], 'supported_spatial_dims') else []
        if image_data.spatial_dims not in supported_spatial_dims:
            raise ValueError(f"Function '{name}' does not support {image_data.spatial_dims}D data.\nSupported dimensions: {', '.join(map(str, supported_spatial_dims))}")

    # A generic aggregate function (e.g. window_mean/window_median) points at the window
    # plugin it aggregates via analysis_kwargs['source_func'] rather than a static
    # @dependencies(...) declaration; validate that plugin is actually part of this run.
    if 'source_func' in analysis_kwargs:
        source_func = analysis_kwargs['source_func']
        if source_func not in analysis_funcs:
            raise ValueError(f"analysis_kwargs['source_func'] = '{source_func}' must also be listed in analysis_funcs.")

    # Perform analysis
    analyzed_image_data = copy.deepcopy(image_data)
    if analyzed_image_data.spatial_dims < analyzed_image_data.rf_data.ndim:
        analyzed_image_data.rf_data = analyzed_image_data.rf_data[seg_data.frame]
        analyzed_image_data.bmode = analyzed_image_data.bmode[seg_data.frame]
        if analyzed_image_data.sc_bmode is not None:
            analyzed_image_data.sc_bmode = analyzed_image_data.sc_bmode[seg_data.frame]
        assert analyzed_image_data.bmode.ndim == analyzed_image_data.spatial_dims, \
            "Bmode data dimensions do not match spatial dimensions!"
    elif analyzed_image_data.spatial_dims > analyzed_image_data.rf_data.ndim:
        raise ValueError("Spatial dimensions are greater than RF data dimensions!")
    
    analysis_obj = analysis_class(analyzed_image_data, config, seg_data, analysis_funcs, **analysis_kwargs)
    analysis_obj.compute_paramaps()
    analysis_obj.compute_single_window()
    
    return analysis_obj

def analysis_frames(image_data: UltrasoundRfImage, seg_data: BmodeSeg) -> list:
    """Frames a multi-frame analysis covers: every frame of a cine ROI that has its own mask (seg.frame_masks),
    else only seg.frame (still images, single-frame ROIs and 3D data)."""
    if image_data.spatial_dims >= np.asarray(image_data.rf_data).ndim:
        return [getattr(seg_data, "frame", 0)]
    masks = getattr(seg_data, "frame_masks", None) or {}
    frames = sorted(int(f) for f in masks)
    return frames if frames else [seg_data.frame]


def _frame_inputs(image_data: UltrasoundRfImage, config: RfAnalysisConfig, seg_data: BmodeSeg, frame: int):
    """(image, config, seg) for one frame: the image cut to that frame (so analysis_step deep-copies one frame,
    not the whole clip), the seg with that frame's mask, and a config whose precomputed spectra are used only
    if they hold that frame (otherwise they would silently give the mean spectrum of their frames)."""
    image = copy.copy(image_data)
    image.rf_data = np.asarray(image_data.rf_data)[frame]
    image.bmode = np.asarray(image_data.bmode)[frame]
    if getattr(image_data, "sc_bmode", None) is not None:
        image.sc_bmode = np.asarray(image_data.sc_bmode)[frame]
    seg = copy.copy(seg_data)
    seg.frame = frame
    mask = (getattr(seg_data, "frame_masks", None) or {}).get(frame)
    if mask is not None:
        seg.seg_mask = np.asarray(mask)
    cfg = copy.copy(config)
    pre = getattr(config, "precomputed_spectra", None)
    if pre is not None:
        cfg.precomputed_spectra = (dataclasses.replace(pre, analysis_frame=None, active=True)
                                   if pre.frame_index(frame) is not None else None)
    return image, cfg, seg


def _analyse_frame(job):
    """Worker: one frame's analysis. Plugin function references are dropped before the result is sent back
    (they need not pickle; restored by name in the parent)."""
    analysis_type, image, cfg, seg, funcs, kwargs = job
    obj = analysis_step(analysis_type, image, cfg, seg, list(funcs), **kwargs)
    obj.functions, obj.ordered_funcs = None, None
    return obj


def _restore_functions(obj) -> None:
    _, functions = get_analysis_types()
    obj.functions = functions
    obj.ordered_funcs = [functions["paramap"][name] for name in obj.ordered_func_names]


def analysis_step_frames(analysis_type: str, image_data: UltrasoundRfImage, config: RfAnalysisConfig,
                         seg_data: BmodeSeg, analysis_funcs: list, frames: list = None, n_workers: int = 1,
                         on_frame_done=None, **analysis_kwargs) -> dict:
    """analysis_step on each frame of a cine clip, with that frame's ROI mask.

    Args:
        frames: frames to analyse (default: analysis_frames(), i.e. the frames of a cine ROI).
        n_workers: worker processes; frames are independent, so they run in parallel. Falls back to one
            process if the results cannot be passed back (e.g. a plugin keeps something unpicklable).
        on_frame_done: called as on_frame_done(frame, n_done, n_total) after each frame (in this process).
    Returns:
        {frame: analysis object}, in frame order.
    """
    frames = list(frames) if frames is not None else analysis_frames(image_data, seg_data)
    if image_data.spatial_dims >= np.asarray(image_data.rf_data).ndim:          # one image: nothing to split
        out = {frames[0]: analysis_step(analysis_type, image_data, config, seg_data, list(analysis_funcs),
                                        **analysis_kwargs)}
        if on_frame_done:
            on_frame_done(frames[0], 1, 1)
        return out
    analysis_kwargs = expand_reference_phantom_kwargs(analysis_kwargs)
    jobs = {f: (analysis_type, *_frame_inputs(image_data, config, seg_data, f), list(analysis_funcs),
                dict(analysis_kwargs)) for f in frames}
    results = {}

    def done(f, obj):
        results[f] = obj
        if on_frame_done:
            on_frame_done(f, len(results), len(frames))

    if n_workers > 1 and len(frames) > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        try:
            with ProcessPoolExecutor(max_workers=min(n_workers, len(frames))) as pool:
                futures = {pool.submit(_analyse_frame, job): f for f, job in jobs.items()}
                for fut in as_completed(futures):
                    obj = fut.result()
                    _restore_functions(obj)
                    done(futures[fut], obj)
        except (pickle.PicklingError, AttributeError, TypeError, BrokenProcessPool) as e:
            logging.warning(f"Parallel frame analysis unavailable ({e}); analysing the frames one at a time.")
    for f, job in jobs.items():
        if f not in results:
            obj = analysis_step(*job[:5], **job[5])
            done(f, obj)
    return {f: results[f] for f in frames}


def visualization_step(visualization_type: str, analysis_obj: ParamapAnalysisBase,
                       visualization_funcs: list, **visualization_kwargs) -> ParamapDrawingBase:
    """Perform visualization using the specified visualization type.
    
    Args:
        visualization_type (str): The type of visualization to perform.
        analysis_obj (ParamapAnalysisBase): Analysis object containing the results.
        visualization_funcs (list): List of visualization functions to apply.
        **visualization_kwargs: Additional keyword arguments for the visualization.
    Returns:
        ParamapDrawingBase: Visualization object containing the results.
    """
    all_visualization_types, all_visualization_funcs = get_visualization_types()
    
    # Find the visualization class
    try:
        visualization_class = all_visualization_types[visualization_type]
    except KeyError:
        print(f'Visualization type "{visualization_type}" is not available!')
        print(f"Available visualization types: {', '.join(all_visualization_types.keys())}")
        return 1
    
    # Check visualization setup
    for name in visualization_funcs:
        if name not in all_visualization_funcs[visualization_type]:
            raise ValueError(f"Function '{name}' not found in {visualization_type} visualization type.\nAvailable functions: {', '.join(all_visualization_funcs[visualization_type].keys())}")
    
    # Perform visualization
    visualization_obj = visualization_class(analysis_obj, visualization_funcs, **visualization_kwargs)
    visualization_obj.export_visualizations()
    
    return visualization_obj

def data_export_step(data_export_type: str, visualization_obj: ParamapDrawingBase,
                     data_export_path: str, data_export_funcs: list, **data_export_kwargs) -> BaseDataExport:
    """Export data using the specified data export type.
    
    Args:
        data_export_type (str): The type of data export to perform.
        visualization_obj (ParamapDrawingBase): Visualization object containing the results.
        data_export_path (str): Path to save the exported data.
        data_export_funcs (list): List of data export functions to apply.
        **data_export_kwargs: Additional keyword arguments for the data export.
    Returns:
        BaseDataExport: Data export object containing the results.
    """
    all_data_export_types, all_data_export_funcs = get_data_export_types()
    
    # Find the data export class
    try:
        data_export_class = all_data_export_types[data_export_type]
    except KeyError:
        print(f'Data export type "{data_export_type}" is not available!')
        print(f"Available data export types: {', '.join(all_data_export_types.keys())}")
        return 1
    
    # Check data export setup
    for name in data_export_funcs:
        if name not in all_data_export_funcs[data_export_type].keys():
            raise ValueError(f"Function '{name}' not found in {data_export_type} data export type.\nAvailable functions: {', '.join(data_export_funcs[data_export_type].keys())}")
        export_func = all_data_export_funcs[data_export_type][name]
        if hasattr(export_func, 'required_kwargs'):
            required_kwargs = export_func.required_kwargs
            for kwarg in required_kwargs:
                if kwarg not in data_export_kwargs:
                    raise ValueError(f"data_export_kwargs: Missing required keyword argument '{kwarg}' for function '{name}' in {data_export_type} data export type.")            

    # Perform data export
    data_export_obj = data_export_class(visualization_obj, data_export_path, data_export_funcs, **data_export_kwargs)
    data_export_obj.save_data()
    
    return data_export_obj
