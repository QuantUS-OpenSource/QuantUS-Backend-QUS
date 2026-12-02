# Image loading

Image loading plugins include all data loading parsers for QuantUS. These parsers can read RF scans from different manufacturers and file formats. B-Mode and RF data for analysis are stored separately in the these parsers for downstream flexibility.

New plugins can be dropped into this folder to extend the capabilities of QuantUS without any additional programming required.

## External / private plugins

Plugins don't have to live in this repo. Set `QUANTUS_PLUGIN_DIR` (defaults to `.quantus/plugins/` at the repo root) to a directory containing an `image_loading/` subfolder with the same plugin structure described below (e.g. `$QUANTUS_PLUGIN_DIR/image_loading/your_plugin_name/main.py`), and it's picked up alongside the built-ins — no changes to this repo needed. This is how private/proprietary loaders are meant to be distributed (an approved user drops a received plugin folder in) and how a future GUI can load plugins dynamically. A plugin here with the same folder name as a built-in one overrides it (with a warning); everything else stays available.

## Plugin implementation

### Core data class

All QUS parsers load data into the `UltrasoundRfImage` class as defined in [quantus/data_objs/image.py](../data_objs/image.py). Thus, the class entrypoint of each parser is a child class of the `UltrasoundRfImage`.

```python
class UltrasoundRfImage:
    """
    Class for ultrasound RF image data.
    """

    def __init__(self, scan_path: str, phantom_path: str):
        # RF data
        self.rf_data: np.ndarray
        self.phantom_rf_data: np.ndarray
        self.bmode: np.ndarray
        self.axial_res: float # mm/pix
        self.lateral_res: float # mm/pix
        self.scan_name = Path(scan_path).stem
        self.phantom_name = Path(phantom_path).stem
        self.scan_path = scan_path
        self.phantom_path = phantom_path
        self.spatial_dims: int
        
        # Scan conversion parameters
        self.sc_bmode: np.ndarray = None
        self.xmap: np.ndarray # sc (y,x) --> preSC x
        self.ymap: np.ndarray # sc (y,x) --> preSC y
        self.width: float # deg
        self.tilt: float
        self.start_depth: float # mm
        self.end_depth: float # mm
        self.sc_axial_res: float # mm
        self.sc_lateral_res: float
        
        # 3D scan parameters
        self.coronal_res: float = None # mm/pix
        self.depth: float # depth in mm
        
        # 3D scan conversion parameters
        self.sc_bmode: np.ndarray = None
        self.coord_map_3d: np.ndarray # maps (z,y,x) in SC coords to (x,y) preSC coord
        self.sc_axial_res: float # mm/pix
        self.sc_lateral_res: float # mm/pix
        self.sc_coronal_res: float # mm/pix
        self.sc_params_3d = None
```

Parsers handling two spatial dimensions do not need to fill out the 3D attributes. The `sc` prefix in each attribute refers to scan conversion, the optional transformation from polar to cartesian coordinates for images taken with non-linear probes.

Managing the state before scan conversion is crucial as all RF analysis must be done in the non-scan converted coordinates.

## Plugin structure

Each image loading plugin should be placed in `quantus/image_loading/your_plugin_name/` with the following structure:

```
your_plugin_name/
├── main.py          # Required: EntryClass implementation
├── parser.py        # Recommended: Core parsing logic
├── objects.py       # Optional: Custom data structures
└── utils.py         # Optional: Helper functions
```

The child class of the `UltrasoundRfImage` base class should be named `EntryClass`, and this is the final class which will interact with the rest of the analysis workflow.

### Additional attributes

In addition to the default methods of the `UltrasoundImage` base class, the plugin `EntryClass` must also contain three additional class attributes to finish interfacing with the rest of the workflow.

| Attribute | Type | Description |
|-----------|------|-------------|
| `extensions` | List[str] | Supported file extensions (e.g., `[".bin", ".dat"]`) |
| `spatial_dims` | int | 2 for 2D data, 3 for 3D data |
| `gui_kwargs` | List[str] | Keyword arguments for initialization accessible from the GUI |
| `cli_kwargs` | List[str] | Keyword arguments for initialization not accessible from the GUI |
| `default_gui_kwarg_vals` | List[Any] | Default values for each keyword argument in `gui_kwargs` |
| `default_cli_kwarg_vals` | List[Any] | Default values for each keyword argument in `cli_kwargs` |

See the existing [clarius_rf](utc_loaders/clarius_rf/) plugin for an example. Once implemented, this parser will be available from the GUI and CLI to run custom analysis with.

## Reference check

`scan_loading_step` (and the YAML workflow) compares the reference with the sample: the data shape (a reference with fewer depth samples or A-lines than the sample) and, for Clarius, the rf.yml acquisition settings (probe, transmit frequency / pulse, imaging and focal depth, gain settings, TGC, sampling rate, receive filters). The differences are stored on the image (`image_data.reference_mismatches`) and logged as warnings; `strict_reference_check=True` refuses such a reference instead. The GUI shows them before the analysis runs. The analysis skips windows deeper than a smaller reference, and windows on A-lines it lacks when a method reads the reference at the window's own lines.
