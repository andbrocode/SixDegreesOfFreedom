# SixDegreesOfFreedom

<img src="docs/logo.png" alt="SixDegrees logo" width="180" align="right"/>


**Basic Codes for 6-DoF Analysis**

The codes in this package enable comprehensive seismological processing of 6-degree-of-freedom (DoF) data. A 6-DoF station ideally combines co-located observations of three components of translation and three components of rotation data. The package provides well-documented functions for array-derived rotation computation, backazimuth analysis, velocity estimation, and advanced visualization tools.

## Installation



### Using Conda (Recommended)

1. Clone the repository:

```bash
git clone https://github.com/andbrocode/SixDegreesOfFreedom.git
cd SixDegreesOfFreedom/
```

1. Create and activate the conda environment:

```bash
conda env create -f docs/environment.yml
conda activate sixdegrees
conda install -c conda-forge cmcrameri
```

1. Upgrade pip and setuptools (required for editable installs):

```bash
pip install --upgrade pip setuptools wheel
```

1. Install the package in development mode (with Jupyter extras):

```bash
pip install -e ".[dev]"
```

1. Register a Jupyter kernel for this environment (once per machine):

```bash
python -m ipykernel install --user --name sixdegrees --display-name "Python (sixdegrees)"
```

In notebooks under `examples/`, select **Kernel → Change kernel → Python (sixdegrees)**.

**Note**: If you encounter an error about missing 'build_editable' hook, ensure you have setuptools >= 64.0.0 installed. The `setup.py` file is provided as a fallback for older setuptools versions.

### Jupyter: function help and completions

Docstrings and parameter hints in notebooks require an **editable install** and the correct kernel (see steps 4–5 above).

Verify in a notebook cell:

```python
import sixdegrees
print(sixdegrees.__file__)  # should point into .../src/sixdegrees/__init__.py
```

Useful introspection:

- **Shift+Tab** on a function call — parameter list (kernel + jedi)
- `?name` or `help(name)` — full docstring in the cell output
- `??name` — docstring plus source (with editable install)

For development, reload code after edits without restarting the kernel:

```python
%load_ext autoreload
%autoreload 2
```

Common imports (plot helpers are re-exported from the top level):

```python
from sixdegrees import sixdegrees, plot_dispersion_curves, plot_dispersion_traces
```



### Uninstallation

To uninstall the package:

1. **Uninstall the package** (if installed in development mode):

```bash
pip uninstall sixdegrees
```

1. **If you want to completely remove the conda environment**:

```bash
conda deactivate  # Exit the environment first
conda env remove -n sixdegrees
```

1. **To remove the cloned repository** (optional):

```bash
cd ..  # Navigate out of the repository directory
rm -rf SixDegreesOfFreedom/  # Remove the directory
```

**Note**: If you installed the package in development mode (`pip install -e .`), uninstalling will remove the package but keep your local repository files intact. You can reinstall later without re-cloning.

### Dependencies

The package requires Python ≥3.9 and the following main dependencies:

- numpy ≥1.20.0
- scipy ≥1.7.0
- matplotlib ≥3.4.0
- obspy ≥1.3.0
- pandas ≥1.3.0
- scikit-learn ≥0.24.0
- pyyaml ≥6.0
- acoustics ≥0.2.3
- cmcrameri ≥1.4 (perceptually uniform colormaps; `conda install -c conda-forge cmcrameri`)
- cartopy ≥0.20.0 (optional, for map plotting)

For a complete list of dependencies, see `docs/environment.yml`.

## Documentation



### Project Structure

The project is organized as follows:

- `src/sixdegrees/`: Core package code (src layout)
  - `sixdegrees.py`: Main implementation with comprehensive docstrings
  - `seismicarray.py`: Seismic array processing with full documentation
  - `plots/`: Visualization modules for data analysis and plotting
  - `utils/`: Utility functions for data processing
- `examples/`: Jupyter notebooks, example scripts, and workflows
  - `workflows/`: Ready-to-use processing workflows
    - `compute_adr/`: Array-derived rotation computation workflows
    - `compute_baz/`: Backazimuth analysis workflows
  - Various demonstration notebooks for different analysis types
  - Example configuration files and sample data
- `docs/`: Documentation and environment specifications
- `tests/`: Comprehensive test suite



### Quick Start

```python
from sixdegrees import sixdegrees

# Create configuration dictionary
config = {
    'tbeg': "2023-09-08 22:13:00",
    'tend': "2023-09-08 23:00:00",
    'station_lon': 11.275476,
    'station_lat': 48.162941,
    'seed': "XX.ROMY..",
    'rot_seed': ["XX.ROMY..BJZ", "XX.ROMY..BJN", "XX.ROMY..BJE"],
    'tra_seed': ["XX.ROMY..BHZ", "XX.ROMY..BHN", "XX.ROMY..BHE"],
    'data_source': "mseed_file",
    'path_to_mseed_file': "./data/romy_eventM6.8.mseed",
}

# Initialize sixdegrees object
sd = sixdegrees(conf=config)

# Load data
sd.load_data(config['tbeg'], config['tend'])

# Filter data
sd.filter_data(fmin=0.02, fmax=0.2)

# Compute backazimuth
baz_results = sd.compute_backazimuth(
    wave_type='love',
    baz_step=1,
    baz_win_sec=30,
    baz_win_overlap=0.5,
    out=True
)

# Compute velocities
velocities = sd.compute_velocities(
    wave_type='love',
    win_time_s=30.0,
    overlap=0.5,
    cc_threshold=0.75,
    method='odr'
)
```



### Caution

This is research code provided to you "as is" with NO WARRANTIES OF CORRECTNESS. Use at your own risk.

### Example Usage

The package includes several Jupyter notebooks and workflows in the `examples/` directory:

#### Jupyter Notebooks

- Array-derived rotation computation from the Pinon Flats seismic array
- Data acquisition examples for G-ring laser and BSPF station
- Analysis examples for BSPF station, ROMY ring laser, and G-ring laser
- Backazimuth analysis and visualization demos



#### Processing Workflows

- **Array-Derived Rotation (ADR)**: `examples/workflows/compute_adr/`
  - Daily continuous 6-DoF data creation from array data
  - SDS format storage and management
- **Backazimuth Analysis**: `examples/workflows/compute_baz/`
  - Automated backazimuth estimation and analysis
  - Data merging and visualization tools

See individual workflow README files for detailed usage instructions.

## Recent Updates



### Version 1.0.5

Bug-fix and feature release for dynamic tilt correction, stream masking, ADR geometry checks, and single-station 6-DoF body-wave analysis. Full notes: [`CHANGELOG.md`](CHANGELOG.md).

- **Love-wave backazimuth `cc_threshold`**: Kept transverse-power ranking for `CCmax` azimuth selection while storing the true zero-lag Pearson correlation `raw_cc` in `cc_mid`, `cc_max`, and `cc_optimal`, preventing co-arriving Rayleigh radial motion from suppressing valid Love-wave picks below `cc_threshold`
- **Dynamic tilt correction & `plot_tilt_correction`**: Fixed right-hand-rule gravitational tilt signs (`a_N - g·Θ_E`, `a_E + g·Θ_N`) and `raw=True` stream handling in `correct_tilt()`; added `plot_tilt_correction` for horizontal before/after waveform, tilt-residual (`Δ`), RMS, and variance-reduction comparisons (shown in `examples/XROMY_analysis_demo1.ipynb`)
- **Single-station 6-DoF body-wave analysis**: Added `sixdegrees.compute_body_waves`, `sixdegrees.utils.body_waves`, `plot_body_wave_zoom`, `plot_body_wave_analysis`, and `examples/XROMY_body_wave_demo.ipynb` for P/S horizontal slowness retrieval, refracted P incidence angle, post-critical SV ellipticity diagnostics, and free-surface upgoing `(P, SV, SH)` wavefield separation
- **Stream masking, dispersion & phase speeds**: `replace_values_in_window(..., raw=True)` now masks both `st` and `st0`; `compute_dispersion_curve` accepts `raw: bool = True` (`raw=False` preserves preprocessed `st`); windowed velocity estimators store unsigned phase speeds `abs(slope)` consistently even when `HZ` is unflipped
- **ADR & regression**: `seismicarray.compute_adr` warns on nearly collinear horizontal station geometries (`cond > 50`); `regression` supports optional `normalize: bool = False` (default `False` keeps v1.0.4 unscaled SVD compatibility)
- **Packaging & Python 3.12 support**: Relaxed `pandas` dependency to `>=1.3.0,<3.0.0`, cleaned `sixdegrees.plots.__all__` exports, included `py.typed` in source distributions, and resolved all Python 3.12+ LaTeX raw-string escape warnings



### Version 1.0.4

Correctness release for backazimuth, velocity, ADR, and supporting utilities. Full notes: [`CHANGELOG.md`](CHANGELOG.md).

- **Love/Rayleigh CCmax**: Rank trial azimuths with a transverse-power-weighted score; store a correlation-scaled value so one `cc_threshold` works for CCmax and CCmid
- **Translation alignment**: Match translation derivative order to rotation rate before Love/Rayleigh pairing
- **Orthogonal regression**: Replace deprecated `scipy.odr` with SVD total least squares (`method='odr'` unchanged)
- **ADR coordinates**: Keep seismogram columns and coordinate rows in the same station order
- **Filters / windows / KDE / decimation / frequency limits**: Highpass-only and lowpass-only filters, `optimize_parameters` time merging, KDE MAD and wrap fixes, non-integer decimation, corrected array frequency-limit formulas



### Version 1.0.3

- **Colormaps**: Integrated [cmcrameri](https://pypi.org/project/cmcrameri/) — sequential plots use `cm.imola`, diverging plots use `cm.vik`
- **Versioning**: Package version is defined only in `src/sixdegrees/__init__.py`



### Version 1.0.0

- **Stable release**: First production-ready release of the package
- **Src layout**: Package source moved from `sixdegrees/` to `src/sixdegrees/` for standard Python packaging
- **Packaging**: Version and build configuration consolidated in `pyproject.toml` and `setup.py`



### Version 0.1.1

- **Enhanced Documentation**: Added comprehensive docstrings to all core functions in `sixdegrees.py`
- **Improved Code Quality**: All functions now have proper type hints and detailed parameter descriptions
- **Better Developer Experience**: Enhanced code readability and maintainability



## Testing



### Test Structure

The test suite is organized into three main categories:

- `test_core/`: Tests for core functionality
  - Basic initialization
  - Data source handling
  - Configuration validation
  - Time and coordinate validation
- `test_plots/`: Tests for plotting functions
- `test_utils/`: Tests for utility functions



### Running Tests

To run the test suite:

```bash
# Run all tests
pytest

# Run specific test category
pytest tests/test_core/
pytest tests/test_plots/
pytest tests/test_utils/

# Run with coverage report
pytest --cov=sixdegrees tests/
```



## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run the test suite
5. Submit a pull request



## License

The license information is found in the LICENSE file