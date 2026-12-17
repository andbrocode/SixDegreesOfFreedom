# Changelog

All notable changes to this project are documented in this file.

## [1.0.5] — 2026-12-16

Bug-fix and feature release correcting right-hand-rule gravitational tilt removal, raw/processed stream masking consistency, ADR geometry conditioning diagnostics, and adding single-station 6-DoF body-wave analysis and visualization.

### Tilt correction, backazimuth thresholding, and stream masking

- **`sixdegrees.compute_backazimuth` & `optimize_parameters`**: Kept transverse-power-weighted ranking (`raw_cc × transverse_fraction`) to break the ±90° plateau in `CCmax`, while storing the true zero-lag Pearson correlation `raw_cc` in `cc_max`, `cc_mid`, and `cc_optimal`. Previously, capping stored correlations at `min(|raw_cc|, transverse_fraction)` discarded high-coherence Love-wave windows whenever co-arriving Rayleigh radial motion lowered `P_{a_T}/(P_{a_R}+P_{a_T})` below `cc_threshold`.
- **`sixdegrees.correct_tilt`**: Fixed reversed right-hand-rule gravitational tilt signs (`a_{N,corr} = a_N - g·Θ_E`, `a_{E,corr} = a_E + g·Θ_N`) so Rayleigh-wave tilt leakage is subtracted rather than added. When `raw=True`, `self.st0` is now tilt-corrected from `self.st0`'s own `*JE`/`*JN` traces instead of subtracting filtered `self.st` traces. Stores `self.st_before_tilt` (kept synchronized across `trim`) for before/after waveform comparison.
- **New plotting utility `sixdegrees.plots.plot_tilt_correction`**: 4-panel horizontal waveform and removed-tilt residual (`Δ = before - after`) plot with per-component RMS and percentage variance reduction metrics (demonstrated in `examples/XROMY_analysis_demo1.ipynb`).
- **`sixdegrees.replace_values_in_window`**: When `raw=True`, applies masking to **both** `self.st` and `self.st0` (matching its docstring and `polarity_stream`/`correct_tilt`), instead of skipping `self.st`.
- **`sixdegrees.compute_dispersion_curve`**: Added optional `raw: bool = True` parameter (default unchanged) so callers can pass `raw=False` to preserve glitch masking or tilt correction applied to `self.st`.
- **Phase-velocity magnitude (`compute_velocities`, `compute_velocities_optimized`, `compute_velocity_for_window`)**: Stores unsigned phase speeds `abs(slope)` across all windowed velocity estimators (consistent with `compute_dispersion_curve`) so Rayleigh phase velocities remain positive even when `HZ` has not been pre-inverted or a window heading reverses polarity.

### Packaging, exports, and Python 3.12 compatibility

- **Python 3.12 compatibility**: Relaxed `pandas` upper bound from `<2.0.0` to `<3.0.0` in `pyproject.toml` and `setup.py`, and converted LaTeX `\mu` string literals to raw strings (`r"..."`) to eliminate Python 3.12+ `SyntaxWarning`s.
- **Package exports & distribution**: Cleaned stale symbols from `sixdegrees.plots.__all__` (exporting `plot_backazimuth_map` and `plot_event_overview`), included `src/sixdegrees/py.typed` in `MANIFEST.in`, and updated `.gitignore` for build artifacts.

### Array-derived rotation (ADR) and regression

- **`seismicarray.compute_adr`**: Validates that at least 3 active 3-component stations are available and emits a `UserWarning` when active horizontal `(E, N)` station geometry is nearly collinear (2-D condition number `> 50`).
- **`sixdegrees.utils.regression`**: Added optional `normalize: bool = False` flag to `_orthogonal_regression` and `regression` (default `False` preserves unscaled SVD compatibility with v1.0.4).

### Single-station 6-DoF body-wave analysis

- **New module `sixdegrees.utils.body_waves` & method `sixdegrees.compute_body_waves`**: Retrieves P- and S-wave horizontal slownesses (`p = -ω̇_T / a_{Z,up}` and `|ω̇_Z / a_T| = p_{SH}/2`), 3-C apparent P polarization (`θ̄_P = 2θ_{PS}`), wavelength-effective shear velocity `v_s^eff`, converted-`SV↓` fraction, refracted P incidence angle `θ_P`, post-critical SV ellipticity diagnostics, SH trial-backazimuth SV-leakage trade-offs, and free-surface upgoing `(P↑, SV↑, SH↑)` wavefield decomposition (automatically tracking `pol_dict` polarity state).
- **New plotting module `sixdegrees.plots.plot_body_waves`**: Added `plot_body_wave_zoom` and `plot_body_wave_analysis`, plus example notebook `examples/XROMY_body_wave_demo.ipynb`.

## [1.0.4] — 2026-12-06

Correctness release focused on 6-DoF backazimuth, phase velocity, ADR geometry, and supporting estimators. API surface is largely unchanged; several results (especially Love CCmax headings, velocities after derivative alignment, and KDE uncertainties) can differ from 1.0.3 on the same inputs.

### Backazimuth

- **Love/Rayleigh CCmax search**: Normalized correlation alone is flat over a ±90° half-plane for linearly polarized waves. Trial headings are ranked by `raw_cc × transverse_power_fraction`.
- **Threshold alignment**: Stored CCmax values use `correlation_scaled_score` (`sign(cc) · min(|cc|, transverse_fraction)`) so one `cc_threshold` applies to both CCmax and CCmid. CCmid zero-crossings remain on the raw signed correlation (Yuan et al.–style midpoint).
- **Fine azimuth grid**: Fine-search backazimuths wrap into `[0, 360)` so ObsPy `rotate_ne_rt` is not handed 360°/365°.
- **Tangent without catalog baz**: Love-style transverse pairing no longer applies the Rayleigh “flip if CC < 0” rule when no theoretical heading is available.
- **`compare_backazimuth_methods`**: `Toverlap` accepts a fraction in `[0, 1)` or a percent value; overlap is passed through correctly to the windowed estimators.

### Velocities and dispersion

- **Derivative alignment**: Before Love/Rayleigh pairing and regression, translation is brought to the derivative order that matches rotation rate (acceleration ↔ rotation rate) via `_align_translation`.
- **`compute_velocities_optimized`**: Uses filtered (`raw=False`) rotation/translation streams together, and resolves theoretical backazimuth safely when present.
- **`optimize_parameters`**: Window center times use the forward window index; overlapping band picks are merged by time (keep higher CC) before velocity regression.

### Regression and statistics

- **`method='odr'`**: Implemented with SVD total least squares instead of deprecated `scipy.odr`. Call sites and method name are unchanged.
- **KDE backazimuth (`get_kde_stats`)**: Drop non-finite samples; wrap estimate into `[0, 360)`; stop wrapping KDE *densities*; report `kde_mad` about the shifted peak; safer weighted deviation.
- **KDE velocity (`get_kde_stats_velocity`)**: Evaluate on a data-adaptive grid instead of a fixed 0–5900 m/s / 100 m/s mesh that quantized and clipped peaks.

### Array-derived rotation (ADR)

- **Station order**: ADR seismogram columns and ENU coordinate rows are built for the same stations in the same order (ObsPy column ↔ coordinate row pairing).
- **Coordinates helper**: `_enu_offset` / `_prepare_coordinates_for_adr` refactored so offsets stay consistent with the stations actually used.

### Filtering, decimation, frequency limits

- **`filter_data`**: `fmin`-only applies highpass; `fmax`-only applies lowpass (previously the highpass path used `fmax`).
- **`Decimator`**: Integer cascaded decimation when the ratio is an integer; otherwise integer stages that do not pass the target, then a final resample — avoids truncating non-integer ratios.
- **Array frequency-limit plots**: `fmin` uses amplitude × max projection in the denominator; `fmax` uses min projections; weak/invalid max projections are masked more carefully.

### Testing

- Dispersion / backazimuth wrap regression coverage updated for the fine-grid `% 360` behavior.

### Upgrade notes

- Re-run analyses that depended on Love/Rayleigh **CCmax** picks or on velocities from velocity-unit translation against rotation rate; results may change for the better.
- `cc_threshold` semantics for CCmax are now intentionally aligned with correlation (and transverse quality), not with the raw product `cc × weight`.
- Orthogonal regression slopes can differ slightly from SciPy ODR on noisy windows; the estimator remains total least squares through the origin when `zero_intercept=True`.

## [1.0.3]

- Integrated cmcrameri colormaps (`cm.imola` sequential, `cm.vik` diverging).
- Package version defined only in `src/sixdegrees/__init__.py`.

## [1.0.0]

- First production-ready release.
- Src layout (`src/sixdegrees/`) and packaging via `pyproject.toml` / `setup.py`.

## [0.1.1]

- Expanded docstrings, type hints, and developer-facing documentation on core APIs.
