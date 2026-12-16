# Changelog

All notable changes to this project are documented in this file.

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
