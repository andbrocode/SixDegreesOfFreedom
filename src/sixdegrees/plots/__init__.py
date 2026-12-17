"""
Plotting functions for sixdegrees package.
"""

from .plot_animate_waveforms import animate_waveforms
from .plot_animate_waveforms_3d import animate_waveforms_3d
from .plot_array_geometry import plot_array_geometry
from .plot_spectra_comparison_fill import plot_spectra_comparison_fill
from .plot_waveform_cc import plot_waveform_cc
from .plot_cwt_all import plot_cwt_all
from .plot_velocities import plot_velocities
from .plot_velocities_win import plot_velocities_win
from .plot_velocity_comparison import plot_velocity_comparison
from .plot_velocity_method_comparison import plot_velocity_method_comparison
from .plot_backazimuth_results import plot_backazimuth_results
from .plot_backazimuth_map import plot_backazimuth_map
from .plot_event_overview import plot_event_overview
from .plot_dispersion_traces import (
    plot_dispersion_traces,
    plot_dispersion_traces_with_broadband,
)
from .plot_dispersion_curves import plot_dispersion_curves
from .plot_body_waves import (
    plot_body_wave_analysis,
    plot_body_wave_zoom,
)
from .plot_tilt_correction import plot_tilt_correction

__all__ = [
    "animate_waveforms",
    "animate_waveforms_3d",
    "plot_array_geometry",
    "plot_spectra_comparison_fill",
    "plot_waveform_cc",
    "plot_cwt_all",
    "plot_velocities",
    "plot_velocities_win",
    "plot_velocity_comparison",
    "plot_velocity_method_comparison",
    "plot_backazimuth_results",
    "plot_backazimuth_map",
    "plot_event_overview",
    "plot_dispersion_traces",
    "plot_dispersion_traces_with_broadband",
    "plot_dispersion_curves",
    "plot_body_wave_zoom",
    "plot_body_wave_analysis",
    "plot_tilt_correction",
]
