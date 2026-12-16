"""Overview of the geometric limits of an array for array-derived rotations."""

from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.patches import Patch
from obspy.signal.util import util_geo_km

_GAP_COLOR = '#D55E00'
_REFERENCE_COLOR = '#E31A1C'
_RADIAL_LABEL_DEG = 200.0


def _station_geometry(station_coordinates: dict, reference_station: str, exclude=None):
    """East/north offsets in km relative to the reference station."""
    exclude = set(exclude or [])
    ref = station_coordinates[reference_station]
    rows = []
    for station, coords in station_coordinates.items():
        if station in exclude:
            continue
        east_km, north_km = util_geo_km(
            ref['longitude'], ref['latitude'],
            coords['longitude'], coords['latitude'],
        )
        distance_km = float(np.hypot(east_km, north_km))
        azimuth = float(np.degrees(np.arctan2(east_km, north_km)) % 360.0)
        rows.append({
            'station': station,
            'code': station.split('.')[-1],
            'east_km': float(east_km),
            'north_km': float(north_km),
            'distance_km': distance_km,
            'azimuth_deg': azimuth,
            'reference': station == reference_station,
        })
    if not any(row['reference'] for row in rows):
        raise KeyError(f'Reference station {reference_station} is not in the coordinates')
    return rows


def _max_gap_deg(azimuths: np.ndarray) -> float:
    if azimuths.size < 2:
        return 360.0
    ordered = np.sort(np.mod(azimuths, 360.0))
    gaps = np.diff(ordered, append=ordered[0] + 360.0)
    return float(np.max(gaps))


def _projected_aperture_m(east_m: np.ndarray, north_m: np.ndarray, azimuth_deg: np.ndarray) -> np.ndarray:
    """Longest baseline from the reference along each azimuth, in metres."""
    az = np.radians(azimuth_deg)
    direction_e = np.sin(az)[:, None]
    direction_n = np.cos(az)[:, None]
    projected = east_m[None, :] * direction_e + north_m[None, :] * direction_n
    return np.max(np.abs(projected), axis=1)


def _array_response(east_km: np.ndarray, north_km: np.ndarray, klim: float, n: int = 241):
    """Power array transfer function in horizontal wavenumber (cycles/km)."""
    kx = np.linspace(-klim, klim, n)
    ky = np.linspace(-klim, klim, n)
    kx_grid, ky_grid = np.meshgrid(kx, ky)
    return kx, ky, _response_on_wavenumber(east_km, north_km, kx_grid, ky_grid)


def _array_response_polar(east_km: np.ndarray, north_km: np.ndarray, klim: float, n_k: int = 160, n_theta: int = 361):
    """Power transfer function on azimuth from north and wavenumber magnitude."""
    radius = np.linspace(0.0, klim, n_k)
    azimuth = np.linspace(0.0, 2.0 * np.pi, n_theta)
    azimuth_grid, radius_grid = np.meshgrid(azimuth, radius)
    kx = radius_grid * np.sin(azimuth_grid)
    ky = radius_grid * np.cos(azimuth_grid)
    response = _response_on_wavenumber(east_km, north_km, kx, ky)
    return azimuth, radius, response


def _response_on_wavenumber(east_km, north_km, kx, ky):
    phase = 2.0 * np.pi * (
        kx[..., None] * east_km[None, None, :]
        + ky[..., None] * north_km[None, None, :]
    )
    return np.abs(np.mean(np.exp(1j * phase), axis=-1)) ** 2


def _reference_marker(ax, theta, radius):
    ax.scatter(
        theta, radius, marker='^', s=78, c=_REFERENCE_COLOR,
        edgecolors='0.1', linewidths=0.6, zorder=5, clip_on=False,
    )


def _hz(value: Optional[float]) -> str:
    if value is None or not np.isfinite(value):
        return ''
    return f'{value:.4f} Hz'


def _label_radial_axis(ax, unit: str, angle_deg: float = _RADIAL_LABEL_DEG):
    """Place radial tick labels, and the unit, along one azimuth."""
    ax.set_rlabel_position(angle_deg)
    ax.text(
        np.radians(angle_deg),
        ax.get_rmax() * 1.14,
        unit,
        fontsize=8,
        ha='center',
        va='center',
        clip_on=False,
    )


def _colored_title(ax, left: str, right: str, right_color: str):
    box = HPacker(
        children=[
            TextArea(left, textprops=dict(color='0.12', fontsize=12)),
            TextArea(right, textprops=dict(color=right_color, fontsize=12)),
        ],
        align='baseline', pad=0, sep=0,
    )
    ax.add_artist(AnchoredOffsetbox(
        loc='lower left', child=box, frameon=False,
        bbox_to_anchor=(0.0, 1.0), bbox_transform=ax.transAxes, borderpad=0.35,
    ))


def plot_array_assessment(
    station_coordinates: dict,
    reference_station: str,
    velocity: float,
    *,
    failed_stations: Optional[list] = None,
    amplitude_calibration: float = 0.03,
    wavelength_optimistic: float = 0.25,
    wavelength_conservative: float = 0.1,
    array_response_polar: bool = True,
    save_path: Optional[str] = None,
):
    """Four-panel assessment of an array for array-derived rotations.

    ``velocity`` is the apparent velocity in m/s. Along azimuth
    :math:`\\theta`, :math:`L` is the longest baseline from the reference.
    The lower frequency is :math:`f_{\\min} = \\varepsilon v / L`, with
    :math:`\\varepsilon` the amplitude calibration. The upper frequencies are
    :math:`f = \\alpha v / L`. The optimistic bound uses :math:`\\alpha = 0.25`
    (Spudich and Fletcher, 2008). The conservative bound uses
    :math:`\\alpha = 0.1` (Langston, 2007).

    Parameters
    ----------
    velocity :
        Apparent velocity in m/s.
    amplitude_calibration :
        Relative amplitude calibration :math:`\\varepsilon`. It sets the
        lowest frequency at which the differential motion exceeds the
        calibration error. Default 0.03.
    array_response_polar :
        Draw the array response in polar wavenumber. A Cartesian
        :math:`k_x, k_y` panel is used when this is false.
    """
    if velocity <= 0:
        raise ValueError('velocity must be positive, in m/s')
    if amplitude_calibration < 0:
        raise ValueError('amplitude_calibration must be non-negative')
    rows = _station_geometry(station_coordinates, reference_station, failed_stations)
    others = [row for row in rows if not row['reference']]
    if not others:
        raise ValueError('The array needs at least one station besides the reference')

    east = np.array([row['east_km'] for row in others])
    north = np.array([row['north_km'] for row in others])
    distance = np.array([row['distance_km'] for row in others])
    azimuth = np.array([row['azimuth_deg'] for row in others])
    aperture_km = float(np.max(distance))
    gap = _max_gap_deg(azimuth)

    fig = plt.figure(figsize=(11.6, 10.4))
    ax_map = fig.add_subplot(2, 2, 1)
    ax_cov = fig.add_subplot(2, 2, 2, projection='polar')
    if array_response_polar:
        ax_arf = fig.add_subplot(2, 2, 3, projection='polar')
    else:
        ax_arf = fig.add_subplot(2, 2, 3)
    ax_freq = fig.add_subplot(2, 2, 4, projection='polar')

    # (a) station distribution
    ax_map.axhline(0, color='0.85', lw=0.6, zorder=0)
    ax_map.axvline(0, color='0.85', lw=0.6, zorder=0)
    for x, y, dist, code in zip(east, north, distance, [r['code'] for r in others]):
        ax_map.plot([0, x], [0, y], color='0.75', lw=0.7, zorder=1)
        ax_map.annotate(
            f'{dist:.1f} km',
            (x, y),
            textcoords='offset points',
            xytext=(4, 3),
            fontsize=6.5,
            color='0.25',
            zorder=3,
        )
    ax_map.scatter(east, north, s=36, c='#0072B2', edgecolors='0.15', linewidths=0.4, zorder=4)
    _reference_marker(ax_map, [0], [0])
    span = max(aperture_km * 1.25, 1.0)
    ax_map.set_xlim(-span, span)
    ax_map.set_ylim(-span, span)
    ax_map.set_aspect('equal', adjustable='box')
    ax_map.set_xlabel('east of reference (km)')
    ax_map.set_ylabel('north of reference (km)')
    ax_map.set_title(f'(a)  {reference_station}', loc='left', fontsize=12, color='0.12')
    ax_map.grid(True, color='0.9', lw=0.5)
    listed = sorted(rows, key=lambda row: row['code'])
    for index, row in enumerate(listed):
        ax_map.text(
            1.03,
            1.0 - (index + 0.5) / len(listed),
            row['code'],
            transform=ax_map.transAxes,
            ha='left',
            va='center',
            fontsize=6.5,
            color=_REFERENCE_COLOR if row['reference'] else '0.15',
            clip_on=False,
        )

    # (b) distance against azimuth
    ax_cov.set_theta_zero_location('N')
    ax_cov.set_theta_direction(-1)
    theta = np.radians(azimuth)
    ax_cov.scatter(theta, distance, s=36, c='#0072B2', edgecolors='0.15', linewidths=0.4, zorder=3)
    _reference_marker(ax_cov, [0.0], [0.0])
    ordered = np.sort(azimuth)
    gaps = np.diff(ordered, append=ordered[0] + 360.0)
    gap_start = float(ordered[int(np.argmax(gaps))])
    gap_end = gap_start + gap
    gap_theta = np.linspace(np.radians(gap_start), np.radians(gap_end), 40)
    ax_cov.plot(gap_theta, np.full_like(gap_theta, aperture_km), color=_GAP_COLOR, lw=2.0, zorder=2)
    _label_radial_axis(ax_cov, 'km')
    _colored_title(ax_cov, '(b)  distance vs azimuth    ', f'max gap {gap:.0f}°', _GAP_COLOR)
    ax_cov.tick_params(labelsize=8)

    # (c) array response in wavenumber
    all_east = np.concatenate([[0.0], east])
    all_north = np.concatenate([[0.0], north])
    klim = 3.0 / max(aperture_km, 0.2)
    if array_response_polar:
        azimuth_k, radius_k, response = _array_response_polar(all_east, all_north, klim)
        db = 10.0 * np.log10(np.clip(response, 1e-6, None))
        ax_arf.set_theta_zero_location('N')
        ax_arf.set_theta_direction(-1)
        mesh = ax_arf.pcolormesh(
            azimuth_k, radius_k, db, cmap='magma', vmin=-30, vmax=0, shading='auto',
        )
        _label_radial_axis(ax_arf, r'km$^{-1}$')
        ax_arf.tick_params(labelsize=8)
        ax_arf.set_title('(c)  array response', loc='left', fontsize=12, color='0.12', pad=16)
    else:
        kx, ky, response = _array_response(all_east, all_north, klim)
        db = 10.0 * np.log10(np.clip(response, 1e-6, None))
        mesh = ax_arf.pcolormesh(kx, ky, db, cmap='magma', vmin=-30, vmax=0, shading='auto')
        ax_arf.set_aspect('equal', adjustable='box')
        ax_arf.set_xlabel(r'$k_x$ (km$^{-1}$)')
        ax_arf.set_ylabel(r'$k_y$ (km$^{-1}$)')
        ax_arf.set_title('(c)  array response', loc='left', fontsize=12, color='0.12')
    cbar = fig.colorbar(mesh, ax=ax_arf, fraction=0.046, pad=0.08)
    cbar.set_label('transfer function (dB)', fontsize=9)

    # (d) frequency limits as polar radii
    ax_freq.set_theta_zero_location('N')
    ax_freq.set_theta_direction(-1)
    az_grid = np.linspace(0.0, 360.0, 361)
    length_m = _projected_aperture_m(east * 1000.0, north * 1000.0, az_grid)
    usable = length_m >= 0.2 * np.nanmax(length_m)
    f_low = np.full_like(length_m, np.nan)
    f_opt = np.full_like(length_m, np.nan)
    f_con = np.full_like(length_m, np.nan)
    f_low[usable] = amplitude_calibration * velocity / length_m[usable]
    f_opt[usable] = wavelength_optimistic * velocity / length_m[usable]
    f_con[usable] = wavelength_conservative * velocity / length_m[usable]
    theta = np.radians(az_grid)
    band = np.isfinite(f_low) & np.isfinite(f_con) & np.isfinite(f_opt)
    ax_freq.fill_between(
        theta, f_low, f_con, where=band & (f_con >= f_low),
        color='#0072B2', alpha=0.28, linewidth=0, zorder=1,
    )
    ax_freq.fill_between(
        theta, f_con, f_opt, where=band & (f_opt >= f_con),
        color='#D55E00', alpha=0.28, linewidth=0, zorder=1,
    )
    ax_freq.plot(theta, f_low, color='0.15', lw=1.5, zorder=3)
    ax_freq.plot(theta, f_con, color='#0072B2', lw=1.6, zorder=3)
    ax_freq.plot(theta, f_opt, color='#D55E00', lw=1.6, zorder=3)
    circle = np.linspace(0.0, 2.0 * np.pi, 361)
    shortest = {}
    for key, values, color in (
        ('low', f_low, '0.15'),
        ('con', f_con, '#0072B2'),
        ('opt', f_opt, '#D55E00'),
    ):
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            continue
        shortest[key] = float(np.min(finite))
        ax_freq.plot(
            circle, np.full_like(circle, shortest[key]),
            color=color, lw=1.15, ls='--', zorder=4,
        )
    if np.isfinite(f_opt).any():
        ax_freq.set_rlim(0.0, float(np.nanmax(f_opt)) * 1.18)
    _label_radial_axis(ax_freq, 'Hz')
    ax_freq.tick_params(labelsize=8)
    ax_freq.set_title(
        f'(d)  frequency limits at {velocity / 1000:.2f} km/s',
        loc='left', fontsize=12, color='0.12', pad=16,
    )
    ax_freq.legend(
        handles=[
            Line2D([0], [0], color='0.15', lw=1.5, label=fr'lower, calibration {amplitude_calibration:g}'),
            Line2D([0], [0], color='#0072B2', lw=1.6, label=fr'upper, {wavelength_conservative:.2f} wavelength'),
            Line2D([0], [0], color='#D55E00', lw=1.6, label=fr'upper, {wavelength_optimistic:.2f} wavelength'),
            *[
                Line2D([0], [0], color=color, lw=1.15, ls='--', label=_hz(shortest[key]))
                for key, color in (('low', '0.15'), ('con', '#0072B2'), ('opt', '#D55E00'))
                if key in shortest
            ],
            Patch(facecolor='#0072B2', alpha=0.35, label='conservative band'),
            Patch(facecolor='#D55E00', alpha=0.35, label='optimistic extension'),
        ],
        frameon=False, fontsize=7.5, loc='upper center',
        bbox_to_anchor=(0.5, -0.08), ncol=2, borderaxespad=0,
        columnspacing=1.1, handletextpad=0.45,
    )

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.38)
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches='tight', facecolor='white')
    return fig
