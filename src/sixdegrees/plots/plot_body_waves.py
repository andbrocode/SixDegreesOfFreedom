"""
Plotting functions for 6-DoF body-wave slowness, polarization, and free-surface
wavefield decomposition results from ``sixdegrees.compute_body_waves``.
"""

from typing import Dict, Optional, Tuple
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
# from cmcrameri import cm


def _get_scales(unitscale: str) -> Tuple[float, str, float, str]:
    if unitscale == "nano":
        return 1e6, r"$\mu$m/s$^2$", 1e9, "nrad/s"
    if unitscale == "micro":
        return 1e3, r"mm/s$^2$", 1e6, r"$\mu$rad/s"
    raise ValueError(f"Invalid unitscale: {unitscale!r}. Use 'nano' or 'micro'.")


def plot_body_wave_zoom(
    body_wave_results: Dict,
    p_window: Tuple[float, float] = (-50.0, 120.0),
    s_window: Tuple[float, float] = (-50.0, 120.0),
    unitscale: str = "nano",
    vscale_factor: Optional[float] = None,
    figsize: Tuple[float, float] = (14.0, 8.0),
    title: Optional[str] = None,
) -> Figure:
    """
    Plot 2x2 P-wave and S-wave 6-DoF waveform zoom-in comparing the P-SV system
    (``-a_{Z,up}`` vs ``omega_dot_T``) and SH system (``a_T`` vs ``omega_dot_Z``).

    Parameters
    ----------
    body_wave_results : dict
        Output dictionary returned by :meth:`sixdegrees.compute_body_waves`.
    p_window, s_window : tuple of (float, float), optional
        Time windows in seconds around the P and S reference arrivals
        (default: ``(-50.0, 120.0)``).
    unitscale : {'nano', 'micro'}, optional
        Display scale for acceleration and rotation rate (default: ``'nano'``,
        corresponding to ``um/s^2`` and ``nrad/s``).
    vscale_factor : float, optional
        Visual rotation-rate multiplier (in ``km/s`` when ``unitscale='nano'``)
        used for overlay alignment; true unscaled peak ``|omega_dot|`` is always
        reported in the annotation box. Defaults to observed ``v_app^S`` (km/s),
        or ``4.5`` if unavailable.
    figsize : tuple, optional
        Figure dimensions in inches (default: ``(14, 8)``).
    title : str, optional
        Custom figure suptitle.

    Returns
    -------
    matplotlib.figure.Figure
    """
    tra_scale, tra_unit, rot_scale, rot_unit = _get_scales(unitscale)

    t = np.asarray(body_wave_results["time"], dtype=float)
    wf = body_wave_results["waveforms"]
    arr = body_wave_results["arrivals"]
    params = body_wave_results["parameters"]
    p_res = body_wave_results["p_wave"]
    s_res = body_wave_results["s_wave"]

    az_down = np.asarray(wf["a_z_down"], dtype=float) * tra_scale
    at = np.asarray(wf["a_t"], dtype=float) * tra_scale
    wt = np.asarray(wf["omega_dot_t"], dtype=float) * rot_scale
    wz = np.asarray(wf["omega_dot_z"], dtype=float) * rot_scale

    p_arr = arr["p_arrival"]
    s_arr = arr["s_arrival"]
    shift_s = params["arrival_shift"]
    p_win_s = params["p_win_sec"]
    s_win_s = params["s_win_sec"]
    phase_times = arr.get("phases", {})

    if vscale_factor is None:
        v_s_km = s_res.get("apparent_velocity", np.nan) / 1e3
        v_p_km = p_res.get("apparent_velocity", np.nan) / 1e3
        if np.isfinite(v_s_km) and v_s_km > 0.0:
            vfactor = round(float(v_s_km), 1)
        elif np.isfinite(v_p_km) and v_p_km > 0.0:
            vfactor = round(float(v_p_km), 1)
        else:
            vfactor = 4.5
    else:
        vfactor = float(vscale_factor)

    col_p = 'green'
    col_s = 'blue'
    col_rot = 'darkred'

    fig, axes = plt.subplots(2, 2, figsize=figsize, sharex=False)

    def _draw_panel(ax, tra_arr, rot_arr, anc_s, win, panel_title, ylab_l, ylab_r, fam, reg_win):
        m = (t >= anc_s + win[0]) & (t <= anc_s + win[1])
        x = t[m] - anc_s
        yt = tra_arr[m]
        yr_raw = rot_arr[m]
        yr_scaled = yr_raw * vfactor

        ax.plot(x, yt, color="0.12", lw=1.25)
        ax2 = ax.twinx()
        ax2.plot(x, yr_scaled, color=col_rot, lw=1.25)

        if len(yt) > 0:
            absmax = max(float(np.nanmax(np.abs(np.concatenate([yt, yr_scaled])))), 1e-9) * 1.10
        else:
            absmax = 1.0
        ax.set_ylim(-absmax, absmax)
        ax2.set_ylim(-absmax, absmax)

        fcol = col_p if fam == "P" else col_s
        lidx = 0
        for ph in (["P", "pP", "PP"] if fam == "P" else ["S", "SS"]):
            if ph in phase_times and np.isfinite(phase_times[ph]):
                xrel = (phase_times[ph] + shift_s) - anc_s
                if win[0] <= xrel <= win[1]:
                    ax.axvline(
                        xrel,
                        color=fcol,
                        ls="--" if len(ph) == 1 else ":",
                        lw=1.25,
                        alpha=0.9,
                    )
                    ax.text(
                        xrel + 1.5,
                        absmax * (0.90 - 0.13 * lidx),
                        ph,
                        va="top",
                        fontsize=11,
                        fontweight="bold",
                        color=fcol,
                    )
                    lidx += 1

        ax.axvspan(shift_s, shift_s + reg_win, color=fcol, alpha=0.13, zorder=0)
        m_dir = (t >= anc_s + shift_s) & (t <= anc_s + shift_s + reg_win)
        if np.sum(m_dir) >= 3 and np.std(tra_arr[m_dir]) > 0.0 and np.std(rot_arr[m_dir]) > 0.0:
            cc_dir = float(np.corrcoef(tra_arr[m_dir], rot_arr[m_dir])[0, 1])
        else:
            cc_dir = np.nan

        if abs(shift_s) > 0.0:
            ax.text(
                0.03,
                0.05,
                f"shift: {shift_s:+.1f} s",
                transform=ax.transAxes,
                va="bottom",
                ha="left",
                fontsize=10,
                color=fcol,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85),
            )
        ax.text(
            0.98,
            0.95,
            f"x{vfactor:.1f}",
            transform=ax.transAxes,
            va="top",
            ha="right",
            fontsize=11.5,
            color=col_rot,
        )
        peak_a = float(np.nanmax(np.abs(yt))) if len(yt) > 0 else np.nan
        peak_w = float(np.nanmax(np.abs(yr_raw))) if len(yr_raw) > 0 else np.nan
        ax.text(
            0.55,
            0.04,
            f"peak |a|: {peak_a:.2f} {tra_unit}\n"
            f"peak |$|\u03c9\u0307$|$ (true): {peak_w:.2f} {rot_unit}\n".replace("$|\u03c9\u0307$|", r"\dot{\omega}")
            + f"direct-{fam} CC$_0$: {cc_dir:+.2f}",
            transform=ax.transAxes,
            va="bottom",
            ha="left",
            fontsize=9.3,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.72", alpha=0.90),
        )
        ax.set_title(panel_title, fontsize=12.5)
        ax.set_ylabel(ylab_l, fontsize=11.5)
        ax2.set_ylabel(ylab_r, color=col_rot, fontsize=11.5)
        ax2.tick_params(axis="y", colors=col_rot)
        ax.grid(True, alpha=0.3, ls="--")

    _draw_panel(
        axes[0, 0],
        az_down,
        wt,
        p_arr,
        p_window,
        r"P–SV system: $-a_{Z,\mathrm{up}}$ vs $\dot{\omega}_T$",
        rf"$-a_{{Z,\mathrm{{up}}}}$ ({tra_unit})",
        rf"$\dot{{\omega}}_T$ ({rot_unit})",
        "P",
        p_win_s,
    )
    _draw_panel(
        axes[0, 1],
        az_down,
        wt,
        s_arr,
        s_window,
        r"P–SV system: $-a_{Z,\mathrm{up}}$ vs $\dot{\omega}_T$",
        rf"$-a_{{Z,\mathrm{{up}}}}$ ({tra_unit})",
        rf"$\dot{{\omega}}_T$ ({rot_unit})",
        "S",
        s_win_s,
    )
    _draw_panel(
        axes[1, 0],
        at,
        wz,
        p_arr,
        p_window,
        r"SH system: $a_T$ vs $\dot{\omega}_Z$",
        rf"$a_T$ ({tra_unit})",
        rf"$\dot{{\omega}}_Z$ ({rot_unit})",
        "P",
        p_win_s,
    )
    _draw_panel(
        axes[1, 1],
        at,
        wz,
        s_arr,
        s_window,
        r"SH system: $a_T$ vs $\dot{\omega}_Z$",
        rf"$a_T$ ({tra_unit})",
        rf"$\dot{{\omega}}_Z$ ({rot_unit})",
        "S",
        s_win_s,
    )

    ref_model = params.get("earth_model", "model").upper()
    for row in range(2):
        axes[row, 0].set_xlabel(f"Time w.r.t. {ref_model} P arrival (s)", fontsize=11.5)
        axes[row, 1].set_xlabel(f"Time w.r.t. {ref_model} S arrival (s)", fontsize=11.5)

    for idx, (r, c) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        axes[r, c].text(
            0.02,
            0.96,
            f"({chr(97 + idx)})",
            transform=axes[r, c].transAxes,
            va="top",
            ha="left",
            fontsize=13,
            fontweight="bold",
        )

    if title is None:
        baz_val = params.get("baz", np.nan)
        dist_km = params.get("distance_km", np.nan)
        meta_parts = [f"BAz: {baz_val:.1f}°" if np.isfinite(baz_val) else None]
        if dist_km is not None and np.isfinite(dist_km):
            meta_parts.append(f"Distance: {dist_km:.0f} km")
        meta_str = ", ".join(p for p in meta_parts if p)
        title = f"6-DoF Body-Wave P & S Zoom-in ({meta_str})" if meta_str else "6-DoF Body-Wave P & S Zoom-in"

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    return fig


def plot_body_wave_analysis(
    body_wave_results: Dict,
    p_window: Tuple[float, float] = (-50.0, 120.0),
    s_window: Tuple[float, float] = (-50.0, 120.0),
    unitscale: str = "nano",
    figsize: Tuple[float, float] = (15.0, 11.5),
    title: Optional[str] = None,
) -> Figure:
    """
    Plot 3x2 diagnostic summary of 6-DoF body-wave horizontal slowness, P-wave
    refracted incidence angle, post-critical SV ellipticity check, and upgoing
    ``(P, SV)`` free-surface wavefield decomposition.

    Panels
    ------
    (a) P-wave 6-DoF traction match & upgoing ``(P_up, SV_up)`` separation
    (b) S-wave 6-DoF traction match (``-a_{Z,up}`` vs ``v_app^S * omega_dot_T``)
    (c) P-wave polarization (``bar_theta_P = 2 * theta_PS``) vs 6-DoF true ``theta_P``
    (d) S-wave particle motion & post-critical SV ellipticity check
    (e) Direct-P apparent horizontal velocity regression
    (f) Direct-S apparent horizontal velocity regression

    Returns
    -------
    matplotlib.figure.Figure
    """
    tra_scale, tra_unit, rot_scale, rot_unit = _get_scales(unitscale)
    vel_unit_scale = tra_scale / rot_scale  # 1e-3 for 'nano' -> converts m/s to km/s

    t = np.asarray(body_wave_results["time"], dtype=float)
    wf = body_wave_results["waveforms"]
    arr = body_wave_results["arrivals"]
    params = body_wave_results["parameters"]
    p_res = body_wave_results["p_wave"]
    s_res = body_wave_results["s_wave"]
    decomp = body_wave_results["decomposition"]

    az_up = np.asarray(wf["a_z_up"], dtype=float) * tra_scale
    az_down = np.asarray(wf["a_z_down"], dtype=float) * tra_scale
    ar = np.asarray(wf["a_r"], dtype=float) * tra_scale
    wt = np.asarray(wf["omega_dot_t"], dtype=float) * rot_scale

    a_p_up = np.asarray(decomp["a_p_up"], dtype=float) * tra_scale
    a_sv_up = np.asarray(decomp["a_sv_up"], dtype=float) * tra_scale

    p_arr = arr["p_arrival"]
    s_arr = arr["s_arrival"]
    shift_s = params["arrival_shift"]
    p_win_s = params["p_win_sec"]
    s_win_s = params["s_win_sec"]
    phase_times = arr.get("phases", {})
    ref_model = params.get("earth_model", "PREM").upper()

    mp_plot = (t >= p_arr + p_window[0]) & (t <= p_arr + p_window[1])
    ms_plot = (t >= s_arr + s_window[0]) & (t <= s_arr + s_window[1])
    mp = np.asarray(p_res["window_mask"], dtype=bool)
    ms = np.asarray(s_res["window_mask"], dtype=bool)

    v_app_p_disp = p_res["apparent_velocity"] * vel_unit_scale  # km/s for 'nano'
    v_app_s_disp = s_res["apparent_velocity"] * vel_unit_scale
    vs_eff_disp = p_res["vs_eff"] * vel_unit_scale
    vs_crust_disp = s_res["vs_crust"] * vel_unit_scale

    col_p = 'green'
    col_p_alt = 'darkgreen'
    col_sv_up = 'blue'
    col_s = 'darkblue'
    col_rot = 'darkred'

    fig, axes = plt.subplots(3, 2, figsize=figsize, sharex=False)

    # (a) P-wave 6-DoF traction match & upgoing (P, SV) separation
    ax_a = axes[0, 0]
    ax_a2 = ax_a.twinx()
    xp = t[mp_plot] - p_arr
    yp_z = az_down[mp_plot]
    yp_w = wt[mp_plot] * (v_app_p_disp if np.isfinite(v_app_p_disp) else 1.0)
    yp_pup = a_p_up[mp_plot]
    yp_svup = a_sv_up[mp_plot]

    ax_a.plot(xp, yp_z, color="0.12", lw=1.25, label=r"$-a_{Z,\mathrm{up}}$ (total)")
    if np.any(np.isfinite(yp_pup)):
        ax_a.plot(xp, yp_pup, color=col_p, lw=1.25, ls="--", label=r"$a^{P\uparrow}$ (upgoing P)")
    if np.any(np.isfinite(yp_svup)):
        ax_a.plot(xp, yp_svup, color=col_sv_up, lw=1.15, ls=":", label=r"$a^{SV\uparrow}$ (upgoing $Ps$/SV)")
    ax_a2.plot(xp, yp_w, color=col_rot, lw=1.15, alpha=0.88)

    finite_a = np.concatenate([arr_i[np.isfinite(arr_i)] for arr_i in (yp_z, yp_w, yp_pup) if np.any(np.isfinite(arr_i))])
    amax_a = max(float(np.max(np.abs(finite_a))), 1e-9) * 1.10 if len(finite_a) > 0 else 1.0
    ax_a.set_ylim(-amax_a, amax_a)
    ax_a2.set_ylim(-amax_a, amax_a)
    ax_a.axvspan(shift_s, shift_s + p_win_s, color=col_p, alpha=0.14, zorder=0)
    ax_a.axvline(shift_s, color=col_p, lw=1.3, ls="--")
    ax_a.text(shift_s + 1.2, 0.90, "P", transform=ax_a.get_xaxis_transform(), color=col_p, fontsize=11, fontweight="bold")
    if "PP" in phase_times and np.isfinite(phase_times["PP"]):
        x_pp = (phase_times["PP"] + shift_s) - p_arr
        if p_window[0] <= x_pp <= p_window[1]:
            ax_a.axvline(x_pp, color=col_p_alt, lw=1.2, ls=":")
            ax_a.text(x_pp + 1.2, 0.90, "PP", transform=ax_a.get_xaxis_transform(), color=col_p_alt, fontsize=10.5, fontweight="bold")
    ax_a.text(
        0.98,
        0.04,
        rf"$\times v_{{\mathrm{{app}}}}^P = {v_app_p_disp:.2f}$ km/s  (CC$_0$={p_res['cc']:.2f})",
        transform=ax_a.transAxes,
        color=col_rot,
        fontsize=10,
        ha="right",
    )
    ax_a.set_title(r"P-wave 6-DoF traction match & upgoing $(P\uparrow, SV\uparrow)$ separation", fontsize=12)
    ax_a.set_ylabel(f"Acceleration ({tra_unit})", fontsize=11.5)
    ax_a2.set_ylabel(rf"$v_{{\mathrm{{app}}}}^P \cdot \dot{{\omega}}_T$ ({tra_unit} eq.)", color=col_rot, fontsize=11)
    ax_a2.tick_params(axis="y", colors=col_rot)
    ax_a.set_xlabel(f"Time w.r.t. {ref_model} P arrival (s)", fontsize=11)
    ax_a.legend(loc="lower left", fontsize=9)
    ax_a.grid(True, alpha=0.3, ls="--")

    # (b) S-wave 6-DoF traction match
    ax_b = axes[0, 1]
    ax_b2 = ax_b.twinx()
    xs = t[ms_plot] - s_arr
    ys_z = az_down[ms_plot]
    ys_w = wt[ms_plot] * (v_app_s_disp if np.isfinite(v_app_s_disp) else 1.0)
    ax_b.plot(xs, ys_z, color="0.12", lw=1.25, label=r"$-a_{Z,\mathrm{up}}$")
    ax_b2.plot(xs, ys_w, color=col_rot, lw=1.15, alpha=0.88)
    finite_b = np.concatenate([arr_i[np.isfinite(arr_i)] for arr_i in (ys_z, ys_w) if np.any(np.isfinite(arr_i))])
    amax_b = max(float(np.max(np.abs(finite_b))), 1e-9) * 1.10 if len(finite_b) > 0 else 1.0
    ax_b.set_ylim(-amax_b, amax_b)
    ax_b2.set_ylim(-amax_b, amax_b)
    ax_b.axvspan(shift_s, shift_s + s_win_s, color=col_s, alpha=0.16, zorder=0)
    ax_b.axvline(shift_s, color=col_s, lw=1.3, ls="--")
    ax_b.text(shift_s + 1.2, 0.90, "S", transform=ax_b.get_xaxis_transform(), color=col_s, fontsize=11, fontweight="bold")
    ax_b.text(
        0.98,
        0.04,
        rf"$\times v_{{\mathrm{{app}}}}^S = {v_app_s_disp:.2f}$ km/s  (CC$_0$={s_res['cc']:.2f})",
        transform=ax_b.transAxes,
        color=col_rot,
        fontsize=10,
        ha="right",
    )
    ax_b.set_title(r"S-wave 6-DoF traction match: $-a_{Z,\mathrm{up}}$ vs $\dot{\omega}_T$", fontsize=12)
    ax_b.set_ylabel(rf"$-a_{{Z,\mathrm{{up}}}}$ ({tra_unit})", fontsize=11.5)
    ax_b2.set_ylabel(rf"$v_{{\mathrm{{app}}}}^S \cdot \dot{{\omega}}_T$ ({tra_unit} eq.)", color=col_rot, fontsize=11)
    ax_b2.tick_params(axis="y", colors=col_rot)
    ax_b.set_xlabel(f"Time w.r.t. {ref_model} S arrival (s)", fontsize=11)
    ax_b.legend(loc="lower left", fontsize=9.5)
    ax_b.grid(True, alpha=0.3, ls="--")

    # (c) P-wave polarization vs 6-DoF refracted incidence angle
    ax_c = axes[1, 0]
    xp_inc, yp_inc = az_up[mp], ar[mp]
    if len(xp_inc) >= 2:
        xl_c = np.linspace(float(np.min(xp_inc)), float(np.max(xp_inc)), 100)
        slope_p = p_res["polarization_slope"]
        sgn_c = np.sign(slope_p) if (np.isfinite(slope_p) and slope_p != 0.0) else 1.0
        ax_c.scatter(
            xp_inc,
            yp_inc,
            s=18,
            color=col_p,
            alpha=0.58,
            label=rf"Direct-P $(a_{{Z,\mathrm{{up}}}}, a_R)$ ($L_P={p_res['rectilinearity']:.2f}$)",
        )
        if np.isfinite(slope_p):
            ax_c.plot(
                xl_c,
                slope_p * xl_c,
                color=col_p,
                lw=2.2,
                label=rf"3-C apparent $\bar{{\theta}}_P = 2\theta_{{PS}} = {p_res['apparent_polarization_deg']:.1f}^\circ$",
            )
        if np.isfinite(p_res["theta_p_deg"]):
            ax_c.plot(
                xl_c,
                sgn_c * np.tan(np.deg2rad(p_res["theta_p_deg"])) * xl_c,
                color=col_p_alt,
                lw=2.2,
                ls="--",
                label=rf"6-DoF true $\theta_P = {p_res['theta_p_deg']:.1f}^\circ$ ($\kappa={params['vp_vs_ratio']:.2f}$)",
            )
        yc_span = float(np.max(yp_inc) - np.min(yp_inc))
        yc_pad = 0.14 * yc_span if yc_span > 0.0 else 1.0
        ax_c.set_ylim(float(np.min(yp_inc)) - yc_pad, float(np.max(yp_inc)) + yc_pad)

    model_inc_p = p_res.get("model_incident_angle_deg", np.nan)
    tripl_range = p_res.get("model_incident_angle_range_deg")
    if tripl_range is not None and len(tripl_range) == 2 and np.all(np.isfinite(tripl_range)) and abs(tripl_range[1] - tripl_range[0]) > 0.05:
        model_p_line = rf"{ref_model} $\theta_P = {tripl_range[0]:.1f}^\circ$–${tripl_range[1]:.1f}^\circ$ (first: ${model_inc_p:.1f}^\circ$)" + "\n"
    elif np.isfinite(model_inc_p):
        model_p_line = rf"{ref_model} $\theta_P = {model_inc_p:.1f}^\circ$" + "\n"
    else:
        model_p_line = ""
    ax_c.text(
        0.08,
        0.96,
        model_p_line
        + rf"6-DoF $v_s^{{\mathrm{{eff}}}} = {vs_eff_disp:.2f}$ km/s" + "\n"
        + rf"$|a_Z^{{SV\downarrow}}|/|a_Z| = {100.0 * p_res['sv_down_vertical_fraction']:.1f}\%$",
        transform=ax_c.transAxes,
        va="top",
        ha="left",
        fontsize=9.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="0.72", alpha=0.90),
    )
    ax_c.set_title(r"P-wave polarization ($\bar{\theta}_P = 2\theta_{PS}$) vs 6-DoF incidence $\theta_P$", fontsize=12)
    ax_c.set_xlabel(rf"$a_{{Z,\mathrm{{up}}}}$ ({tra_unit})", fontsize=11.5)
    ax_c.set_ylabel(rf"$a_R$ ({tra_unit})", fontsize=11.5)
    ax_c.legend(loc="lower right", fontsize=9)
    ax_c.grid(True, alpha=0.3)

    # (d) S-wave particle motion & post-critical SV ellipticity check
    ax_d = axes[1, 1]
    xs_inc, ys_inc = ar[ms], az_down[ms]
    if len(xs_inc) >= 2:
        xl_d = np.linspace(float(np.min(xs_inc)), float(np.max(xs_inc)), 100)
        slope_s = s_res["pca_slope"]
        sgn_d = np.sign(slope_s) if (np.isfinite(slope_s) and slope_s != 0.0) else 1.0
        ax_d.scatter(
            xs_inc,
            ys_inc,
            s=18,
            color=col_s,
            alpha=0.58,
            label=rf"Direct-S $(a_R, -a_{{Z,\mathrm{{up}}}})$ ($L_S={s_res['rectilinearity']:.2f}$)",
        )
        if np.isfinite(slope_s):
            ax_d.plot(
                xl_d,
                slope_s * xl_d,
                color=col_s,
                lw=2.0,
                ls=":",
                label=rf"Linear 3-C PCA = ${s_res['pca_angle_deg']:.1f}^\circ$",
            )
        if np.isfinite(s_res["theta_s_deg"]):
            ax_d.plot(
                xl_d,
                sgn_d * np.tan(np.deg2rad(s_res["theta_s_deg"])) * xl_d,
                color=col_rot,
                lw=2.1,
                ls="--",
                label=rf"6-DoF $\theta_S = \arcsin(p_S v_s^{{\mathrm{{crust}}}}) = {s_res['theta_s_deg']:.1f}^\circ$ ($v_s^{{\mathrm{{crust}}}}={vs_crust_disp:.2f}$ km/s)",
            )
        yd_span = float(np.max(ys_inc) - np.min(ys_inc))
        yd_pad = 0.15 * yd_span if yd_span > 0.0 else 1.0
        ax_d.set_ylim(float(np.min(ys_inc)) - yd_pad, float(np.max(ys_inc)) + yd_pad)

    crit_txt = r"Post-critical ($\theta_S > \theta_c$: elliptical)" if s_res["is_postcritical"] else r"Sub-critical ($\theta_S \leq \theta_c$)"
    model_inc_s = s_res.get("model_incident_angle_deg", np.nan)
    s_model_str = rf"{ref_model} $\theta_S = {model_inc_s:.1f}^\circ$ | " if np.isfinite(model_inc_s) else ""
    ax_d.text(
        0.08,
        0.96,
        s_model_str + rf"$\theta_c = {s_res['critical_angle_deg']:.1f}^\circ$" + "\n" + crit_txt,
        transform=ax_d.transAxes,
        va="top",
        ha="left",
        fontsize=9.3,
        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="0.72", alpha=0.90),
    )
    ax_d.set_title("S-wave particle motion & post-critical SV ellipticity check", fontsize=12)
    ax_d.set_xlabel(rf"$a_R$ ({tra_unit})", fontsize=11.5)
    ax_d.set_ylabel(rf"$-a_{{Z,\mathrm{{up}}}}$ ({tra_unit})", fontsize=11.5)
    ax_d.legend(loc="lower right", fontsize=9)
    ax_d.grid(True, alpha=0.3)

    # (e) 6-DoF P-wave apparent horizontal velocity
    ax_e = axes[2, 0]
    wt_p, az_p = wt[mp], az_down[mp]
    if len(wt_p) >= 2:
        xl_e = np.linspace(float(np.min(wt_p)), float(np.max(wt_p)), 100)
        ax_e.scatter(wt_p, az_p, s=18, color=col_p, alpha=0.58)
        if np.isfinite(v_app_p_disp):
            p_skm = p_res["slowness"] * 1e3
            ax_e.plot(
                xl_e,
                v_app_p_disp * xl_e,
                color=col_p,
                lw=2.2,
                label=rf"Observed $v_{{\mathrm{{app}}}}^P = 1/p_P = {v_app_p_disp:.2f}$ km/s ($p_P={p_skm:.4f}$ s/km)",
            )
        model_vp_app = p_res.get("model_apparent_velocity", np.nan) * vel_unit_scale
        if np.isfinite(model_vp_app):
            ax_e.plot(
                xl_e,
                model_vp_app * xl_e,
                color="0.25",
                lw=1.9,
                ls="--",
                label=rf"{ref_model} $1/p_P = {model_vp_app:.2f}$ km/s",
            )
        if np.isfinite(vs_eff_disp):
            ax_e.plot(
                xl_e,
                vs_eff_disp * xl_e,
                color=col_p_alt,
                lw=1.9,
                ls="-.",
                label=rf"Effective $v_s^{{\mathrm{{eff}}}} = v_{{\mathrm{{app}}}}^P \sin(\bar{{\theta}}_P/2) = {vs_eff_disp:.2f}$ km/s",
            )
    ax_e.set_title(r"6-DoF P-wave apparent horizontal velocity ($-a_{Z,\mathrm{up}} / \dot{\omega}_T = v_{\mathrm{app}}^P$)", fontsize=12)
    ax_e.set_xlabel(rf"$\dot{{\omega}}_T$ ({rot_unit})", fontsize=11.5)
    ax_e.set_ylabel(rf"$-a_{{Z,\mathrm{{up}}}}$ ({tra_unit})", fontsize=11.5)
    ax_e.legend(loc="lower right", fontsize=9)
    ax_e.grid(True, alpha=0.3)

    # (f) 6-DoF S-wave apparent horizontal velocity
    ax_f = axes[2, 1]
    wt_s, az_s = wt[ms], az_down[ms]
    if len(wt_s) >= 2:
        xl_f = np.linspace(float(np.min(wt_s)), float(np.max(wt_s)), 100)
        ax_f.scatter(wt_s, az_s, s=18, color=col_s, alpha=0.58)
        if np.isfinite(v_app_s_disp):
            ps_skm = s_res["slowness"] * 1e3
            ax_f.plot(
                xl_f,
                v_app_s_disp * xl_f,
                color=col_s,
                lw=2.2,
                label=rf"Observed $v_{{\mathrm{{app}}}}^S = 1/p_S = {v_app_s_disp:.2f}$ km/s ($p_S={ps_skm:.4f}$ s/km)",
            )
        model_vs_app = s_res.get("model_apparent_velocity", np.nan) * vel_unit_scale
        if np.isfinite(model_vs_app):
            ax_f.plot(
                xl_f,
                model_vs_app * xl_f,
                color="0.25",
                lw=1.9,
                ls="--",
                label=rf"{ref_model} $1/p_S = {model_vs_app:.2f}$ km/s",
            )
        vs_proj_disp = s_res.get("vs_from_model_inc", np.nan) * vel_unit_scale
        if np.isfinite(vs_proj_disp) and np.isfinite(model_inc_s):
            ax_f.plot(
                xl_f,
                vs_proj_disp * xl_f,
                color=col_rot,
                lw=1.9,
                ls="-.",
                label=rf"$v_s = v_{{\mathrm{{app}}}}^S \sin(\theta_S^{{\mathrm{{{ref_model}}}}}={model_inc_s:.0f}^\circ) = {vs_proj_disp:.2f}$ km/s",
            )
    ax_f.set_title(r"6-DoF S-wave apparent horizontal velocity ($-a_{Z,\mathrm{up}} / \dot{\omega}_T = v_{\mathrm{app}}^S$)", fontsize=12)
    ax_f.set_xlabel(rf"$\dot{{\omega}}_T$ ({rot_unit})", fontsize=11.5)
    ax_f.set_ylabel(rf"$-a_{{Z,\mathrm{{up}}}}$ ({tra_unit})", fontsize=11.5)
    ax_f.legend(loc="lower right", fontsize=9)
    ax_f.grid(True, alpha=0.3)

    for idx, (r, c) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1)]):
        axes[r, c].text(
            0.02,
            0.96,
            f"({chr(97 + idx)})",
            transform=axes[r, c].transAxes,
            va="top",
            ha="left",
            fontsize=13,
            fontweight="bold",
        )

    if title is None:
        baz_val = params.get("baz", np.nan)
        dist_km = params.get("distance_km", np.nan)
        meta_parts = [f"BAz: {baz_val:.1f}°" if np.isfinite(baz_val) else None]
        if dist_km is not None and np.isfinite(dist_km):
            meta_parts.append(f"Distance: {dist_km:.0f} km")
        meta_str = ", ".join(p for p in meta_parts if p)
        title = (
            f"6-DoF Body-Wave Slowness, Incidence & Wavefield Separation ({meta_str})"
            if meta_str
            else "6-DoF Body-Wave Slowness, Incidence & Wavefield Separation"
        )

    fig.suptitle(title, y=0.995, fontsize=14)
    fig.tight_layout()
    return fig
