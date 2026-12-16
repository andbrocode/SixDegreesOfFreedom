"""
Functions for plotting horizontal translational waveforms and residuals before
and after dynamic gravitational tilt correction.
"""

from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.figure import Figure
from obspy import Stream, UTCDateTime


def _compute_tilt_corrected_stream(
    st_in: Stream,
    g: float = 9.81,
    data_type: str = "acceleration",
) -> Stream:
    """Return a tilt-corrected copy of a 6-component Stream without mutating ``st_in``."""
    st_out = st_in.copy()
    je_sel = st_out.select(channel="*JE")
    jn_sel = st_out.select(channel="*JN")
    hn_sel = st_out.select(channel="*HN")
    he_sel = st_out.select(channel="*HE")
    if not (je_sel and jn_sel and hn_sel and he_sel):
        raise ValueError(
            "Stream must contain horizontal translation (*HN, *HE) and rotation (*JN, *JE) channels."
        )

    tr_je = je_sel[0].copy()
    tr_jn = jn_sel[0].copy()
    if data_type.lower() == "acceleration":
        tr_je = tr_je.integrate()
        tr_jn = tr_jn.integrate()

    n_n = min(len(hn_sel[0].data), len(tr_je.data))
    n_e = min(len(he_sel[0].data), len(tr_jn.data))
    hn_sel[0].data[:n_n] = hn_sel[0].data[:n_n] - g * tr_je.data[:n_n]
    he_sel[0].data[:n_e] = he_sel[0].data[:n_e] + g * tr_jn.data[:n_e]
    return st_out


def _build_cut_mask(
    trace,
    cut_windows: Optional[Sequence[Tuple[Union[str, UTCDateTime], Union[str, UTCDateTime]]]],
) -> Optional[np.ndarray]:
    if not cut_windows:
        return None
    mask = np.zeros(len(trace.data), dtype=bool)
    t0 = trace.stats.starttime
    dt = float(trace.stats.delta)
    for w_beg, w_end in cut_windows:
        tb = UTCDateTime(w_beg)
        te = UTCDateTime(w_end)
        i0 = int(np.ceil((tb - t0) / dt))
        i1 = int(np.floor((te - t0) / dt))
        mask[max(0, i0) : min(len(mask), i1 + 1)] = True
    return mask


def _trace_tilt_stats(
    before_tr,
    after_tr,
    cut_mask: Optional[np.ndarray] = None,
    scale: float = 1e6,
) -> Dict[str, float]:
    n = min(len(before_tr.data), len(after_tr.data))
    b = np.asarray(before_tr.data[:n], dtype=float)
    a = np.asarray(after_tr.data[:n], dtype=float)
    if cut_mask is not None and len(cut_mask) >= n:
        valid = ~cut_mask[:n]
        if np.any(valid):
            b = b[valid]
            a = a[valid]
    rms_b = float(np.sqrt(np.mean(b ** 2)) * scale)
    rms_a = float(np.sqrt(np.mean(a ** 2)) * scale)
    var_b = float(np.var(b))
    var_a = float(np.var(a))
    var_red = float(100.0 * (var_b - var_a) / var_b) if var_b > 0.0 else np.nan
    return {
        "rms_before": rms_b,
        "rms_after": rms_a,
        "var_reduction_pct": var_red,
    }


def plot_tilt_correction(
    sd_object: Optional["sixdegrees"] = None,
    st_before: Optional[Stream] = None,
    st_after: Optional[Stream] = None,
    g: float = 9.81,
    data_type: str = "acceleration",
    unitscale: str = "nano",
    time_unit: str = "min",
    t1: Optional[Union[str, UTCDateTime]] = None,
    t2: Optional[Union[str, UTCDateTime]] = None,
    cut_windows: Optional[Sequence[Tuple[Union[str, UTCDateTime], Union[str, UTCDateTime]]]] = None,
    apply_correction: bool = False,
    title: Optional[str] = None,
    figsize: Tuple[float, float] = (10.0, 6.5),
) -> Figure:
    """
    Plot horizontal translational components (North and East) before and after
    dynamic gravitational tilt correction, together with the removed tilt
    residual traces (``Delta = before - after``), RMS values, and percentage
    variance reduction.

    Calling patterns
    ----------------
    1. After calling ``sd.correct_tilt()``::

           sd.correct_tilt()
           fig = plot_tilt_correction(sd_object=sd)

    2. Directly on an uncorrected ``sixdegrees`` instance (computes tilt
       correction automatically; set ``apply_correction=True`` to also update
       ``sd.st`` in place)::

           fig = plot_tilt_correction(sd_object=sd, apply_correction=True)

    3. Explicit ``Stream`` pair::

           fig = plot_tilt_correction(st_before=st_raw, st_after=st_corr)

    Parameters
    ----------
    sd_object : sixdegrees, optional
        ``sixdegrees`` instance providing streams and event/filter metadata.
    st_before, st_after : obspy.Stream, optional
        Explicit horizontal streams before and after tilt correction.
    g : float, optional
        Gravitational acceleration in ``m/s^2`` (default: 9.81).
    data_type : {'acceleration', 'velocity'}, optional
        Translational kinematic type (default: ``'acceleration'``).
    unitscale : {'nano', 'micro'}, optional
        Display scale: ``'nano'`` (default) plots acceleration in ``um/s^2``
        (or velocity in ``um/s``); ``'micro'`` plots ``mm/s^2`` (or ``mm/s``).
    time_unit : {'min', 'sec'}, optional
        Horizontal time-axis unit (default: ``'min'``).
    t1, t2 : str or UTCDateTime, optional
        Optional start and end times to slice the plotted window.
    cut_windows : sequence of (tbeg, tend), optional
        Optional glitch/cut time intervals excluded from RMS and variance
        reduction metrics.
    apply_correction : bool, optional
        When ``sd_object`` has not yet been tilt-corrected and ``st_after`` is
        not supplied, apply ``sd_object.correct_tilt(g=g, data_type=data_type)``
        in place if True (default: False).
    title : str, optional
        Custom plot title. Generated automatically from ``sd_object`` metadata
        when omitted.
    figsize : tuple of (float, float), optional
        Figure size in inches (default: ``(10.0, 6.5)``).

    Returns
    -------
    matplotlib.figure.Figure
    """
    if st_before is not None and st_after is not None:
        sb = st_before.copy()
        sa = st_after.copy()
    elif sd_object is not None:
        stored_before = getattr(sd_object, "st_before_tilt", None)
        if st_before is not None:
            sb = st_before.copy()
            sa = sd_object.st.copy() if st_after is None else st_after.copy()
        elif stored_before is not None and st_after is None:
            sb = stored_before.copy()
            sa = sd_object.st.copy()
        else:
            sb = sd_object.st.copy()
            if apply_correction:
                sd_object.correct_tilt(g=g, raw=False, data_type=data_type)
                sa = sd_object.st.copy()
            else:
                sa = _compute_tilt_corrected_stream(sb, g=g, data_type=data_type)
    else:
        raise ValueError("Provide either 'sd_object' or both 'st_before' and 'st_after'.")

    if t1 is not None or t2 is not None:
        t_start = UTCDateTime(t1) if t1 is not None else sb[0].stats.starttime
        t_end = UTCDateTime(t2) if t2 is not None else sb[0].stats.endtime
        sb = sb.slice(starttime=t_start, endtime=t_end).copy()
        sa = sa.slice(starttime=t_start, endtime=t_end).copy()

    if data_type.lower() == "velocity":
        comp_sym = "v"
        if unitscale == "nano":
            scale, unit_label, diff_unit = 1e6, r"$\mu$m/s", r"($\mu$m s$^{-1}$)"
        elif unitscale == "micro":
            scale, unit_label, diff_unit = 1e3, "mm/s", r"(mm s$^{-1}$)"
        else:
            raise ValueError(f"Invalid unitscale: {unitscale!r}. Use 'nano' or 'micro'.")
    else:
        comp_sym = "a"
        if unitscale == "nano":
            scale, unit_label, diff_unit = 1e6, r"$\mu$m/s$^{2}$", r"($\mu$m s$^{-2}$)"
        elif unitscale == "micro":
            scale, unit_label, diff_unit = 1e3, r"mm/s$^{2}$", r"(mm s$^{-2}$)"
        else:
            raise ValueError(f"Invalid unitscale: {unitscale!r}. Use 'nano' or 'micro'.")

    if time_unit.lower().startswith("min"):
        t_div, t_label_unit = 60.0, "min"
    elif time_unit.lower().startswith("s"):
        t_div, t_label_unit = 1.0, "s"
    else:
        raise ValueError(f"Invalid time_unit: {time_unit!r}. Use 'min' or 'sec'.")

    components: List[Tuple[str, str]] = [
        ("HN", rf"${comp_sym}_N$"),
        ("HE", rf"${comp_sym}_E$"),
    ]

    hn_ref = sa.select(channel="*HN")
    if not hn_ref or not sa.select(channel="*HE"):
        raise ValueError("Horizontal translation channels (*HN, *HE) not found in stream.")

    ref_time = hn_ref[0].stats.starttime
    cut_mask = _build_cut_mask(hn_ref[0], cut_windows)

    if title is None:
        title_parts: List[str] = []
        sta_name = hn_ref[0].stats.station
        date_str = str(ref_time)[:10]
        if sta_name:
            title_parts.append(f"{sta_name} event {date_str}")
        else:
            title_parts.append(f"Event {date_str}")

        if sd_object is not None:
            ev = getattr(sd_object, "event_info", None) or {}
            cfg = getattr(sd_object, "config", None) or {}
            mag = ev.get("magnitude", cfg.get("magnitude", np.nan))
            baz = ev.get("backazimuth", getattr(sd_object, "baz_theo", np.nan))
            dist = ev.get("distance_km", np.nan)
            fmin = getattr(sd_object, "fmin", cfg.get("fmin", None))
            fmax = getattr(sd_object, "fmax", cfg.get("fmax", None))

            if mag is not None and np.isfinite(mag):
                title_parts.append(f"M {float(mag):.1f}")
            if baz is not None and np.isfinite(baz):
                title_parts.append(f"BAz {float(baz):.0f}°")
            if dist is not None and np.isfinite(dist):
                title_parts.append(f"Δ = {float(dist):.0f} km")
            if fmin is not None and fmax is not None:
                title_parts.append(f"{float(fmin):.2f}–{float(fmax):.2f} Hz")

        fig_title = " | ".join(title_parts)
    else:
        fig_title = title

    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(4, 1, figure=fig, height_ratios=[3, 1, 3, 1], hspace=0.08)

    colors = {
        "before": "black",
        "after": "tab:green",
        "diff": "gray",
    }

    last_diff_ax = None
    for idx, (ch_suffix, label) in enumerate(components):
        tr_b = sb.select(channel=f"*{ch_suffix}")[0]
        tr_a = sa.select(channel=f"*{ch_suffix}")[0]
        n = min(len(tr_b.data), len(tr_a.data))
        t_rel = tr_b.times(reftime=ref_time)[:n] / t_div
        y_b = np.asarray(tr_b.data[:n], dtype=float) * scale
        y_a = np.asarray(tr_a.data[:n], dtype=float) * scale
        y_d = y_b - y_a
        s = _trace_tilt_stats(tr_b, tr_a, cut_mask=cut_mask, scale=scale)

        ax_main = fig.add_subplot(gs[2 * idx])
        ax_diff = fig.add_subplot(gs[2 * idx + 1], sharex=ax_main)
        last_diff_ax = ax_diff

        ax_main.plot(t_rel, y_b, color=colors["before"], lw=1.3, label="before tilt correction")
        ax_main.plot(t_rel, y_a, color=colors["after"], lw=1.1, ls="--", label="after tilt correction")
        if len(t_rel) > 0:
            ax_main.set_xlim(float(t_rel[0]), float(t_rel[-1]))
        ax_main.set_ylabel(f"{label}\n({unit_label})")
        ax_main.grid(True, alpha=0.25, lw=0.5)
        plt.setp(ax_main.get_xticklabels(), visible=False)

        metric_text = (
            f"RMS$_{{before}}$ = {s['rms_before']:.3f} {unit_label}\n"
            f"RMS$_{{after}}$ = {s['rms_after']:.3f} {unit_label}\n"
            f"Var. reduction = {s['var_reduction_pct']:.2f}%"
        )
        ax_main.text(
            0.985,
            0.95,
            metric_text,
            transform=ax_main.transAxes,
            va="top",
            ha="right",
            fontsize=9.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="0.8", alpha=0.9),
        )

        if idx == 0:
            ax_main.legend(loc="upper left", fontsize=10)
            ax_main.set_title(fig_title, fontsize=12, pad=10)

        ax_diff.plot(t_rel, y_d, color=colors["diff"], lw=1.0)
        ax_diff.fill_between(t_rel, 0.0, y_d, color=colors["diff"], alpha=0.25)
        ax_diff.set_ylabel(f"Δ{label}\n{diff_unit}", fontsize=10)
        ax_diff.grid(True, alpha=0.25, lw=0.5, ls="--")

        if idx < len(components) - 1:
            plt.setp(ax_diff.get_xticklabels(), visible=False)

    if last_diff_ax is not None:
        ref_utc_str = str(ref_time)[:19].replace("T", " ")
        last_diff_ax.set_xlabel(f"Time ({t_label_unit}) since {ref_utc_str} UTC")

    fig.align_ylabels()
    fig.subplots_adjust(left=0.11, right=0.97, top=0.93, bottom=0.09)
    return fig
