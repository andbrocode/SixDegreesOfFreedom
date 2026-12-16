"""
Free-surface 6-DoF body-wave analysis utilities.

Implements single-station point-measurement body-wave Horizontal Slowness
retrieval, P-wave polarization and refracted incidence-angle estimation,
post-critical SV ellipticity diagnostics, SH trial-backazimuth trade-off
evaluation, and free-surface upgoing (P, SV, SH) wavefield decomposition.

Coordinate and unit conventions
-------------------------------
All functions assume a right-handed local coordinate system ``(R, T, Z_up)``
matching ObsPy's ``rotate_ne_rt`` convention:
- ``+R`` : radial away from the source (propagation direction)
- ``+T`` : transverse, 90 degrees clockwise from ``+R`` looking down
           (``R x Z_up = +T``)
- ``+Z_up`` : vertically upward

All kinematic quantities use SI units unless noted otherwise:
- Translational acceleration : ``m/s^2``
- Rotation rate : ``rad/s``
- Horizontal slowness (ray parameter ``p``) : ``s/m``
- Phase / apparent / body-wave velocities : ``m/s``
- Angles : degrees

References
----------
- Aki, K., & Richards, P. G. (2002). Quantitative Seismology (2nd ed.), Ch. 5.
- Kennett, B. L. N. (1991). The removal of free surface interactions from
  three-component seismograms. Geophysical Journal International, 104(1), 153-163.
- Schmelzbach, C., Donner, S., Igel, H., Sollberger, D., Taufiqurrahman, T.,
  Bernauer, F., et al. (2018). Advances in 6C seismology: Applications of
  combined translational and rotational motion measurements in global and
  exploration seismology. Geophysics, 83(3), WC53-WC69.
- Sollberger, D., Greenhalgh, S. A., Schmelzbach, C., Van Renterghem, C., &
  Robertsson, J. O. A. (2018). 6-C polarization analysis using point measurements
  of translational and rotational ground-motion: theory and applications.
  Geophysical Journal International, 213(1), 77-97.
- Van Renterghem, C., Schmelzbach, C., Sollberger, D., & Robertsson, J. O. A.
  (2018). Free-surface P- and S-wave separation of four-component seismic data.
  Geophysics, 83(6), V331-V344.
"""

from typing import Dict, Optional, Tuple
import numpy as np
from obspy.signal.rotate import rotate_ne_rt

from .regression import regression as _run_regression


def _standardized_tls(
    x: np.ndarray,
    y: np.ndarray,
    zero_intercept: bool = False,
) -> Tuple[float, float]:
    """
    Scale-invariant 2-D Total Least Squares (Reduced Major Axis / standardized SVD).

    Standardizing ``x`` and ``y`` before SVD makes the orthogonal-regression
    slope strictly unit-invariant across ``rad/s`` (~1e-9) and ``m/s^2`` (~1e-6).
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) < 2:
        raise ValueError("At least 2 finite samples are required for TLS regression.")

    if zero_intercept:
        sx = float(np.sqrt(np.mean(x ** 2)))
        sy = float(np.sqrt(np.mean(y ** 2)))
        if sx <= 0.0 or sy <= 0.0:
            raise np.linalg.LinAlgError("Zero-energy trace in standardized TLS.")
        _, _, vt = np.linalg.svd(np.column_stack((x / sx, y / sy)), full_matrices=False)
        if abs(vt[0, 0]) < 1e-15:
            raise np.linalg.LinAlgError("Vertical slope in standardized TLS.")
        slope = float((vt[0, 1] / vt[0, 0]) * (sy / sx))
        return slope, 0.0

    xm = float(np.mean(x))
    ym = float(np.mean(y))
    x0 = x - xm
    y0 = y - ym
    sx = float(np.std(x0))
    sy = float(np.std(y0))
    if sx <= 0.0 or sy <= 0.0:
        raise np.linalg.LinAlgError("Zero-variance trace in standardized TLS.")
    _, _, vt = np.linalg.svd(np.column_stack((x0 / sx, y0 / sy)), full_matrices=False)
    if abs(vt[0, 0]) < 1e-15:
        raise np.linalg.LinAlgError("Vertical slope in standardized TLS.")
    slope = float((vt[0, 1] / vt[0, 0]) * (sy / sx))
    intercept = float(ym - slope * xm)
    return slope, intercept


def estimate_horizontal_slowness(
    omega_dot: np.ndarray,
    acc: np.ndarray,
    wave_system: str = "psv",
    acc_is_upward: bool = True,
    method: str = "tls",
    zero_intercept: bool = False,
) -> Dict[str, float]:
    """
    Estimate horizontal slowness ``p`` and apparent horizontal velocity ``v_app = 1/p``
    from co-located rotation-rate and translational-acceleration waveforms.

    Free-surface scaling laws:
    - P-SV system (``wave_system='psv'``):
      ``omega_dot_T(t) = -p * a_{Z,up}(t) = +p * a_{Z,down}(t)``
      so ``a_{Z,down} / omega_dot_T = 1 / p = v_app``.
    - SH system (``wave_system='sh'``):
      ``|omega_dot_Z(t) / a_T(t)| = p / 2``
      so ``|a_T / omega_dot_Z| = 2 / p = 2 * v_app``.

    Parameters
    ----------
    omega_dot : np.ndarray
        Transverse rotation rate ``omega_dot_T`` (for ``'psv'``) or vertical
        rotation rate ``omega_dot_Z`` (for ``'sh'``), in ``rad/s``.
    acc : np.ndarray
        Vertical acceleration ``a_Z`` (for ``'psv'``) or transverse acceleration
        ``a_T`` (for ``'sh'``), in ``m/s^2``.
    wave_system : {'psv', 'sh'}, optional
        Wave system governing the free-surface scaling factor (default: ``'psv'``).
    acc_is_upward : bool, optional
        For ``wave_system='psv'``, True (default) indicates ``acc`` is upward
        ``a_{Z,up}`` (so ``-acc`` is in phase with ``omega_dot_T``). Set False if
        ``acc`` was already inverted to downward ``a_{Z,down} = -a_{Z,up}``.
    method : {'tls', 'odr', 'ransac', 'theilsen', 'ols'}, optional
        Regression estimator. ``'tls'`` (default) uses scale-invariant
        standardized SVD total least squares; the other choices delegate to
        :func:`sixdegrees.utils.regression.regression`.
    zero_intercept : bool, optional
        Constrain regression line through the origin if True (default: False).

    Returns
    -------
    Dict[str, float]
        Dictionary with keys ``'slowness'`` (``s/m``), ``'apparent_velocity'``
        (``m/s``), ``'cc'`` (zero-lag Pearson correlation), ``'r_squared'``,
        ``'slope'``, ``'intercept'``, and ``'method'``.
    """
    ws = wave_system.lower()
    if ws not in ("psv", "sh"):
        raise ValueError(f"wave_system must be 'psv' or 'sh', got {wave_system!r}")

    w = np.asarray(omega_dot, dtype=float).ravel()
    a = np.asarray(acc, dtype=float).ravel()
    if len(w) != len(a):
        raise ValueError("omega_dot and acc must have the same length.")

    valid = np.isfinite(w) & np.isfinite(a)
    w_clean = w[valid]
    a_clean = a[valid]
    if len(w_clean) < 3:
        return {
            "slowness": np.nan,
            "apparent_velocity": np.nan,
            "cc": np.nan,
            "r_squared": np.nan,
            "slope": np.nan,
            "intercept": np.nan,
            "method": method.lower(),
        }

    # Put target acceleration in phase with omega_dot for P-SV
    y_target = (-a_clean if acc_is_upward else a_clean) if ws == "psv" else a_clean

    if np.std(w_clean) <= 0.0 or np.std(y_target) <= 0.0:
        cc = np.nan
    else:
        cc = float(np.corrcoef(y_target, w_clean)[0, 1])

    m_name = method.lower()
    try:
        if m_name == "tls":
            slope, intercept = _standardized_tls(
                w_clean, y_target, zero_intercept=zero_intercept
            )
            r_sq = float(cc ** 2) if np.isfinite(cc) else np.nan
        else:
            reg = _run_regression(
                w_clean,
                y_target,
                method=m_name,
                zero_intercept=zero_intercept,
                normalize=False,
            )
            slope = float(reg["slope"])
            intercept = float(reg["intercept"])
            r_sq = float(reg["r_squared"])
    except Exception:
        return {
            "slowness": np.nan,
            "apparent_velocity": np.nan,
            "cc": cc,
            "r_squared": np.nan,
            "slope": np.nan,
            "intercept": np.nan,
            "method": m_name,
        }

    if not np.isfinite(slope) or abs(slope) <= 0.0:
        v_app = np.nan
        p_val = np.nan
    else:
        # For P-SV: |y_target / omega_dot_T| = v_app = 1 / p
        # For SH:   |a_T / omega_dot_Z|      = 2 * v_app = 2 / p
        v_app = abs(slope) if ws == "psv" else 0.5 * abs(slope)
        p_val = 1.0 / v_app if v_app > 0.0 else np.nan

    return {
        "slowness": float(p_val),
        "apparent_velocity": float(v_app),
        "cc": cc,
        "r_squared": r_sq,
        "slope": float(slope),
        "intercept": float(intercept),
        "method": m_name,
    }


def estimate_psv_polarization(x_comp: np.ndarray, y_comp: np.ndarray) -> Dict[str, float]:
    """
    Compute 2-D particle-motion principal axis and rectilinearity via SVD/PCA.

    Typical pairings:
    - P-wave apparent polarization ``bar_theta_P = 2 * theta_PS`` from vertical:
      pass ``x_comp = a_{Z,up}``, ``y_comp = a_R`` so ``tan(bar_theta_P) = |a_R / a_{Z,up}|``.
    - Sub-critical SV polarization angle from vertical:
      pass ``x_comp = a_R``, ``y_comp = -a_{Z,up}`` so ``tan(theta_S) = |a_Z / a_R|``.

    Returns
    -------
    Dict[str, float]
        ``'angle_deg'`` in ``[0, 90]``, ``'signed_angle_deg'`` in ``[-90, 90]``,
        ``'slope'`` (``dy / dx`` along first principal component), and
        ``'rectilinearity'`` ``L = 1 - (sigma_2 / sigma_1)^2`` in ``[0, 1]``.
    """
    x = np.asarray(x_comp, dtype=float).ravel()
    y = np.asarray(y_comp, dtype=float).ravel()
    valid = np.isfinite(x) & np.isfinite(y)
    x = x[valid]
    y = y[valid]
    if len(x) < 3:
        return {
            "angle_deg": np.nan,
            "signed_angle_deg": np.nan,
            "slope": np.nan,
            "rectilinearity": np.nan,
        }

    xc = np.column_stack((x - np.mean(x), y - np.mean(y)))
    _, svals, vt = np.linalg.svd(xc, full_matrices=False)
    if svals[0] <= 0.0:
        return {
            "angle_deg": np.nan,
            "signed_angle_deg": np.nan,
            "slope": np.nan,
            "rectilinearity": np.nan,
        }

    rect = float(1.0 - (svals[1] ** 2) / (svals[0] ** 2))
    if abs(vt[0, 0]) < 1e-15:
        slope = np.inf
        signed_deg = 90.0
    else:
        slope = float(vt[0, 1] / vt[0, 0])
        signed_deg = float(np.degrees(np.arctan(slope)))

    return {
        "angle_deg": abs(signed_deg),
        "signed_angle_deg": signed_deg,
        "slope": slope,
        "rectilinearity": rect,
    }


def retrieve_p_wave_properties(
    p_p: float,
    apparent_polarization_deg: float,
    vp_vs_ratio: float = 1.75,
    vp_local: Optional[float] = None,
) -> Dict[str, float]:
    """
    Combine 6-DoF P-wave horizontal slowness ``p_P`` with 3-C apparent P-wave
    polarization angle ``bar_theta_P = 2 * theta_PS`` (Wiechert, 1907; Aki &
    Richards, 2002; Sollberger et al., 2018) to retrieve near-surface velocities,
    converted downgoing SV fraction, and refracted P-wave incidence angle.

    Parameters
    ----------
    p_p : float
        Observed P-wave horizontal slowness in ``s/m`` (``> 0``).
    apparent_polarization_deg : float
        Apparent 3-C free-surface P polarization angle ``bar_theta_P`` in degrees
        from vertical (``arctan|a_R / a_{Z,up}|``).
    vp_vs_ratio : float, optional
        Local ``v_P / v_S`` ratio ``kappa`` used when ``vp_local`` is None
        (default: 1.75).
    vp_local : float, optional
        Explicit local compressional wave speed ``v_P`` in ``m/s``. If provided,
        overrides ``vp_vs_ratio * vs_eff`` when computing ``theta_P``.

    Returns
    -------
    Dict[str, float]
        Dictionary containing:
        - ``'theta_ps_deg'`` : mode-converted SV reflection angle ``bar_theta_P / 2``
        - ``'vs_eff'`` : wavelength-effective shear velocity ``sin(theta_PS) / p_P`` (``m/s``)
        - ``'vp_eff'`` : compressional velocity used for incidence projection (``m/s``)
        - ``'sv_down_vertical_fraction'`` : ``|a_Z^{SV_down}| / |a_Z| = 2 * sin^2(theta_PS)``
        - ``'theta_p_deg'`` : refracted P-wave incidence angle ``arcsin(p_P * vp_eff)`` (deg)
    """
    if not (np.isfinite(p_p) and p_p > 0.0 and np.isfinite(apparent_polarization_deg)):
        return {
            "theta_ps_deg": np.nan,
            "vs_eff": np.nan,
            "vp_eff": np.nan,
            "sv_down_vertical_fraction": np.nan,
            "theta_p_deg": np.nan,
        }

    theta_ps_deg = 0.5 * float(abs(apparent_polarization_deg))
    theta_ps_rad = np.deg2rad(theta_ps_deg)
    vs_eff = float(np.sin(theta_ps_rad) / p_p)
    vp_eff = float(vp_local) if (vp_local is not None and np.isfinite(vp_local)) else float(vp_vs_ratio * vs_eff)
    sv_down_frac = float(2.0 * (np.sin(theta_ps_rad) ** 2))

    arg = p_p * vp_eff
    theta_p_deg = float(np.degrees(np.arcsin(np.clip(arg, -1.0, 1.0))))

    return {
        "theta_ps_deg": theta_ps_deg,
        "vs_eff": vs_eff,
        "vp_eff": vp_eff,
        "sv_down_vertical_fraction": sv_down_frac,
        "theta_p_deg": theta_p_deg,
    }


def retrieve_s_wave_properties(
    p_s: float,
    vs_crust: float = 2850.0,
    vp_vs_ratio: float = 1.75,
    inc_s_model_deg: Optional[float] = None,
) -> Dict[str, object]:
    """
    Retrieve 6-DoF SV incidence angle and post-critical ellipticity diagnostics.

    Parameters
    ----------
    p_s : float
        Observed S-wave horizontal slowness in ``s/m`` (``> 0``).
    vs_crust : float, optional
        Upper-crustal shear-wave velocity in ``m/s`` used to project ``p_S`` into
        incidence angle ``theta_S = arcsin(p_S * vs_crust)`` (default: 2850.0 m/s).
    vp_vs_ratio : float, optional
        ``v_P / v_S`` ratio ``kappa`` defining the free-surface SV-to-P critical
        angle ``theta_c = arcsin(1 / kappa)`` (default: 1.75).
    inc_s_model_deg : float, optional
        Reference Earth-model S incidence angle (deg), if available, used to
        compute ``vs_from_model_inc = sin(inc_s_model) / p_S``.

    Returns
    -------
    Dict[str, object]
        Dictionary with ``'theta_s_deg'``, ``'critical_angle_deg'``,
        ``'is_postcritical'``, ``'vs_crust'``, and ``'vs_from_model_inc'``.
    """
    theta_c_deg = float(np.degrees(np.arcsin(np.clip(1.0 / vp_vs_ratio, -1.0, 1.0))))
    if not (np.isfinite(p_s) and p_s > 0.0):
        return {
            "theta_s_deg": np.nan,
            "critical_angle_deg": theta_c_deg,
            "is_postcritical": False,
            "vs_crust": float(vs_crust),
            "vs_from_model_inc": np.nan,
        }

    sin_arg = p_s * float(vs_crust)
    theta_s_deg = float(np.degrees(np.arcsin(np.clip(sin_arg, -1.0, 1.0))))
    vp_crust = float(vp_vs_ratio * vs_crust)
    is_postcrit = bool((p_s * vp_crust) >= 1.0 or theta_s_deg > theta_c_deg)
    if inc_s_model_deg is not None and np.isfinite(inc_s_model_deg):
        is_postcrit = bool(is_postcrit or float(inc_s_model_deg) > theta_c_deg)
        vs_proj = float(np.sin(np.deg2rad(inc_s_model_deg)) / p_s)
    else:
        vs_proj = np.nan

    return {
        "theta_s_deg": theta_s_deg,
        "critical_angle_deg": theta_c_deg,
        "is_postcritical": is_postcrit,
        "vs_crust": float(vs_crust),
        "vs_from_model_inc": vs_proj,
    }


def decompose_free_surface_wavefield(
    a_r: np.ndarray,
    a_t: np.ndarray,
    a_z_up: np.ndarray,
    omega_dot_t: np.ndarray,
    p: float,
    vp: float,
    vs: float,
) -> Dict[str, object]:
    """
    Separate a free-surface 6-DoF recording into incident upgoing ``(P, SV, SH)``
    body-wave components using the single-station free-surface inverse matrix
    ``F^{-1}(p, v_P, v_S)`` with ``p * a_{Z,up} = -omega_dot_T`` (Kennett, 1991;
    Schmelzbach et al., 2018; Van Renterghem et al., 2018).

    For a pure plane upgoing P-wave (including its free-surface ``P_down`` and
    ``SV_down`` reflections), ``a_sv_up`` vanishes identically, isolating
    mode-converted ``Ps`` (``SV_up``) arrivals in the P-wave coda.

    Parameters
    ----------
    a_r, a_t, a_z_up : np.ndarray
        Radial, transverse, and upward vertical translational accelerations (``m/s^2``).
    omega_dot_t : np.ndarray
        Transverse rotation rate (``rad/s``).
    p : float
        Horizontal slowness in ``s/m`` (``> 0``).
    vp, vs : float
        Local compressional and shear velocities in ``m/s``.

    Returns
    -------
    Dict[str, object]
        Dictionary with ``'a_p_up'``, ``'a_sv_up'``, ``'a_sh_up'`` (arrays in
        ``m/s^2``), vertical slownesses ``'q_p'`` and ``'q_s'`` (``s/m``), and
        ``'evanescent_p'`` flag.
    """
    ar = np.asarray(a_r, dtype=float)
    at = np.asarray(a_t, dtype=float)
    az = np.asarray(a_z_up, dtype=float)
    wt = np.asarray(omega_dot_t, dtype=float)

    if not (np.isfinite(p) and p > 0.0 and np.isfinite(vp) and vp > 0.0 and np.isfinite(vs) and vs > 0.0):
        nan_arr = np.full_like(ar, np.nan, dtype=float)
        return {
            "a_p_up": nan_arr,
            "a_sv_up": nan_arr.copy(),
            "a_sh_up": 0.5 * at,
            "q_p": np.nan,
            "q_s": np.nan,
            "evanescent_p": False,
        }

    qp_sq = (vp ** -2) - (p ** 2)
    qs_sq = (vs ** -2) - (p ** 2)
    evanescent_p = bool(qp_sq <= 0.0)
    q_p = float(np.sqrt(max(qp_sq, 1e-16)))
    q_s = float(np.sqrt(max(qs_sq, 1e-16)))

    gamma = 0.5 - (p ** 2) * (vs ** 2)
    a_p_up = (p * (vs ** 2) / vp) * ar + (gamma / (vp * q_p)) * az
    a_sv_up = (gamma / (vs * q_s)) * ar + vs * wt
    a_sh_up = 0.5 * at

    return {
        "a_p_up": a_p_up,
        "a_sv_up": a_sv_up,
        "a_sh_up": a_sh_up,
        "q_p": q_p,
        "q_s": q_s,
        "evanescent_p": evanescent_p,
    }


def evaluate_sh_backazimuth_sweep(
    a_n: np.ndarray,
    a_e: np.ndarray,
    omega_dot_z: np.ndarray,
    baz_ref: Optional[float] = None,
    baz_step: float = 1.0,
) -> Dict[str, object]:
    """
    Evaluate zero-lag correlation ``CC(a_T(phi), omega_dot_Z)`` across trial
    backazimuths ``phi`` in ``[0, 360)`` and quantify radial SV projection
    ``|sin(phi - baz_ref)|`` when rotating away from a reference backazimuth.

    Parameters
    ----------
    a_n, a_e : np.ndarray
        North and East translational accelerations (``m/s^2``).
    omega_dot_z : np.ndarray
        Vertical rotation rate (``rad/s``).
    baz_ref : float, optional
        Reference (e.g. great-circle) backazimuth in degrees.
    baz_step : float, optional
        Angular grid step in degrees (default: 1.0).

    Returns
    -------
    Dict[str, object]
        Dictionary containing ``'baz_grid'``, ``'cc_curve'``, ``'baz_opt'``,
        ``'cc_opt'``, ``'cc_ref'``, ``'delta_baz_deg'``, and
        ``'radial_sv_projection_fraction'``.
    """
    an = np.asarray(a_n, dtype=float).ravel()
    ae = np.asarray(a_e, dtype=float).ravel()
    wz = np.asarray(omega_dot_z, dtype=float).ravel()
    valid = np.isfinite(an) & np.isfinite(ae) & np.isfinite(wz)
    an, ae, wz = an[valid], ae[valid], wz[valid]

    baz_grid = np.arange(0.0, 360.0, float(baz_step))
    if len(wz) < 3 or np.std(wz) <= 0.0:
        return {
            "baz_grid": baz_grid,
            "cc_curve": np.full_like(baz_grid, np.nan),
            "baz_opt": np.nan,
            "cc_opt": np.nan,
            "cc_ref": np.nan,
            "delta_baz_deg": np.nan,
            "radial_sv_projection_fraction": np.nan,
        }

    cc_curve = np.empty_like(baz_grid, dtype=float)
    for idx, phi in enumerate(baz_grid):
        _, at_trial = rotate_ne_rt(an, ae, float(phi))
        if np.std(at_trial) <= 0.0:
            cc_curve[idx] = np.nan
        else:
            cc_curve[idx] = float(np.corrcoef(at_trial, wz)[0, 1])

    if np.all(np.isnan(cc_curve)):
        baz_opt = np.nan
        cc_opt = np.nan
    else:
        i_opt = int(np.nanargmax(np.abs(cc_curve)))
        baz_opt = float(baz_grid[i_opt])
        cc_opt = float(cc_curve[i_opt])

    if baz_ref is not None and np.isfinite(baz_ref):
        _, at_ref = rotate_ne_rt(an, ae, float(baz_ref) % 360.0)
        cc_ref = float(np.corrcoef(at_ref, wz)[0, 1]) if np.std(at_ref) > 0.0 else np.nan
        if np.isfinite(baz_opt):
            delta_baz = float(((baz_opt - float(baz_ref) + 180.0) % 360.0) - 180.0)
            sv_proj = float(abs(np.sin(np.deg2rad(delta_baz))))
        else:
            delta_baz = np.nan
            sv_proj = np.nan
    else:
        cc_ref = np.nan
        delta_baz = np.nan
        sv_proj = np.nan

    return {
        "baz_grid": baz_grid,
        "cc_curve": cc_curve,
        "baz_opt": baz_opt,
        "cc_opt": cc_opt,
        "cc_ref": cc_ref,
        "delta_baz_deg": delta_baz,
        "radial_sv_projection_fraction": sv_proj,
    }
