"""
Tests for 6-DoF body-wave slowness, polarization, free-surface wavefield
decomposition, and plotting functions.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.figure import Figure
from obspy import Stream, Trace, UTCDateTime

from sixdegrees.sixdegrees import sixdegrees
from sixdegrees.plots import plot_body_wave_analysis, plot_body_wave_zoom
from sixdegrees.utils.body_waves import (
    decompose_free_surface_wavefield,
    estimate_horizontal_slowness,
    estimate_psv_polarization,
    evaluate_sh_backazimuth_sweep,
    retrieve_p_wave_properties,
    retrieve_s_wave_properties,
)


def _ricker(t: np.ndarray, t0: float, f0: float) -> np.ndarray:
    tau = np.pi * f0 * (t - t0)
    return (1.0 - 2.0 * tau ** 2) * np.exp(-(tau ** 2))


def _build_synthetic_body_wave_sd(
    vp: float = 5250.0,
    vs: float = 3000.0,
    theta_p_true_deg: float = 35.0,
    theta_s_true_deg: float = 28.0,
    baz_deg: float = 132.0,
):
    """
    Construct an exact free-surface 6-DoF synthetic seismogram containing:
    - Direct upgoing P-wave at t = 30 s (plus exact free-surface P_down and SV_down)
    - Small converted Ps (upgoing SV) arrival in P-coda at t = 36 s
    - Direct sub-critical SV + SH arrival at t = 90 s
    """
    sr = 20.0
    duration = 160.0
    t = np.arange(0.0, duration, 1.0 / sr)

    # Exact free-surface forward matrix F(p, vp, vs) (Kennett, 1991; Aki & Richards, 2002):
    # Inverse of decompose_free_surface_wavefield:
    #   [a_R   ]   [ 2*p*vs*q_p / D,   (1 - 2*p^2*vs^2) / (vs*q_p*vs/vp ...) ]
    # Direct exact algebra from F^{-1}:
    #   A * a_R + B * a_Z = a_P_up
    #   C * a_R - p*vs * a_Z = a_SV_up   (since omega_dot_T = -p * a_Z)
    def _surface_response(p_val: float, a_p_in: np.ndarray, a_sv_in: np.ndarray):
        q_p = np.sqrt(vp ** -2 - p_val ** 2)
        q_s = np.sqrt(vs ** -2 - p_val ** 2)
        gamma = 0.5 - (p_val ** 2) * (vs ** 2)
        A = p_val * (vs ** 2) / vp
        B = gamma / (vp * q_p)
        C = gamma / (vs * q_s)
        D = -p_val * vs
        det = A * D - B * C
        a_r_surf = (D * a_p_in - B * a_sv_in) / det
        a_z_surf = (-C * a_p_in + A * a_sv_in) / det
        wt_surf = -p_val * a_z_surf
        return a_r_surf, a_z_surf, wt_surf

    p_p = np.sin(np.deg2rad(theta_p_true_deg)) / vp
    p_s = np.sin(np.deg2rad(theta_s_true_deg)) / vs

    # Direct P at t=30 s + small Ps conversion at t=55 s (outside [25, 43] direct-P window)
    p_pulse = 4.0e-6 * _ricker(t, 30.0, 0.25)
    ps_coda = 1.2e-6 * _ricker(t, 55.0, 0.25)
    ar_p, az_p, wt_p = _surface_response(p_p, p_pulse, ps_coda)

    # Direct SV + SH at t=95 s
    sv_pulse = 5.0e-6 * _ricker(t, 95.0, 0.20)
    sh_pulse = 3.5e-6 * _ricker(t, 95.0, 0.20)
    ar_s, az_s, wt_s = _surface_response(p_s, np.zeros_like(t), sv_pulse)
    at_total = 2.0 * sh_pulse  # free-surface SH amplification factor of 2
    wz_total = 0.5 * p_s * at_total  # free-surface SH scaling |omega_dot_Z / a_T| = p_S / 2

    a_r = ar_p + ar_s
    a_z_up = az_p + az_s
    w_t = wt_p + wt_s
    w_r = np.zeros_like(t)

    # Rotate RT -> NE (inverse of ObsPy rotate_ne_rt:
    #   R = -N*cos(baz) - E*sin(baz),  T = N*sin(baz) - E*cos(baz)
    #   => N = -R*cos(baz) + T*sin(baz), E = -R*sin(baz) - T*cos(baz))
    b_rad = np.deg2rad(baz_deg)
    a_n = -a_r * np.cos(b_rad) + at_total * np.sin(b_rad)
    a_e = -a_r * np.sin(b_rad) - at_total * np.cos(b_rad)
    w_n = -w_r * np.cos(b_rad) + w_t * np.sin(b_rad)
    w_e = -w_r * np.sin(b_rad) - w_t * np.cos(b_rad)

    st = Stream()
    for ch, arr in [
        ("BHZ", a_z_up),
        ("BHN", a_n),
        ("BHE", a_e),
        ("BJZ", wz_total),
        ("BJN", w_n),
        ("BJE", w_e),
    ]:
        tr = Trace(data=arr.astype(np.float64))
        tr.stats.sampling_rate = sr
        tr.stats.starttime = UTCDateTime(2025, 1, 1)
        tr.stats.network = "XX"
        tr.stats.station = "ROMY"
        tr.stats.channel = ch
        st += tr

    sd = sixdegrees({
        "fdsn_client_rot": "IRIS",
        "fdsn_client_tra": "IRIS",
        "rot_seed": "XX.ROMY..BJZ",
        "tra_seed": "XX.ROMY..BHZ",
        "tbeg": "2025-01-01T00:00:00",
        "tend": "2025-01-01T00:02:40",
    })
    sd.st0 = st.copy()
    sd.st = st.copy()
    sd.sampling_rate = sr
    sd.pol_dict = {tr.stats.channel[1:]: 1 for tr in sd.st}
    sd.baz_theo = baz_deg
    return sd, {"p_p": p_p, "p_s": p_s, "p_pulse": p_pulse, "ps_coda": ps_coda, "t": t}


def test_body_wave_slowness_polarization_and_decomposition_exact():
    """Verify exact recovery of p_P, bar_theta_P, v_S, theta_P, SH factor-of-2, and P/SV separation."""
    vp, vs = 5250.0, 3000.0
    theta_p_true = 35.0
    theta_s_true = 28.0
    sd, truth = _build_synthetic_body_wave_sd(
        vp=vp, vs=vs, theta_p_true_deg=theta_p_true, theta_s_true_deg=theta_s_true, baz_deg=132.0
    )

    res = sd.compute_body_waves(
        p_arrival=25.0,
        s_arrival=88.0,
        p_win_sec=12.0,
        s_win_sec=14.0,
        vp_vs_ratio=vp / vs,
        vs_crust=vs,
    )

    # 1. P-wave slowness, Wiechert polarization angle 2*theta_PS, local v_S, and true theta_P
    p_res = res["p_wave"]
    expected_theta_ps = np.degrees(np.arcsin(truth["p_p"] * vs))
    assert p_res["slowness"] == pytest.approx(truth["p_p"], rel=1e-4)
    assert p_res["apparent_velocity"] == pytest.approx(1.0 / truth["p_p"], rel=1e-4)
    assert p_res["cc"] == pytest.approx(1.0, abs=1e-4)
    assert p_res["apparent_polarization_deg"] == pytest.approx(2.0 * expected_theta_ps, rel=1e-3)
    assert p_res["vs_eff"] == pytest.approx(vs, rel=1e-3)
    assert p_res["theta_p_deg"] == pytest.approx(theta_p_true, rel=1e-3)

    # 2. S-wave SV and SH slownesses (verifying SH factor-of-two scaling)
    s_res = res["s_wave"]
    assert s_res["slowness"] == pytest.approx(truth["p_s"], rel=1e-4)
    assert s_res["sh_slowness"] == pytest.approx(truth["p_s"], rel=1e-4)
    assert s_res["theta_s_deg"] == pytest.approx(theta_s_true, rel=1e-3)
    assert s_res["is_postcritical"] is False

    # 3. Free-surface wavefield decomposition: during pure P [25, 37] s, a_sv_up vanishes!
    t = truth["t"]
    m_pure_p = (t >= 25.0) & (t <= 37.0)
    m_ps_coda = (t >= 50.0) & (t <= 60.0)
    a_p_up = res["decomposition"]["a_p_up"]
    a_sv_up = res["decomposition"]["a_sv_up"]
    np.testing.assert_allclose(a_p_up[m_pure_p], truth["p_pulse"][m_pure_p], rtol=1e-3, atol=1e-11)
    np.testing.assert_allclose(a_sv_up[m_pure_p], 0.0, atol=1e-11)
    np.testing.assert_allclose(a_sv_up[m_ps_coda], truth["ps_coda"][m_ps_coda], rtol=1e-3, atol=1e-11)


def test_compute_body_waves_invariant_to_hz_polarity_flip_and_plots():
    """Ensure calling polarity_stream({'HZ': -1}) never double-flips HZ or alters theta_P."""
    sd_unflipped, _ = _build_synthetic_body_wave_sd()
    sd_flipped, _ = _build_synthetic_body_wave_sd()
    sd_flipped.polarity_stream(pol_dict={"HZ": -1, "JZ": 1}, raw=True)

    kw = dict(p_arrival=25.0, s_arrival=88.0, p_win_sec=12.0, s_win_sec=14.0, vp_vs_ratio=1.75, vs_crust=3000.0)
    r1 = sd_unflipped.compute_body_waves(**kw)
    r2 = sd_flipped.compute_body_waves(**kw)

    assert r1["p_wave"]["theta_p_deg"] == pytest.approx(r2["p_wave"]["theta_p_deg"], rel=1e-10)
    assert r1["p_wave"]["vs_eff"] == pytest.approx(r2["p_wave"]["vs_eff"], rel=1e-10)
    np.testing.assert_allclose(r1["decomposition"]["a_p_up"], r2["decomposition"]["a_p_up"], rtol=1e-10, atol=1e-14)

    fig_zoom = plot_body_wave_zoom(r2, p_window=(-15.0, 45.0), s_window=(-15.0, 45.0))
    fig_diag = plot_body_wave_analysis(r2, p_window=(-15.0, 45.0), s_window=(-15.0, 45.0))
    assert isinstance(fig_zoom, Figure)
    assert isinstance(fig_diag, Figure)


def test_postcritical_s_and_sh_sweep_diagnostics():
    """Verify post-critical SV ellipticity detection and SH radial-SV projection metric."""
    # p_S = 0.23e-3 s/m with vs_crust = 2850 m/s, kappa = 1.75 => vp_crust = 4987.5 m/s => p_S * vp > 1 (post-critical)
    s_props = retrieve_s_wave_properties(p_s=0.23e-3, vs_crust=2850.0, vp_vs_ratio=1.75)
    assert s_props["is_postcritical"] is True
    assert s_props["theta_s_deg"] == pytest.approx(np.degrees(np.arcsin(0.23 * 2.85)), rel=1e-4)

    t = np.linspace(0, 20, 400)
    sig = np.sin(2 * np.pi * 0.2 * t)
    # Pure signal along azimuth 90 deg => N=0, E=sig => atphi = N*sin(phi) - E*cos(phi) = -sig*cos(phi)
    sweep = evaluate_sh_backazimuth_sweep(np.zeros_like(t), sig, sig, baz_ref=47.0, baz_step=1.0)
    assert sweep["baz_opt"] in (0.0, 180.0)
    assert sweep["radial_sv_projection_fraction"] == pytest.approx(abs(np.sin(np.deg2rad(47.0))), rel=1e-3)
