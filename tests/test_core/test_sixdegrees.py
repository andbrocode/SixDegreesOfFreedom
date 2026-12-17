"""
Tests for core sixdegrees functionality.
"""

import os
import pytest
import numpy as np
from obspy import UTCDateTime, Stream, Trace
from sixdegrees.sixdegrees import sixdegrees

def test_initialization_default():
    """Test sixdegrees initialization with default parameters."""
    config = {
        'fdsn_client_rot': 'IRIS',
        'fdsn_client_tra': 'IRIS',
        'rot_seed': 'BW.ROMY..BJZ',
        'tra_seed': 'BW.ROMY..BJZ',
        'tbeg': '2023-01-01',
        'tend': '2023-01-02'
    }
    sd = sixdegrees(config)
    
    # Check default attributes
    assert sd.data_source == "fdsn"
    assert sd.fdsn_client_rot == "IRIS"
    assert sd.fdsn_client_tra == "IRIS"
    assert sd.verbose is False
    assert sd.project == "test"
    assert sd.net == "XX"
    assert sd.sta == "XXXX"
    assert sd.loc == ""
    assert sd.cha == ""

def test_initialization_with_config(sample_config):
    """Test sixdegrees initialization with provided configuration."""
    config = {
        'data_source': 'sds',
        'tbeg': '2023-01-01',
        'tend': '2023-01-02',
        'verbose': True,
        'seed': 'BW.ROMY..BJZ',
        'project': 'test_project',
        'station_lon': 11.2752,
        'station_lat': 47.7714,
        'path_to_sds_rot': '/data/sds/rotation',
        'path_to_sds_tra': '/data/sds/translation',
        'rot_seed': 'BW.ROMY..BJZ',
        'tra_seed': 'BW.ROMY..BJZ'
    }
    
    sd = sixdegrees(config)
    
    assert sd.data_source == "sds"
    assert sd.tbeg == UTCDateTime('2023-01-01')
    assert sd.tend == UTCDateTime('2023-01-02')
    assert sd.verbose is True
    assert sd.net == "BW"
    assert sd.sta == "ROMY"
    assert sd.loc == ""
    assert sd.cha == "BJZ"
    assert sd.project == "test_project"
    assert sd.station_longitude == 11.2752
    assert sd.station_latitude == 47.7714

def test_invalid_seed_id():
    """Test initialization with invalid seed ID."""
    config = {
        'seed': 'invalid.seed.id'  # Missing one component
    }
    
    with pytest.raises(ValueError):
        sixdegrees(config)

def test_time_validation():
    """Test time validation in initialization."""
    config = {
        'tbeg': '2023-01-02',
        'tend': '2023-01-01'  # End time before start time
    }
    
    with pytest.raises(ValueError):
        sd = sixdegrees(config)
        sd.validate_times()

def test_coordinate_validation():
    """Test coordinate validation."""
    config = {
        'station_lon': 200,  # Invalid longitude
        'station_lat': 100   # Invalid latitude
    }
    
    with pytest.raises(ValueError):
        sd = sixdegrees(config)
        sd.validate_coordinates()

def test_working_directories(tmp_path):
    """Test working directory setup."""
    workdir = tmp_path / "test_project"
    os.makedirs(workdir, exist_ok=True)
    
    config = {
        'workdir': str(workdir),
        'project': 'test_project',
        'fdsn_client_rot': 'IRIS',
        'fdsn_client_tra': 'IRIS',
        'rot_seed': 'BW.ROMY..BJZ',
        'tra_seed': 'BW.ROMY..BJZ',
        'tbeg': '2023-01-01',
        'tend': '2023-01-02'
    }
    
    # Create output directories
    os.makedirs(os.path.join(workdir, "output"), exist_ok=True)
    os.makedirs(os.path.join(workdir, "figures"), exist_ok=True)
    
    sd = sixdegrees(config)
    
    # Check if output directories are created
    assert os.path.exists(sd.path_to_data_out)
    assert os.path.exists(sd.path_to_figs_out)
    
    # Check if paths are correct
    assert sd.path_to_data_out == os.path.normpath(os.path.join(workdir, "output"))
    assert sd.path_to_figs_out == os.path.normpath(os.path.join(workdir, "figures"))

def test_fdsn_data_source():
    """Test FDSN data source configuration."""
    config = {
        'data_source': 'fdsn',
        'fdsn_client_rot': 'IRIS',
        'fdsn_client_tra': 'IRIS',
        'rot_seed': 'BW.ROMY..BJZ',
        'tra_seed': 'BW.ROMY..BJZ',
        'tbeg': '2023-01-01',
        'tend': '2023-01-02'
    }
    
    sd = sixdegrees(config)
    assert sd.data_source == 'fdsn'
    assert sd.fdsn_client_rot == 'IRIS'
    assert sd.fdsn_client_tra == 'IRIS'

def test_sds_data_source(tmp_path):
    """Test SDS data source configuration."""
    sds_rot = tmp_path / "sds_rot"
    sds_tra = tmp_path / "sds_tra"
    os.makedirs(sds_rot, exist_ok=True)
    os.makedirs(sds_tra, exist_ok=True)
    
    config = {
        'data_source': 'sds',
        'path_to_sds_rot': str(sds_rot),
        'path_to_sds_tra': str(sds_tra),
        'rot_seed': 'BW.ROMY..BJZ',
        'tra_seed': 'BW.ROMY..BJZ',
        'tbeg': '2023-01-01',
        'tend': '2023-01-02',
        'station_lon': 11.2752,
        'station_lat': 47.7714
    }
    
    sd = sixdegrees(config)
    assert sd.data_source == 'sds'
    assert sd.rot_sds == str(sds_rot)
    assert sd.tra_sds == str(sds_tra)

def test_mseed_data_source(tmp_path):
    """Test direct mseed file input configuration."""
    mseed_file = tmp_path / "test.mseed"
    # Create an empty file
    mseed_file.touch()
    
    config = {
        'data_source': 'mseed_file',
        'path_to_mseed_file': str(mseed_file),  # Changed from mseed_file to path_to_mseed_file
        'rot_seed': 'BW.ROMY..BJZ',
        'tra_seed': 'BW.ROMY..BJZ',
        'tbeg': '2023-01-01',
        'tend': '2023-01-02',
        'station_lon': 11.2752,
        'station_lat': 47.7714
    }
    
    sd = sixdegrees(config)
    assert sd.data_source == 'mseed_file'
    assert sd.mseed_file == str(mseed_file)

def test_response_removal_config():
    """Test response removal configuration."""
    config = {
        'fdsn_client_rot': 'IRIS',
        'fdsn_client_tra': 'IRIS',
        'rot_seed': 'BW.ROMY..BJZ',
        'tra_seed': 'BW.ROMY..BJZ',
        'tbeg': '2023-01-01',
        'tend': '2023-01-02',
        'tra_remove_response': True,
        'rot_remove_response': True,
        'tra_output': 'VEL'
    }
    
    sd = sixdegrees(config)
    assert sd.tra_remove_response is True
    assert sd.rot_remove_response is True
    assert sd.tra_output == 'VEL'

def test_romy_rotation_config():
    """Test ROMY rotation configuration."""
    config = {
        'fdsn_client_rot': 'IRIS',
        'fdsn_client_tra': 'IRIS',
        'rot_seed': 'BW.ROMY..BJZ',
        'tra_seed': 'BW.ROMY..BJZ',
        'tbeg': '2023-01-01',
        'tend': '2023-01-02',
        'use_romy_zne': True,
        'keep_z': False,
        'rot_target': 'ZNE'  # Removed rot_components as it's set internally
    }
    
    sd = sixdegrees(config)
    assert sd.use_romy_zne is True
    assert sd.keep_z is False
    assert sd.rot_target == 'ZNE'  # Only test rot_target as rot_components is set internally

def test_copy_method():
    """Test the copy method for sixdegrees objects."""
    config = {
        'fdsn_client_rot': 'IRIS',
        'fdsn_client_tra': 'IRIS',
        'rot_seed': 'BW.ROMY..BJZ',
        'tra_seed': 'BW.ROMY..BJZ',
        'tbeg': '2023-01-01',
        'tend': '2023-01-02',
        'project': 'test_project',
        'station_lon': 11.2752,
        'station_lat': 47.7714
    }
    
    # Create original object
    original = sixdegrees(config)
    
    # Modify some attributes to test copying
    original.baz_results = {'test': 'data'}
    original.fmin = 0.1
    original.fmax = 0.5
    original.verbose = True
    
    # Create copy
    copied = original.copy()
    
    # Test that copy is a different object
    assert copied is not original
    
    # Test that basic attributes are copied
    assert copied.fdsn_client_rot == original.fdsn_client_rot
    assert copied.fdsn_client_tra == original.fdsn_client_tra
    assert copied.rot_seed == original.rot_seed
    assert copied.tra_seed == original.tra_seed
    assert copied.tbeg == original.tbeg
    assert copied.tend == original.tend
    assert copied.project == original.project
    assert copied.station_longitude == original.station_longitude
    assert copied.station_latitude == original.station_latitude
    
    # Test that modified attributes are copied
    assert copied.baz_results == original.baz_results
    assert copied.fmin == original.fmin
    assert copied.fmax == original.fmax
    assert copied.verbose == original.verbose
    
    # Test that modifying the copy doesn't affect the original
    copied.baz_results['new_key'] = 'new_value'
    assert 'new_key' not in original.baz_results
    
    # Test that modifying the original doesn't affect the copy
    original.fmin = 0.2
    assert copied.fmin == 0.1

def test_copy_method_with_complex_data():
    """Test the copy method with complex data structures."""
    config = {
        'fdsn_client_rot': 'IRIS',
        'fdsn_client_tra': 'IRIS',
        'rot_seed': 'BW.ROMY..BJZ',
        'tra_seed': 'BW.ROMY..BJZ',
        'tbeg': '2023-01-01',
        'tend': '2023-01-02'
    }
    
    # Create original object
    original = sixdegrees(config)
    
    # Add some complex data structures
    original.baz_results = {
        'love': {'baz': [0, 90, 180, 270], 'cc': [0.8, 0.9, 0.7, 0.6]},
        'rayleigh': {'baz': [45, 135, 225, 315], 'cc': [0.7, 0.8, 0.6, 0.5]}
    }
    original.event_info = {
        'origin_time': '2023-01-01T12:00:00',
        'magnitude': 6.5,
        'latitude': 40.0,
        'longitude': 15.0
    }
    
    # Create copy
    copied = original.copy()
    
    # Test that complex data is deep copied
    assert copied.baz_results == original.baz_results
    assert copied.event_info == original.event_info
    
    # Test that modifying nested data in copy doesn't affect original
    copied.baz_results['love']['baz'].append(360)
    assert len(original.baz_results['love']['baz']) == 4
    assert len(copied.baz_results['love']['baz']) == 5
    
    # Test that modifying nested data in original doesn't affect copy
    original.event_info['magnitude'] = 7.0
    assert copied.event_info['magnitude'] == 6.5
    assert original.event_info['magnitude'] == 7.0


def test_correct_tilt_cancels_rhr_gravitational_tilt():
    """Verify correct_tilt subtracts RHR tilt (+g*Theta_E on N, -g*Theta_N on E) on st and st0."""
    sr = 20.0
    t = np.arange(0, 40.0, 1.0 / sr)
    w = 2.0 * np.pi * 0.1
    g = 9.81

    # Analytical tilt angles and rotation rates: d(-cos(w*t)/w)/dt = sin(w*t), with Theta(0)=0
    # Using Theta(t) = A * (1 - cos(w*t)) => dTheta/dt = A * w * sin(w*t), exact integral starts at 0
    amp_e, amp_n = 2.0e-7, 1.5e-7
    theta_e = amp_e * (1.0 - np.cos(w * t))
    theta_n = amp_n * (1.0 - np.cos(w * t + 0.4))
    omega_dot_e = amp_e * w * np.sin(w * t)
    omega_dot_n = amp_n * (w * np.sin(w * t + 0.4))
    # Match exact zero-initial-value integral of sin(w*t + phi)
    theta_n = amp_n * (np.cos(0.4) - np.cos(w * t + 0.4))

    true_an = 5.0e-6 * np.sin(w * t + 0.2)
    true_ae = 4.0e-6 * np.cos(w * t - 0.1)

    # Observed accelerometer data includes RHR gravitational tilt leakage:
    # a_N_obs = a_N_true + g * Theta_E,  a_E_obs = a_E_true - g * Theta_N
    obs_an = true_an + g * theta_e
    obs_ae = true_ae - g * theta_n

    def _build_stream(scale: float) -> Stream:
        st = Stream()
        for ch, arr in [
            ("BHZ", np.zeros_like(t)),
            ("BHN", scale * obs_an),
            ("BHE", scale * obs_ae),
            ("BJZ", np.zeros_like(t)),
            ("BJN", scale * omega_dot_n),
            ("BJE", scale * omega_dot_e),
        ]:
            tr = Trace(data=arr.copy())
            tr.stats.sampling_rate = sr
            tr.stats.starttime = UTCDateTime(2024, 1, 1)
            tr.stats.network = "XX"
            tr.stats.station = "TEST"
            tr.stats.channel = ch
            st += tr
        return st

    sd = sixdegrees({
        "fdsn_client_rot": "IRIS",
        "fdsn_client_tra": "IRIS",
        "rot_seed": "XX.TEST..BJZ",
        "tra_seed": "XX.TEST..BHZ",
        "tbeg": "2024-01-01",
        "tend": "2024-01-01T00:01:00",
    })
    sd.st = _build_stream(scale=1.0)
    sd.st0 = _build_stream(scale=3.0)  # distinct amplitude on raw stream

    sd.correct_tilt(g=g, raw=True, data_type="acceleration")

    np.testing.assert_allclose(sd.st.select(channel="BHN")[0].data, true_an, rtol=1e-2, atol=5e-9)
    np.testing.assert_allclose(sd.st.select(channel="BHE")[0].data, true_ae, rtol=1e-2, atol=5e-9)
    np.testing.assert_allclose(sd.st0.select(channel="BHN")[0].data, 3.0 * true_an, rtol=1e-2, atol=1.5e-8)
    np.testing.assert_allclose(sd.st0.select(channel="BHE")[0].data, 3.0 * true_ae, rtol=1e-2, atol=1.5e-8)


def test_replace_values_in_window_raw_updates_both_streams():
    """Verify replace_values_in_window(..., raw=True) masks both st and st0."""
    t0 = UTCDateTime("2024-01-01T00:00:00")
    sd = sixdegrees({
        "fdsn_client_rot": "IRIS",
        "fdsn_client_tra": "IRIS",
        "rot_seed": "XX.TEST..BJZ",
        "tra_seed": "XX.TEST..BHZ",
        "tbeg": "2024-01-01T00:00:00",
        "tend": "2024-01-01T00:01:00",
    })

    def _mk_stream():
        tr = Trace(data=np.ones(60, dtype=float))
        tr.stats.starttime = t0
        tr.stats.sampling_rate = 1.0
        tr.stats.network = "XX"
        tr.stats.station = "TEST"
        tr.stats.channel = "BJZ"
        return Stream([tr])

    sd.st = _mk_stream()
    sd.st0 = _mk_stream()

    # raw=False modifies st only
    sd.replace_values_in_window(t0 + 5, t0 + 10, value=0.0, channel_list=["BJZ"], raw=False)
    assert np.all(sd.st[0].data[5:11] == 0.0)
    assert np.all(sd.st0[0].data[5:11] == 1.0)

    # raw=True modifies BOTH st and st0
    sd.replace_values_in_window(t0 + 20, t0 + 25, value=-9.0, channel_list=["BJZ"], raw=True)
    assert np.all(sd.st[0].data[20:26] == -9.0)
    assert np.all(sd.st0[0].data[20:26] == -9.0)


def test_orthogonal_regression_unscaled_default_and_normalized():
    """Verify normalize=False preserves legacy SVD TLS while normalize=True is scale-invariant."""
    from sixdegrees.utils.regression import _orthogonal_regression, regression

    rng = np.random.default_rng(42)
    s = np.sin(np.linspace(0, 8 * np.pi, 400))
    # Realistic 6-DoF scales: x ~ 1e-9 rad/s, y ~ 3e-6 m/s^2 (true slope = 3000)
    x_si = 1e-9 * (s + 0.25 * rng.standard_normal(len(s)))
    y_si = 3000.0 * (1e-9 * s) + 1e-7 * rng.standard_normal(len(s))

    # Rescaled to nrad/s and um/s^2 (slope in km/s = 3.0 -> *1e3 = 3000)
    x_disp = x_si * 1e9
    y_disp = y_si * 1e6

    # Default normalize=False keeps legacy unscaled SVD
    slope_default, _ = _orthogonal_regression(x_si, y_si, zero_intercept=True)
    reg_default = regression(x_si, y_si, method="odr", zero_intercept=True)
    assert reg_default["slope"] == pytest.approx(slope_default, rel=1e-12)

    # normalize=True is strictly invariant under unit rescaling
    slope_norm_si, _ = _orthogonal_regression(x_si, y_si, zero_intercept=True, normalize=True)
    slope_norm_disp, _ = _orthogonal_regression(x_disp, y_disp, zero_intercept=True, normalize=True)
    assert slope_norm_si == pytest.approx(slope_norm_disp * 1e3, rel=1e-12)


def test_seismicarray_adr_collinearity_warning():
    """Verify compute_adr warns on nearly collinear 3-station horizontal geometry."""
    from sixdegrees.seismicarray import seismicarray

    arr = seismicarray.__new__(seismicarray)
    arr.stations = ["XX.REF", "XX.ST1", "XX.ST2"]
    arr.failed_stations = []
    arr.reference_station = "XX.REF"
    arr.station_coordinates = {
        "XX.REF": {"latitude": 48.0000, "longitude": 11.0000, "elevation": 500.0},
        "XX.ST1": {"latitude": 48.0100, "longitude": 11.0100, "elevation": 505.0},
        "XX.ST2": {"latitude": 48.0200, "longitude": 11.0201, "elevation": 510.0},
    }
    arr.adr_parameters = {"vp": 5000.0, "vs": 3000.0, "sigmau": 1e-7}
    arr.rot_stream = Stream()
    arr.combined_stream = Stream()

    st = Stream()
    for sta in ("REF", "ST1", "ST2"):
        for ch in ("BHZ", "BHN", "BHE"):
            tr = Trace(data=1e-6 * np.sin(np.linspace(0, 4 * np.pi, 100)))
            tr.stats.network = "XX"
            tr.stats.station = sta
            tr.stats.channel = ch
            tr.stats.sampling_rate = 10.0
            tr.stats.starttime = UTCDateTime(2024, 1, 1)
            st += tr
    arr.stream = st

    with pytest.warns(UserWarning, match="nearly collinear"):
        rot_st = arr.compute_adr(output=True)
    assert len(rot_st) == 3


def test_plot_tilt_correction_modes():
    """Verify plot_tilt_correction works after correct_tilt(), on uncorrected sd, and with explicit streams."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from sixdegrees.plots import plot_tilt_correction

    sr = 10.0
    t = np.arange(0, 30.0, 1.0 / sr)
    w = 2.0 * np.pi * 0.1
    g = 9.81
    theta_e = 2.0e-7 * (1.0 - np.cos(w * t))
    theta_n = 1.5e-7 * (1.0 - np.cos(w * t))

    st = Stream()
    for ch, arr in [
        ("BHZ", np.zeros_like(t)),
        ("BHN", 4.0e-6 * np.sin(w * t) + g * theta_e),
        ("BHE", 3.0e-6 * np.cos(w * t) - g * theta_n),
        ("BJZ", np.zeros_like(t)),
        ("BJN", 1.5e-7 * w * np.sin(w * t)),
        ("BJE", 2.0e-7 * w * np.sin(w * t)),
    ]:
        tr = Trace(data=arr.copy())
        tr.stats.sampling_rate = sr
        tr.stats.starttime = UTCDateTime(2024, 1, 1)
        tr.stats.network = "XX"
        tr.stats.station = "ROMY"
        tr.stats.channel = ch
        st += tr

    sd = sixdegrees({
        "fdsn_client_rot": "IRIS",
        "fdsn_client_tra": "IRIS",
        "rot_seed": "XX.ROMY..BJZ",
        "tra_seed": "XX.ROMY..BHZ",
        "tbeg": "2024-01-01",
        "tend": "2024-01-01T00:00:30",
        "fmin": 0.01,
        "fmax": 0.2,
    })
    sd.st = st.copy()
    sd.st0 = st.copy()
    sd.fmin, sd.fmax = 0.01, 0.2

    # Mode 1: preview on uncorrected sd without mutating sd.st
    bhn_orig = sd.st.select(channel="BHN")[0].data.copy()
    fig1 = plot_tilt_correction(sd_object=sd, apply_correction=False)
    assert isinstance(fig1, Figure)
    assert len(fig1.axes) == 4
    np.testing.assert_array_equal(sd.st.select(channel="BHN")[0].data, bhn_orig)

    # Mode 2: after calling sd.correct_tilt() (uses sd.st_before_tilt)
    sd.correct_tilt(g=g)
    assert sd.st_before_tilt is not None
    fig2 = plot_tilt_correction(sd_object=sd)
    assert isinstance(fig2, Figure)
    assert len(fig2.axes) == 4

    # Mode 3: explicit st_before and st_after
    fig3 = plot_tilt_correction(st_before=sd.st_before_tilt, st_after=sd.st, time_unit="sec")
    assert isinstance(fig3, Figure)


def test_love_backazimuth_cc_not_capped_by_coarriving_rayleigh():
    """Verify co-arriving radial Rayleigh energy does not cap Love cc_mid/cc_max below cc_threshold."""
    from obspy.signal.rotate import rotate_ne_rt

    sr = 10.0
    t = np.arange(0.0, 120.0, 1.0 / sr)
    baz_true = 228.0
    c_love = 3800.0

    # Love wave on T (0.05 Hz) + stronger orthogonal Rayleigh radial motion on R (0.10 Hz)
    # => transverse_fraction = P_T / (P_R + P_T) ~ 1 / (1 + 2.25) ~ 0.31 << 0.8
    a_t_true = 1.0e-5 * np.sin(2.0 * np.pi * 0.05 * t)
    a_r_rayleigh = 1.5e-5 * np.cos(2.0 * np.pi * 0.10 * t)
    rot_z = a_t_true / (2.0 * c_love)

    b_rad = np.deg2rad(baz_true)
    a_n = -a_r_rayleigh * np.cos(b_rad) + a_t_true * np.sin(b_rad)
    a_e = -a_r_rayleigh * np.sin(b_rad) - a_t_true * np.cos(b_rad)

    st = Stream()
    for ch, arr in [
        ("BHZ", a_r_rayleigh),
        ("BHN", a_n),
        ("BHE", a_e),
        ("BJZ", rot_z),
        ("BJN", np.zeros_like(t)),
        ("BJE", np.zeros_like(t)),
    ]:
        tr = Trace(data=arr.astype(np.float64))
        tr.stats.sampling_rate = sr
        tr.stats.starttime = UTCDateTime(2024, 1, 1)
        tr.stats.network = "XX"
        tr.stats.station = "ROMY"
        tr.stats.channel = ch
        st += tr

    sd = sixdegrees({
        "fdsn_client_rot": "IRIS",
        "fdsn_client_tra": "IRIS",
        "rot_seed": "XX.ROMY..BJZ",
        "tra_seed": "XX.ROMY..BHZ",
        "tbeg": "2024-01-01T00:00:00",
        "tend": "2024-01-01T00:02:00",
        "station_lat": 48.1629,
        "station_lon": 11.2755,
    })
    sd.st0 = st.copy()
    sd.st = st.copy()
    sd.sampling_rate = sr

    res = sd.compute_backazimuth(
        wave_type="love",
        baz_step=1,
        baz_win_sec=60.0,
        baz_win_overlap=0.5,
        out=True,
        cc_method="both",
    )
    hr, ht = rotate_ne_rt(a_n, a_e, baz_true)
    t_frac = float(np.dot(ht, ht) / (np.dot(hr, hr) + np.dot(ht, ht)))
    assert t_frac < 0.4  # radial Rayleigh dominates total horizontal power
    assert np.all(res["cc_mid"] > 0.95)
    assert np.all(np.abs(res["baz_mid"] - baz_true) <= 3.0)
    assert np.all(res["cc_max"] > 0.85)


def test_rayleigh_compute_velocities_positive_without_hz_flip_and_plots_exports():
    """Ensure Rayleigh compute_velocities returns positive speed even when HZ is upward (+1)."""
    import sixdegrees.plots as sd_plots
    from obspy.signal.rotate import rotate_ne_rt

    for sym in sd_plots.__all__:
        assert hasattr(sd_plots, sym), f"Missing export in sixdegrees.plots.__all__: {sym}"

    sr = 10.0
    t = np.arange(0.0, 90.0, 1.0 / sr)
    baz_true = 140.0
    c_rayleigh = 3500.0
    # Upward vertical acceleration a_{Z,up}; free-surface traction gives omega_dot_T = -a_{Z,up} / c_R
    a_z_up = 2.0e-5 * np.sin(2.0 * np.pi * 0.08 * t)
    w_t = -a_z_up / c_rayleigh
    b_rad = np.deg2rad(baz_true)
    w_n = w_t * np.sin(b_rad)
    w_e = -w_t * np.cos(b_rad)

    st = Stream()
    for ch, arr in [
        ("BHZ", a_z_up),
        ("BHN", np.zeros_like(t)),
        ("BHE", np.zeros_like(t)),
        ("BJZ", np.zeros_like(t)),
        ("BJN", w_n),
        ("BJE", w_e),
    ]:
        tr = Trace(data=arr.astype(np.float64))
        tr.stats.sampling_rate = sr
        tr.stats.starttime = UTCDateTime(2024, 1, 1)
        tr.stats.network = "XX"
        tr.stats.station = "ROMY"
        tr.stats.channel = ch
        st += tr

    sd = sixdegrees({
        "fdsn_client_rot": "IRIS",
        "fdsn_client_tra": "IRIS",
        "rot_seed": "XX.ROMY..BJZ",
        "tra_seed": "XX.ROMY..BHZ",
        "tbeg": "2024-01-01T00:00:00",
        "tend": "2024-01-01T00:01:30",
    })
    sd.st0 = st.copy()
    sd.st = st.copy()
    sd.sampling_rate = sr
    sd.fmin, sd.fmax = 0.05, 0.2

    vel = sd.compute_velocities(
        wave_type="rayleigh",
        win_time_s=30.0,
        overlap=0.5,
        cc_threshold=0.8,
        baz=baz_true,
        method="odr",
    )
    assert np.all(vel["velocity"] == pytest.approx(c_rayleigh, rel=1e-4))



