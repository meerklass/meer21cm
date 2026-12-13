"""Tests for FieldPowerSpectrum (estimator)."""

import numpy as np
import pytest

from meer21cm.estimator import FieldPowerSpectrum
from meer21cm.power_ops import get_fourier_density


def _smooth_gaussian_field(ndim, box_len, seed=42, k_smooth=0.12):
    """Isotropic Gaussian random field (no RSD)."""
    rng = np.random.default_rng(seed)
    ndim = tuple(int(n) for n in ndim)
    box_len = np.asarray(box_len, dtype=float)
    white = rng.normal(size=ndim)
    kx = 2 * np.pi * np.fft.fftfreq(ndim[0], d=box_len[0] / ndim[0])
    ky = 2 * np.pi * np.fft.fftfreq(ndim[1], d=box_len[1] / ndim[1])
    kz = 2 * np.pi * np.fft.fftfreq(ndim[2], d=box_len[2] / ndim[2])
    k2 = sum(np.meshgrid(kx**2, ky**2, kz**2, indexing="ij"))
    filt = np.exp(-0.5 * k2 / k_smooth**2)
    return np.fft.ifftn(np.fft.fftn(white) * filt).real


def _median_rel_diff(a, b):
    a_np = np.asarray(a, dtype=float)
    b_np = np.asarray(b, dtype=float)
    mask = np.isfinite(a_np) & np.isfinite(b_np) & (np.abs(b_np) > 0)
    if mask.sum() == 0:
        return np.nan
    return float(np.median(np.abs(a_np[mask] / b_np[mask] - 1.0)))


def test_k_para_reserved_and_unhandled_los():
    field = np.ones((8, 8, 8))
    box_len = np.array([80.0, 80.0, 80.0])

    fps_g = FieldPowerSpectrum(field, box_len, los="global", _skip_specification=True)
    k_para_g = np.asarray(fps_g.k_para)

    for local in ("endpoint", "firstpoint"):
        fps = FieldPowerSpectrum(
            field,
            box_len,
            los=local,
            los_observer=(0.0, 0.0, 1.0e4),
            _skip_specification=True,
        )
        np.testing.assert_allclose(fps.k_para, k_para_g)
        mu = fps.mu_mode
        assert np.all(np.isfinite(mu))
        assert mu.shape == fps.k_mode.shape

    fps_m = FieldPowerSpectrum(field, box_len, los="midpoint", _skip_specification=True)
    with pytest.raises(NotImplementedError, match="k_para"):
        _ = fps_m.k_para
    with pytest.raises(NotImplementedError, match="mu_mode"):
        _ = fps_m.mu_mode

    fps = FieldPowerSpectrum(field, box_len, los="global", _skip_specification=True)
    fps.los = "bogus"  # bypass constructor validation
    with pytest.raises(ValueError, match="Unknown los"):
        _ = fps.k_para
    with pytest.raises(ValueError, match="Unknown los"):
        _ = fps.mu_mode


def test_multipole_bin_index_map_requires_k1dbins():
    field = np.ones((8, 8, 8))
    box_len = np.array([80.0, 80.0, 80.0])
    fps = FieldPowerSpectrum(field, box_len, los="global", _skip_specification=True)
    assert getattr(fps, "k1dbins", None) is None

    # multipole_bin_index_map: missing / invalid k1dbins, bad k1dweights
    with pytest.raises(ValueError, match="k1dbins is required"):
        fps.multipole_bin_index_map()
    with pytest.raises(ValueError, match="bin edges"):
        fps.multipole_bin_index_map(k1dbins=np.array([0.1]))
    with pytest.raises(ValueError, match="bin edges"):
        fps.multipole_bin_index_map(k1dbins=np.array([[0.1, 0.2], [0.2, 0.3]]))
    k1dbins = np.linspace(0.1, 0.4, 4)
    with pytest.raises(ValueError, match="k1dweights shape"):
        fps.multipole_bin_index_map(k1dbins=k1dbins, k1dweights=np.ones(3))

    # measure_multipoles: missing k1dbins, bad which, no field_2 for auto_2/cross
    with pytest.raises(ValueError, match="k1dbins is required"):
        fps.measure_multipoles()
    with pytest.raises(ValueError, match="which must be"):
        fps.measure_multipoles(which="auto_3", k1dbins=k1dbins)
    with pytest.raises(ValueError, match="field_2 is None"):
        fps.measure_multipoles(which="auto_2", k1dbins=k1dbins)
    with pytest.raises(ValueError, match="field_2 is None"):
        fps.measure_multipoles(which="cross", k1dbins=k1dbins)

    fps_m = FieldPowerSpectrum(field, box_len, los="midpoint", _skip_specification=True)
    with pytest.raises(NotImplementedError, match="measure_multipoles"):
        fps_m.measure_multipoles(k1dbins=k1dbins)
    fps.los = "bogus"
    with pytest.raises(ValueError, match="Unhandled los"):
        fps.measure_multipoles(k1dbins=k1dbins)


def test_local_los_requires_observer():
    field = np.ones((8, 8, 8))
    box_len = np.array([80.0, 80.0, 80.0])
    k1dbins = np.linspace(0.1, 0.4, 4)
    fps = FieldPowerSpectrum(field, box_len, los="endpoint", _skip_specification=True)
    with pytest.raises(ValueError, match="los_observer"):
        fps.measure_multipoles(k1dbins=k1dbins, ells=(2,))
    with pytest.raises(ValueError, match="los_observer"):
        _ = fps.mu_mode
    with pytest.raises(ValueError, match="los_observer"):
        fps.multipole_bin_index_map(k1dbins=k1dbins)


def test_yamamoto_monopole_matches_auto_power_3d():
    field = _smooth_gaussian_field((16, 16, 16), (80.0, 80.0, 80.0))
    box_len = np.array([80.0, 80.0, 80.0])
    fps = FieldPowerSpectrum(
        field,
        box_len,
        los="endpoint",
        los_observer=(0.0, 0.0, 1.0e4),
        _skip_specification=True,
    )
    p0 = fps.multipole_power_3d(0, which="auto_1")
    np.testing.assert_allclose(p0, fps.auto_power_3d_1)


def test_yamamoto_firstpoint_equals_endpoint_auto():
    field = _smooth_gaussian_field((16, 16, 16), (80.0, 80.0, 80.0), seed=7)
    box_len = np.array([80.0, 80.0, 80.0])
    k1dbins = np.linspace(0.1, 0.4, 5)
    obs = (0.0, 0.0, 5.0e3)
    meas = {}
    for los in ("firstpoint", "endpoint"):
        fps = FieldPowerSpectrum(
            field,
            box_len,
            los=los,
            los_observer=obs,
            _skip_specification=True,
        )
        meas[los] = fps.measure_multipoles(k1dbins=k1dbins, ells=(0, 1, 2, 3, 4))
    for ell in (0, 2, 4):
        np.testing.assert_allclose(
            meas["firstpoint"].P_ell[ell], meas["endpoint"].P_ell[ell]
        )
    for ell in (1, 3):
        np.testing.assert_allclose(
            meas["firstpoint"].P_ell[ell],
            -meas["endpoint"].P_ell[ell],
            atol=1e-10 * np.nanmax(np.abs(meas["firstpoint"].P_ell[ell])) + 1e-20,
        )


def test_yamamoto_cross_firstpoint_differs_endpoint():
    """Cross firstpoint ≠ endpoint (Ylm on tracer 1 vs 2). ℓ=0 matches Re(F1 F2*)."""
    from meer21cm.power_ops import bin_3d_to_1d

    ndim = (16, 16, 16)
    box_len = np.array([80.0, 80.0, 80.0])
    field_1 = _smooth_gaussian_field(ndim, box_len, seed=3)
    field_2 = _smooth_gaussian_field(ndim, box_len, seed=9)
    k1dbins = np.linspace(0.1, 0.4, 5)
    obs = (0.0, 0.0, 5.0e3)
    meas = {}
    fps_ref = None
    for los in ("firstpoint", "endpoint"):
        fps = FieldPowerSpectrum(
            field_1,
            box_len,
            field_2=field_2,
            los=los,
            los_observer=obs,
            _skip_specification=True,
        )
        meas[los] = fps.measure_multipoles(
            which="cross", k1dbins=k1dbins, ells=(0, 1, 2, 3, 4)
        )
        fps_ref = fps
    p0_3d, _, _ = bin_3d_to_1d(fps_ref.cross_power_3d, fps_ref.k_mode, k1dbins)
    np.testing.assert_allclose(meas["firstpoint"].P_ell[0], p0_3d)
    np.testing.assert_allclose(meas["endpoint"].P_ell[0], p0_3d)
    # Distinct fields → even ℓ>0 firstpoint ≠ endpoint.
    rel_p2 = _median_rel_diff(meas["firstpoint"].P_ell[2], meas["endpoint"].P_ell[2])
    assert rel_p2 > 1e-3
    rel_p1 = _median_rel_diff(meas["firstpoint"].P_ell[1], meas["endpoint"].P_ell[1])
    assert rel_p1 > 1e-3 or np.nanmax(np.abs(meas["firstpoint"].P_ell[1])) == 0.0


def test_yamamoto_far_observer_matches_global():
    ndim = (24, 24, 24)
    box_len = np.array([120.0, 120.0, 120.0])
    field = _smooth_gaussian_field(ndim, box_len, seed=11)
    k1dbins = np.linspace(0.08, 0.35, 6)
    fps_g = FieldPowerSpectrum(field, box_len, los="global", _skip_specification=True)
    meas_g = fps_g.measure_multipoles(k1dbins=k1dbins, ells=(0, 2, 4))
    R = 1.0e5 * float(np.max(box_len))
    # Centre the box on the far-z axis so n̂ → z-hat uniformly.
    obs = (-0.5 * box_len[0], -0.5 * box_len[1], R)
    fps_e = FieldPowerSpectrum(
        field,
        box_len,
        los="endpoint",
        los_observer=obs,
        _skip_specification=True,
    )
    meas_e = fps_e.measure_multipoles(k1dbins=k1dbins, ells=(0, 1, 2, 3, 4))
    for ell in (0, 2, 4):
        rel = _median_rel_diff(meas_g.P_ell[ell], meas_e.P_ell[ell])
        assert rel < 1e-3, f"ell={ell} median rel diff {rel}"
    # Far observer: odd wide-angle ≈ 0 vs even amplitude.
    even_scale = max(
        float(np.nanmax(np.abs(meas_e.P_ell[0]))),
        float(np.nanmax(np.abs(meas_e.P_ell[2]))),
        1e-30,
    )
    for ell in (1, 3):
        odd_max = float(np.nanmax(np.abs(meas_e.P_ell[ell])))
        assert odd_max < 1e-3 * even_scale, f"ell={ell} odd/even {odd_max / even_scale}"


def test_no_rsd_discrete_mu_yamamoto_matches_global():
    """Isotropic Gaussian field: P2/P4 from discrete μ only; far Yamamoto ≈ global."""
    ndim = (24, 24, 24)
    box_len = np.array([120.0, 120.0, 120.0])
    field = _smooth_gaussian_field(ndim, box_len, seed=21)
    k1dbins = np.linspace(0.08, 0.35, 6)
    fps_g = FieldPowerSpectrum(field, box_len, los="global", _skip_specification=True)
    meas_g = fps_g.measure_multipoles(k1dbins=k1dbins, ells=(0, 2, 4))
    assert np.nanmax(np.abs(meas_g.P_ell[2])) > 0
    R = 1.0e5 * float(np.max(box_len))
    obs = (-0.5 * box_len[0], -0.5 * box_len[1], R)
    fps_f = FieldPowerSpectrum(
        field,
        box_len,
        los="firstpoint",
        los_observer=obs,
        _skip_specification=True,
    )
    meas_f = fps_f.measure_multipoles(k1dbins=k1dbins, ells=(0, 2, 4))
    for ell in (0, 2, 4):
        rel = _median_rel_diff(meas_g.P_ell[ell], meas_f.P_ell[ell])
        assert rel < 1e-3, f"ell={ell} median rel diff {rel}"


def test_fourier_field_uses_frozen_field_mean():
    field = np.arange(27, dtype=float).reshape(3, 3, 3) + 1.0
    frozen = 2.0
    box_len = np.array([3.0, 3.0, 3.0])
    fps = FieldPowerSpectrum(
        field,
        box_len,
        field_2=2.0 * field,
        mean_center_1=True,
        unitless_1=True,
        mean_center_2=True,
        unitless_2=True,
    )
    fps.field_mean_1 = frozen
    fps.field_mean_2 = 2.0 * frozen
    expected_1 = get_fourier_density(
        field, mean_center=True, unitless=True, field_mean=frozen
    )
    expected_2 = get_fourier_density(
        2.0 * field, mean_center=True, unitless=True, field_mean=2.0 * frozen
    )
    default_1 = get_fourier_density(field, mean_center=True, unitless=True)
    np.testing.assert_allclose(fps.fourier_field_1, expected_1)
    np.testing.assert_allclose(fps.fourier_field_2, expected_2)
    assert not np.allclose(fps.fourier_field_1, default_1)


def test_yamamoto_uses_frozen_field_mean():
    """Yamamoto ell > 0 must use frozen field_mean_1/2 identically to fourier_field."""
    ndim = (16, 16, 16)
    box_len = np.array([80.0, 80.0, 80.0])
    field = _smooth_gaussian_field(ndim, box_len, seed=17) + 5.0
    k1dbins = np.linspace(0.08, 0.35, 5)
    frozen = 2.5
    R = 1.0e5 * float(np.max(box_len))
    obs = (-0.5 * box_len[0], -0.5 * box_len[1], R)

    fps_g = FieldPowerSpectrum(
        field,
        box_len,
        mean_center_1=True,
        unitless_1=True,
        los="global",
        _skip_specification=True,
    )
    fps_g.field_mean_1 = frozen
    meas_g = fps_g.measure_multipoles(k1dbins=k1dbins, ells=(0, 2, 4))

    fps_y = FieldPowerSpectrum(
        field,
        box_len,
        mean_center_1=True,
        unitless_1=True,
        los="endpoint",
        los_observer=obs,
        _skip_specification=True,
    )
    fps_y.field_mean_1 = frozen
    meas_y = fps_y.measure_multipoles(k1dbins=k1dbins, ells=(0, 2, 4))

    fps_unfrozen = FieldPowerSpectrum(
        field,
        box_len,
        mean_center_1=True,
        unitless_1=True,
        los="endpoint",
        los_observer=obs,
        _skip_specification=True,
    )
    meas_u = fps_unfrozen.measure_multipoles(k1dbins=k1dbins, ells=(0, 2, 4))

    for ell in (0, 2, 4):
        rel = _median_rel_diff(meas_y.P_ell[ell], meas_g.P_ell[ell])
        assert rel < 1e-3, f"ell={ell} frozen Yamamoto vs global rel diff {rel}"
        rel_unfrozen = _median_rel_diff(meas_y.P_ell[ell], meas_u.P_ell[ell])
        assert rel_unfrozen > 0.1, f"ell={ell} frozen mean had no effect"


def test_yamamoto_with_random_catalogue_auto_and_cross():
    """Yamamoto auto and cross with field_1_has_random=True match explicit D - alpha R."""
    ndim = (12, 12, 12)
    box_len = np.array([60.0, 60.0, 60.0])
    rng = np.random.default_rng(123)
    D1 = rng.poisson(3.0, size=ndim).astype(float)
    R1 = rng.poisson(10.0, size=ndim).astype(float)
    alpha = float(D1.sum() / R1.sum())
    F2 = _smooth_gaussian_field(ndim, box_len, seed=19)
    k1dbins = np.linspace(0.1, 0.4, 5)
    obs = (10.0, -5.0, 200.0)

    for los in ("firstpoint", "endpoint"):
        fps_fkp = FieldPowerSpectrum(
            np.zeros(ndim),
            box_len,
            field_2=F2,
            mean_center_1=True,
            unitless_1=True,
            los=los,
            los_observer=obs,
            _skip_specification=True,
        )
        fps_fkp.field_1_has_random = True
        fps_fkp.field_1_D = D1
        fps_fkp.field_1_R = R1
        fps_fkp.field_1_alpha = alpha

        fps_exp = FieldPowerSpectrum(
            D1 - alpha * R1,
            box_len,
            field_2=F2,
            mean_center_1=False,
            unitless_1=False,
            los=los,
            los_observer=obs,
            _skip_specification=True,
        )
        for which in ("auto_1", "cross"):
            m_fkp = fps_fkp.measure_multipoles(
                which=which, k1dbins=k1dbins, ells=(0, 1, 2, 3, 4)
            )
            m_exp = fps_exp.measure_multipoles(
                which=which, k1dbins=k1dbins, ells=(0, 1, 2, 3, 4)
            )
            for ell in (0, 1, 2, 3, 4):
                np.testing.assert_allclose(
                    m_fkp.P_ell[ell], m_exp.P_ell[ell], rtol=1e-12, atol=1e-12
                )


def test_yamamoto_tilted_constant_los_matches_exact_legendre():
    """Tilted constant LOS (not aligned with z) matches exact Legendre 3D cubes for ell=0..4."""
    from scipy.special import eval_legendre

    from meer21cm.spherical import unit_khat_from_k_vec

    ndim = (16, 16, 16)
    box_len = np.array([80.0, 80.0, 80.0])
    V = float(np.prod(box_len))
    n_tilt = np.array([1.0, 2.0, 3.0], dtype=float)
    n_tilt /= np.linalg.norm(n_tilt)
    obs = 1.0e8 * float(np.max(box_len)) * n_tilt - 0.5 * box_len

    xs = [(np.arange(n) + 0.5) * (L / n) for n, L in zip(ndim, box_len)]
    xx, yy, zz = np.meshgrid(*xs, indexing="ij")
    f1 = (
        np.cos(2 * np.pi * xx / box_len[0] + 0.2)
        + 0.7 * np.cos(2 * np.pi * (2 * yy / box_len[1] + zz / box_len[2]) - 0.5)
        + 0.4
        * np.cos(
            2 * np.pi * (xx / box_len[0] - 2 * yy / box_len[1] + 2 * zz / box_len[2])
        )
    )
    # Spatially shifted second field so Im(F1 F2*) is nonzero for odd cross poles
    sx, sy, sz = 5.3, -3.7, 8.1
    f2 = (
        np.cos(2 * np.pi * (xx - sx) / box_len[0] + 0.2)
        + 0.7
        * np.cos(
            2 * np.pi * (2 * (yy - sy) / box_len[1] + (zz - sz) / box_len[2]) - 0.5
        )
        + 0.4
        * np.cos(
            2
            * np.pi
            * (
                (xx - sx) / box_len[0]
                - 2 * (yy - sy) / box_len[1]
                + 2 * (zz - sz) / box_len[2]
            )
        )
    )

    fps_fp = FieldPowerSpectrum(
        f1,
        box_len,
        field_2=f2,
        los="firstpoint",
        los_observer=obs,
        _skip_specification=True,
    )
    fps_ep = FieldPowerSpectrum(
        f1,
        box_len,
        field_2=f2,
        los="endpoint",
        los_observer=obs,
        _skip_specification=True,
    )
    khx, khy, khz = unit_khat_from_k_vec(fps_fp.k_vec)
    mu = khx * n_tilt[0] + khy * n_tilt[1] + khz * n_tilt[2]
    F1, F2 = fps_fp.fourier_field_1, fps_fp.fourier_field_2
    p_auto = np.real(F1 * np.conj(F1)) * V
    p_cross_re = np.real(F1 * np.conj(F2)) * V
    p_cross_im = np.imag(F1 * np.conj(F2)) * V
    scale_a = float(np.max(np.abs(p_auto)))
    scale_c = float(np.max(np.abs(F1 * np.conj(F2)) * V))

    for ell in (0, 1, 2, 3, 4):
        leg = (2 * ell + 1) * eval_legendre(ell, mu)
        ref_a = np.zeros_like(p_auto) if (ell % 2) else leg * p_auto
        ref_c = leg * (p_cross_im if (ell % 2) else p_cross_re)
        for fps in (fps_fp, fps_ep):
            err_a = float(np.max(np.abs(fps.multipole_power_3d(ell, "auto_1") - ref_a)))
            err_c = float(np.max(np.abs(fps.multipole_power_3d(ell, "cross") - ref_c)))
            assert err_a / scale_a < 1e-7, (fps.los, "auto", ell, err_a / scale_a)
            assert err_c / scale_c < 1e-7, (fps.los, "cross", ell, err_c / scale_c)
        if ell % 2:
            assert float(np.max(np.abs(ref_c))) / scale_c > 0.1


@pytest.mark.parametrize("density", ["gaussian", "lognormal"])
def test_yamamoto_far_observer_lpp_kaiser_matches_global(density):
    """LPP linear Kaiser box at far observer: Yamamoto converges to global PP on ell=0,2,4."""
    from meer21cm import MockSimulation
    from meer21cm.util import get_nd_slicer, redshift_to_freq

    box_len = np.array([400.0, 400.0, 400.0])
    box_ndim = np.array([25, 25, 25])
    obs = np.array([-0.5 * box_len[0], -0.5 * box_len[1], 1.0e5 * box_len[2]])
    nu = np.linspace(redshift_to_freq(1.1), redshift_to_freq(0.8), 16)
    mock = MockSimulation(
        nu=nu,
        density=density,
        kaiser_rsd=True,
        rsd_from_field=True,
        parallel_plane=False,
        sigma_v_1=0.0,
        tracer_bias_1=1.5,
        mean_amp_1=1.0,
        seed=13,
        precision=True,
        model_k_from_field=True,
        include_beam=[False, False],
        include_sky_sampling=[False, False],
        compensate=[False, False],
    )
    mock.box_len = box_len
    mock.box_ndim = box_ndim
    mock.box_origin = obs
    mock.los_observer = obs
    mock.propagate_field_k_to_model()
    mock.field_1 = mock.mock_tracer_field_1
    mock.weights_1 = np.ones(box_ndim, dtype=float)

    slicer = get_nd_slicer()
    w = np.ones_like(mock.k_mode, dtype=float)
    for i in range(3):
        w = w * (np.abs(mock.k_vec[i])[slicer[i]] <= 0.5 * mock.k_nyquist[i])
    w[0, 0, 0] = 0.0
    k1dbins = np.linspace(0.03, float(0.5 * np.min(mock.k_nyquist)), 6)

    mock.los = "global"
    meas_g = mock.measure_multipoles(
        which="auto_1", k1dbins=k1dbins, k1dweights=w, ells=(0, 2, 4)
    )
    mock.los = "endpoint"
    meas_e = mock.measure_multipoles(
        which="auto_1", k1dbins=k1dbins, k1dweights=w, ells=(0, 1, 2, 3, 4)
    )
    for ell in (0, 2, 4):
        rel = _median_rel_diff(meas_e.P_ell[ell], meas_g.P_ell[ell])
        assert rel < 1e-4, f"{density} ell={ell} rel diff {rel}"
    p0_scale = float(np.nanmax(np.abs(meas_e.P_ell[0])))
    for ell in (1, 3):
        assert float(np.nanmax(np.abs(meas_e.P_ell[ell]))) < 1e-4 * p0_scale


def test_box_resize_invalidates_los_xhat_and_khat():
    """Mutating box_len or box_ndim invalidates cached los_xhat and _cached_khat."""
    from meer21cm.power import PowerSpectrum

    rng = np.random.default_rng(7)
    field = rng.normal(size=(8, 8, 8))
    obs = np.array([0.0, 0.0, 500.0])

    # Standalone FieldPowerSpectrum
    fps = FieldPowerSpectrum(
        field,
        [100.0, 100.0, 100.0],
        los="endpoint",
        los_observer=obs,
        _skip_specification=True,
    )
    xhat_1 = fps.los_xhat
    khat_1 = fps._khat()
    fps.box_len = np.array([200.0, 100.0, 100.0])
    assert fps._los_xhat_cache is None
    assert fps._cached_khat is None
    xhat_2 = fps.los_xhat
    khat_2 = fps._khat()
    assert not np.allclose(xhat_1[0], xhat_2[0])
    assert not np.allclose(khat_1[0], khat_2[0])

    # Combined PowerSpectrum (uses _FieldModelGlueMixin setters)
    ps = PowerSpectrum(
        field_1=field,
        box_len=[100.0, 100.0, 100.0],
        los="endpoint",
        los_observer=obs,
        include_beam=[False, False],
        include_sky_sampling=[False, False],
    )
    ps_xhat_1 = ps.los_xhat
    ps_khat_1 = ps._khat()
    ps.box_len = np.array([200.0, 100.0, 100.0])
    assert ps._los_xhat_cache is None
    assert ps._cached_khat is None
    assert not np.allclose(ps_xhat_1[0], ps.los_xhat[0])
    assert not np.allclose(ps_khat_1[0], ps._khat()[0])
    ps.box_ndim = np.array([6, 6, 6])
    assert ps._los_xhat_cache is None
    assert ps._cached_khat is None


def test_standalone_field_power_spectrum_weights_invalidation_and_dc_mode():
    """Standalone FieldPowerSpectrum invalidates FFTs on weights_1/2 changes and zeroes DC ell>0."""
    rng = np.random.default_rng(11)
    shape = (8, 8, 8)
    f1 = rng.normal(size=shape) + 2.0
    f2 = rng.normal(size=shape) + 1.5
    w_a = rng.uniform(0.5, 1.5, size=shape)
    w_b = rng.uniform(0.2, 2.0, size=shape)

    fps = FieldPowerSpectrum(
        f1,
        [120.0, 120.0, 120.0],
        weights_1=w_a,
        field_2=f2,
        weights_2=w_a,
        los="endpoint",
        los_observer=(0.0, 0.0, 600.0),
        _skip_specification=True,
    )
    ff1_a = fps.fourier_field_1.copy()
    ff2_a = fps.fourier_field_2.copy()

    fps.weights_1 = w_b
    assert fps._fourier_field_1 is None
    assert not np.allclose(fps.fourier_field_1, ff1_a)
    fps.weights_2 = w_b
    assert fps._fourier_field_2 is None
    assert not np.allclose(fps.fourier_field_2, ff2_a)

    # DC mode (0,0,0) for ell > 0 must be identically zero (matches window.py)
    for ell in (1, 2, 3, 4):
        p3d = fps.multipole_power_3d(ell, which="cross")
        assert float(p3d[0, 0, 0]) == 0.0


def test_global_los_multipole_3d_auto2_cross_and_origin_degeneracy():
    """Global-LOS multipole_power_3d matches auto_power_3d_2/cross_power_3d Legendre projection,
    box-center observer falls back to +z, and invalid tracer/which/los guards raise."""
    from scipy.special import eval_legendre

    rng = np.random.default_rng(42)
    shape = (8, 8, 8)
    box_len = np.array([100.0, 100.0, 100.0])
    f1 = rng.normal(size=shape)
    f2 = rng.normal(size=shape)
    fps = FieldPowerSpectrum(
        f1,
        box_len,
        field_2=f2,
        los="global",
        _skip_specification=True,
    )
    mu = fps.mu_mode
    for ell in (0, 2, 4):
        fac = (2 * ell + 1) * eval_legendre(ell, mu)
        np.testing.assert_allclose(
            fps.multipole_power_3d(ell, which="auto_2"),
            fps.auto_power_3d_2 * fac,
            rtol=1e-13,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            fps.multipole_power_3d(ell, which="cross"),
            fps.cross_power_3d * fac,
            rtol=1e-13,
            atol=1e-10,
        )

    # Box-center observer degeneracy: vec = 0.5*box_len + obs == 0 -> fallback to +z
    fps_deg = FieldPowerSpectrum(
        f1,
        box_len,
        los="endpoint",
        los_observer=-0.5 * box_len,
        _skip_specification=True,
    )
    np.testing.assert_array_equal(fps_deg._los_nref(), np.array([0.0, 0.0, 1.0]))

    # Missing field_2 and invalid argument guards
    fps_no2 = FieldPowerSpectrum(f1, box_len, los="global", _skip_specification=True)
    for which in ("auto_2", "cross"):
        with pytest.raises(ValueError, match="field_2 is None"):
            fps_no2.multipole_power_3d(0, which=which)
    with pytest.raises(ValueError, match="which must be"):
        fps_no2.multipole_power_3d(0, which="bogus")
    with pytest.raises(ValueError, match="field_2 is None"):
        fps_no2._weighted_real_field(2)
    with pytest.raises(ValueError, match="tracer must be"):
        fps_no2._weighted_real_field(3)
    with pytest.raises(ValueError, match="field_2 is None"):
        fps_no2._fourier_field_tracer(2)
    with pytest.raises(ValueError, match="tracer must be"):
        fps_no2._fourier_field_tracer(3)
    with pytest.raises(ValueError, match="which must be"):
        fps_no2._renorm_for_which("bogus")
    fps_no2.los = "endpoint"
    fps_no2.los_observer = (0.0, 0.0, 500.0)
    for which in ("auto_2", "cross"):
        with pytest.raises(ValueError, match="field_2 is None"):
            fps_no2.multipole_power_3d(2, which=which)
    with pytest.raises(ValueError, match="which must be"):
        fps_no2.multipole_power_3d(2, which="bogus")
    fps_no2.los = "bogus"
    with pytest.raises(ValueError, match="Unhandled los"):
        fps_no2.multipole_power_3d(0)
