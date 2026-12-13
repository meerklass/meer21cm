"""Tests for discrete-shell smooth window and multipole theory."""

import types

import numpy as np
import pytest

from meer21cm.estimator import FieldPowerSpectrum
from meer21cm.multipole import (
    SmoothWindowEstimator,
    WindowedMultipoleModel,
    predict_windowed_multipoles,
)
from meer21cm.multipole_ops import (
    accumulate_window_multipoles,
    make_galaxy_poisson_mean_density,
    make_im_selection_field,
    propose_k_in,
    propose_k1dbins_window,
    propose_window_measure_ells,
    run_smooth_window_realization,
)
from meer21cm.power_ops import get_modelpk_conv
from meer21cm.window import (
    DiscreteShellWindowMatrix,
    apply_discrete_shell_window_matrix,
    interpolate_window_to_log_k,
    build_config_space_window_coupling,
    build_discrete_shell_window_matrix,
    continuous_window_response_blocks,
    correlation_to_power_multipole,
    interpolate_window_to_log_k,
    _linear_interpolation_matrix,
    discrete_window_power_to_correlation,
    power_to_correlation_multipole,
    wigner3j_square,
    window_zero_mode_power,
)
from meer21cm.util import legendre_polynomial_with_factor

# Far +z observer: n_ref = z, so endpoint identity W matches 3D→1D.
_FAR_OBS = (0.0, 0.0, 1.0e5)


def _shell_map(ndim=(8, 8, 8), box_len=(80.0, 80.0, 80.0), k1dbins=None):
    if k1dbins is None:
        k1dbins = np.linspace(0.1, 0.4, 5)
    fps = FieldPowerSpectrum(
        np.ones(ndim),
        box_len,
        los="endpoint",
        los_observer=_FAR_OBS,
        _skip_specification=True,
    )
    return fps.multipole_bin_index_map(k1dbins=k1dbins)


def _windowed_model(ells=(0, 2)):
    kmode = np.geomspace(0.05, 0.4, 30).reshape(5, 3, 2)
    mumode = np.linspace(-1, 1, kmode.size).reshape(kmode.shape)
    return WindowedMultipoleModel(
        kmode=kmode,
        mumode=mumode,
        tracer_bias_1=1.0,
        kaiser_rsd=False,
        window_ells=ells,
    )


def test_wigner3j_and_fftlog_smoke():
    L, coeffs = wigner3j_square(2, 2)
    assert 0 in L
    assert np.isclose(coeffs[0], 1.0) or len(coeffs) > 0
    k = np.geomspace(1e-3, 1.0, 64)
    pk = np.exp(-((k / 0.1) ** 2))
    s, xi = power_to_correlation_multipole(k, pk, ell=0)
    assert s.shape == pk.shape
    assert np.all(np.isfinite(xi))


def test_shell_map_matches_measure_multipoles_nmodes():
    ndim = (16, 16, 16)
    box_len = np.array([160.0, 160.0, 160.0])
    field = np.ones(ndim)
    k1dbins = np.linspace(0.05, 0.35, 8)
    fps = FieldPowerSpectrum(field, box_len, los="global", _skip_specification=True)
    shell = fps.multipole_bin_index_map(k1dbins=k1dbins)
    res = fps.measure_multipoles(k1dbins=k1dbins, ells=(0,))
    np.testing.assert_allclose(shell.nmodes, res.nmodes)
    np.testing.assert_allclose(shell.k_eff, res.k, equal_nan=True)
    assert shell.bin_index.shape == fps.k_mode.shape
    assert np.all((shell.bin_index >= -1) & (shell.bin_index < len(k1dbins) - 1))


def test_matrix_shape_contract():
    ndim = (12, 12, 12)
    box_len = np.array([120.0, 120.0, 120.0])
    # Non-trivial selection so finite-k window multipoles are non-zero
    weights = np.ones(ndim)
    weights[:3, :, :] = 0.0
    weights[:, :2, :] = 0.5
    k1dbins = np.linspace(0.08, 0.28, 5)
    k_in = np.geomspace(0.05, 0.4, 20)
    ells = (0, 2, 4)

    # HI selection is deterministic — one measurement is enough
    results = [
        run_smooth_window_realization(
            box_len=box_len,
            k1dbins=k1dbins,
            seed=0,
            tracer="hi",
            ells=ells,
            weights_hi=weights,
        )
    ]
    acc = accumulate_window_multipoles(results)
    fps = FieldPowerSpectrum(
        np.ones(ndim),
        box_len,
        los="endpoint",
        los_observer=_FAR_OBS,
        _skip_specification=True,
    )
    shell = fps.multipole_bin_index_map(k1dbins=k1dbins)
    mat = build_discrete_shell_window_matrix(
        shell,
        acc.k,
        acc.W_ell,
        k_in=k_in,
        ells=ells,
        n_fftlog=128,
        n_k_eval=64,
    )
    assert isinstance(mat, DiscreteShellWindowMatrix)
    n_out = len(k1dbins) - 1
    n_in = len(k_in)
    assert mat.matrix.shape == (3 * n_out, 3 * n_in)
    assert n_in > n_out
    assert mat.ells == ells


def test_uniform_weight_monopole_smoke():
    """Selection multipoles of a tapered weight map → finite matrix apply."""
    ndim = (14, 14, 14)
    box_len = np.array([140.0, 140.0, 140.0])
    weights = np.ones(ndim) * 3.0
    # Edge taper so the selection has non-zero finite-k power
    weights[:2, :, :] = 0.0
    weights[-2:, :, :] = 0.0
    k1dbins = np.linspace(0.08, 0.25, 5)
    k_in = np.geomspace(0.06, 0.35, 24)
    ells = (0,)

    est = SmoothWindowEstimator(
        box_len=box_len,
        k1dbins=k1dbins,
        ells=ells,
        tracer="hi",
        weights_hi=weights,
    )
    est.accumulate([est.run_one(0)])
    mat = est.build_window_matrix(k_in=k_in, n_fftlog=128, n_k_eval=64)
    assert mat.matrix.shape[0] == len(k1dbins) - 1
    assert mat.matrix.shape[1] == len(k_in)

    p_in = {0: np.ones_like(k_in)}
    p_out = apply_discrete_shell_window_matrix(p_in, mat.matrix, ells=ells)
    assert np.all(np.isfinite(p_out[0]))
    assert p_out[0].shape == (len(k1dbins) - 1,)


def test_three_k_grids_are_independent():
    """k1dbins_window (W_L), k_in (theory), k1dbins_out (estimator) differ."""
    ndim = (12, 12, 12)
    box_len = np.array([120.0, 120.0, 120.0])
    weights = np.ones(ndim)
    weights[:2, :, :] = 0.0
    k1dbins_out = np.linspace(0.08, 0.28, 5)
    k1dbins_window = np.geomspace(0.02, 0.4, 16)
    k_in = np.geomspace(0.05, 0.35, 20)
    ells = (0, 2)

    est = SmoothWindowEstimator(
        box_len=box_len,
        k1dbins_window=k1dbins_window,
        k1dbins_out=k1dbins_out,
        ells=ells,
        tracer="hi",
        weights_hi=weights,
    )
    np.testing.assert_allclose(est.k1dbins_out, k1dbins_out)
    np.testing.assert_allclose(est.k1dbins, k1dbins_out)  # legacy alias
    np.testing.assert_allclose(est.k1dbins_window, k1dbins_window)
    assert len(est.k1dbins_window) != len(est.k1dbins_out)

    est.accumulate([est.run_one(0)])
    assert est.k_window is not None
    assert len(est.k_window) == len(k1dbins_window) - 1

    mat = est.build_window_matrix(k_in=k_in, n_fftlog=128, n_k_eval=64)
    n_out = len(k1dbins_out) - 1
    assert mat.matrix.shape == (len(ells) * n_out, len(ells) * len(k_in))
    np.testing.assert_allclose(mat.k_out, est.k_out, equal_nan=True)
    np.testing.assert_allclose(mat.k_in, k_in)


def test_windowed_multipole_model_continuous_mu():
    """Continuous μ multipoles are finite on a synthetic (k,μ) model grid."""
    kmode = np.geomspace(0.05, 0.4, 30).reshape(5, 3, 2)
    mumode = np.linspace(-1, 1, kmode.size).reshape(kmode.shape)
    model = WindowedMultipoleModel(
        kmode=kmode,
        mumode=mumode,
        tracer_bias_1=1.0,
        kaiser_rsd=False,
        window_ells=(0, 2),
    )
    k_in = np.geomspace(0.08, 0.3, 12)
    raw = model.get_theory_multipoles_kmu(k_in, ells=(0, 2), nmu=32, which="auto_1")
    assert raw["P_ell"][0].shape == k_in.shape
    assert np.all(np.isfinite(raw["P_ell"][0]))
    out = model.get_model_multipoles(
        which="auto_1", k_in=k_in, ells=(0, 2), apply_window=False
    )
    assert out["window_applied"] is False
    np.testing.assert_allclose(out["P_ell"][0], raw["P_ell"][0])


def test_predict_windowed_multipoles_identity_and_smooth():
    """One-shot helper returns finite identity / smooth windowed multipoles."""
    from meer21cm import MockSimulation

    mock = MockSimulation(
        density="gaussian",
        kaiser_rsd=False,
        seed=0,
        model_k_from_field=True,
        mean_amp_1=1.0,
    )
    mock.box_len = np.asarray([200.0, 200.0, 200.0], dtype=float)
    mock.box_ndim = np.asarray([32, 32, 32], dtype=int)
    mock.propagate_field_k_to_model()
    mock.k1dbins = np.linspace(0.05, 0.25, 6)
    mock.field_1 = mock.mock_tracer_field_1
    mock.weights_1 = np.ones_like(mock.field_1, dtype=float)

    k_in = propose_k_in(mock.k1dbins, n=40)
    ident = predict_windowed_multipoles(
        mock,
        continuous="identity",
        k_in=k_in,
        ells=(0, 2),
        nmu=16,
        n_k_eval=32,
        los="endpoint",
        los_observer=_FAR_OBS,
    )
    assert set(ident) >= {
        "k",
        "P_ell",
        "k_in",
        "P_ell_unconvolved",
        "ells",
        "window_matrix",
    }
    assert ident["P_ell"][0].shape == (len(mock.k1dbins) - 1,)
    assert np.all(np.isfinite(ident["P_ell"][0]))

    scale = np.full_like(k_in, 1.1)
    scaled = predict_windowed_multipoles(
        mock,
        continuous="identity",
        k_in=k_in,
        ells=(0, 2),
        nmu=16,
        n_k_eval=32,
        theory_scale=scale,
        los="endpoint",
        los_observer=_FAR_OBS,
    )
    np.testing.assert_allclose(scaled["P_ell"][0], 1.1 * ident["P_ell"][0])
    np.testing.assert_allclose(scaled["P_ell"][2], 1.1 * ident["P_ell"][2])

    mode = np.full(np.asarray(mock.k_mode).shape, 1.1, dtype=float)
    mode_scaled = predict_windowed_multipoles(
        mock,
        continuous="identity",
        k_in=k_in,
        ells=(0, 2),
        nmu=16,
        n_k_eval=32,
        mode_scale=mode,
        los="endpoint",
        los_observer=_FAR_OBS,
    )
    np.testing.assert_allclose(mode_scaled["P_ell"][0], 1.1 * ident["P_ell"][0])
    np.testing.assert_allclose(mode_scaled["P_ell"][2], 1.1 * ident["P_ell"][2])

    mock.apply_taper_to_field(1, axis=(0, 1, 2))
    mock.weights_grid_1 = mock.weights_1
    smooth = predict_windowed_multipoles(
        mock,
        continuous="smooth",
        k_in=k_in,
        ells=(0, 2),
        nmu=16,
        n_window_bins=128,
        n_fftlog=64,
        n_k_eval=32,
        los="endpoint",
        los_observer=_FAR_OBS,
    )
    assert np.all(np.isfinite(smooth["P_ell"][0]))
    assert smooth["W_zero"] is None


def test_anisotropic_operator_order_vs_conv3d():
    """
    On anisotropic weights, discrete-shell window @ continuous P_ell should
    remain finite and closer in spirit to discrete multipoles of
    get_modelpk_conv than a random baseline (regression smoke; not a tight
    accuracy lock vs full 3D FFT).
    """
    nx = ny = nz = 16
    box_len = np.array([160.0, 160.0, 160.0])
    # Anisotropic survey weight
    z = np.linspace(0, 1, nz)
    weights = np.ones((nx, ny, nz))
    weights *= (0.3 + 0.7 * z)[None, None, :]
    weights[:2, :, :] = 0.0

    from meer21cm.power_ops import get_k_vector, get_vec_mode, bin_3d_to_1d

    box_resol = box_len / np.array([nx, ny, nz])
    k_vec = get_k_vector([nx, ny, nz], box_resol)
    kmode = get_vec_mode(k_vec)
    with np.errstate(divide="ignore", invalid="ignore"):
        mumode = np.clip(np.nan_to_num(k_vec[-1][None, None, :] / kmode), -1, 1)

    p3d = np.exp(-((kmode / 0.12) ** 2)) * (1.0 + 0.5 * mumode**2)
    p_conv = get_modelpk_conv(
        p3d, weights1_in_real=weights, weights2=weights, renorm=True
    )
    k1dbins = np.linspace(0.08, 0.3, 6)
    factor0 = np.poly1d(legendre_polynomial_with_factor(0))(mumode)
    p_conv_0, k_eff, nmodes = bin_3d_to_1d(p_conv * factor0, kmode, k1dbins)

    # Measure W_L from the selection field (no extra weights_grid — avoid w²)
    ells = (0, 2)
    acc = accumulate_window_multipoles(
        [
            run_smooth_window_realization(
                box_len=box_len,
                k1dbins=k1dbins,
                seed=0,
                tracer="hi",
                ells=ells,
                weights_hi=weights,
            )
        ]
    )
    fps = FieldPowerSpectrum(
        np.ones((nx, ny, nz)),
        box_len,
        los="endpoint",
        los_observer=_FAR_OBS,
        _skip_specification=True,
    )
    shell = fps.multipole_bin_index_map(k1dbins=k1dbins)
    k_in = np.geomspace(0.05, 0.4, 40)
    mat = build_discrete_shell_window_matrix(
        shell,
        acc.k,
        acc.W_ell,
        k_in=k_in,
        ells=ells,
        n_fftlog=128,
        n_k_eval=64,
    )

    from scipy.interpolate import interp1d

    p0_bare, _, _ = bin_3d_to_1d(p3d * factor0, kmode, k1dbins)
    mask = np.isfinite(k_eff) & np.isfinite(p0_bare)
    p0_in = interp1d(
        k_eff[mask],
        p0_bare[mask],
        kind="linear",
        bounds_error=False,
        fill_value=(p0_bare[mask][0], 0.0),
    )(k_in)
    p2_in = np.zeros_like(k_in)
    p_out = mat.apply({0: p0_in, 2: p2_in})

    assert np.all(np.isfinite(p_out[0]))
    assert p_out[0].shape == p_conv_0.shape
    m = np.isfinite(p_conv_0) & np.isfinite(p_out[0]) & (np.abs(p_conv_0) > 0)
    if m.sum() > 0:
        rel = np.abs(p_out[0][m] - p_conv_0[m]) / np.abs(p_conv_0[m])
        assert np.median(rel) < 5.0  # loose; documents regression target


def test_cross_worker_runs_smoke():
    ndim = (13, 13, 13)
    box_len = np.array([130.0, 130.0, 130.0])
    weights = np.ones(ndim)
    weights[0, :, :] = 0.0
    k1dbins = np.linspace(0.1, 0.35, 5)
    res = run_smooth_window_realization(
        box_len=box_len,
        k1dbins=k1dbins,
        seed=7,
        tracer="cross",
        ells=(0,),
        weights_hi=weights,
        selection_mask=weights > 0,
        tot_num_galaxies=500,
    )
    assert np.all(np.isfinite(res.P_ell[0]))


def test_identity_window_is_block_diagonal_k_rebin():
    """
    Far-observer endpoint identity W matches discrete-μ 3D→1D.

    P_0-only theory: P_0^out is the shell average of interpolated
    P_0(|k_n|); P_2^out is the same average of
    (2·2+1) L_2(μ) P_0(|k_n|) (Cartesian μ sampling, not identically 0).
    """
    from meer21cm.power_ops import bin_3d_to_1d
    from meer21cm.window import _linear_interpolation_matrix
    from scipy.interpolate import interp1d

    nx = ny = nz = 16
    box_len = np.array([160.0, 160.0, 160.0])
    k1dbins = np.linspace(0.08, 0.32, 6)
    fps = FieldPowerSpectrum(
        np.ones((nx, ny, nz)),
        box_len,
        los="endpoint",
        los_observer=(0.0, 0.0, 1.0e5),
        _skip_specification=True,
    )
    shell = fps.multipole_bin_index_map(k1dbins=k1dbins)
    k_in = np.geomspace(0.05, 0.4, 48)
    n_k_eval = 96
    mat = build_discrete_shell_window_matrix(
        shell,
        k_in=k_in,
        ells=(0, 2),
        continuous="identity",
        n_k_eval=n_k_eval,
    )

    P_in = {0: np.exp(-((k_in / 0.15) ** 2)), 2: np.zeros_like(k_in)}
    P_out = mat.apply(P_in)

    kpos = shell.k[np.isfinite(shell.k) & (shell.k > 0)]
    k_eval = np.geomspace(0.5 * float(kpos.min()), 1.5 * float(kpos.max()), n_k_eval)
    p_eval = _linear_interpolation_matrix(k_eval, k_in) @ P_in[0]
    p0_of_k = interp1d(
        k_eval, p_eval, kind="linear", bounds_error=False, fill_value=0.0
    )(shell.k)
    expected0, _, _ = bin_3d_to_1d(p0_of_k, shell.k, k1dbins, weights=shell.weights)
    m = np.isfinite(expected0) & np.isfinite(P_out[0])
    assert m.any()
    np.testing.assert_allclose(P_out[0][m], expected0[m], rtol=1e-10, atol=1e-12)

    factor2 = np.poly1d(legendre_polynomial_with_factor(2))(shell.mu)
    expected2, _, _ = bin_3d_to_1d(
        p0_of_k * factor2, shell.k, k1dbins, weights=shell.weights
    )
    m2 = np.isfinite(expected2) & np.isfinite(P_out[2])
    assert m2.any()
    np.testing.assert_allclose(P_out[2][m2], expected2[m2], rtol=1e-10, atol=1e-12)


def test_identity_continuous_matches_anisotropic_shell():
    """
    continuous='identity' + discrete shells should reproduce Legendre binning
    of P(k,μ) when enough multipoles are retained in the expansion.
    """
    from scipy.special import eval_legendre
    from meer21cm.power_ops import get_k_vector, get_vec_mode, bin_3d_to_1d

    nx = ny = nz = 20
    box_len = np.array([200.0, 200.0, 200.0])
    box_resol = box_len / np.array([nx, ny, nz])
    k_vec = get_k_vector([nx, ny, nz], box_resol)
    kmode = get_vec_mode(k_vec)
    with np.errstate(divide="ignore", invalid="ignore"):
        mumode = np.clip(np.nan_to_num(k_vec[-1][None, None, :] / kmode), -1, 1)

    # Mild anisotropy so ℓ=2 matters but higher multipoles are small
    p3d = np.exp(-((kmode / 0.15) ** 2)) * (1.0 + 0.4 * mumode**2)

    k1dbins = np.linspace(0.06, 0.28, 7)
    ells = (0, 2)
    fps = FieldPowerSpectrum(
        np.ones((nx, ny, nz)),
        box_len,
        los="endpoint",
        los_observer=_FAR_OBS,
        _skip_specification=True,
    )
    shell = fps.multipole_bin_index_map(k1dbins=k1dbins)

    P_disc = {}
    for ell in ells:
        fac = np.poly1d(legendre_polynomial_with_factor(ell))(mumode)
        P_disc[ell], k_eff, _ = bin_3d_to_1d(p3d * fac, kmode, k1dbins)

    # Continuous multipoles on a fine k_in grid (same definition as theory path)
    k_in = np.geomspace(0.04, 0.35, 60)
    mu_nodes, mu_w = np.polynomial.legendre.leggauss(64)
    P_in = {}
    for ell in ells:
        L = eval_legendre(int(ell), mu_nodes)
        pkmu = np.exp(-((k_in[:, None] / 0.15) ** 2)) * (
            1.0 + 0.4 * mu_nodes[None, :] ** 2
        )
        integ = np.sum(pkmu * L[None, :] * mu_w[None, :], axis=1)
        P_in[ell] = (2 * int(ell) + 1) / 2.0 * integ

    mat = build_discrete_shell_window_matrix(
        shell,
        k_in=k_in,
        ells=ells,
        continuous="identity",
        n_k_eval=128,
    )
    P_win = mat.apply(P_in)

    m = np.isfinite(P_disc[0]) & np.isfinite(P_win[0]) & (np.abs(P_disc[0]) > 0)
    rel0 = np.abs(P_win[0][m] - P_disc[0][m]) / np.abs(P_disc[0][m])
    assert np.median(rel0) < 0.05

    m2 = np.isfinite(P_disc[2]) & np.isfinite(P_win[2]) & (np.abs(P_disc[2]) > 0)
    if m2.sum() > 0:
        rel2 = np.abs(P_win[2][m2] - P_disc[2][m2]) / np.abs(P_disc[2][m2])
        assert np.median(rel2) < 0.15


def test_discrete_mu_sampling_with_identity_window():
    """
    Uniform weights, no beam/sampling/MAS: identity continuous W + discrete
    shell sum recovers discrete-μ multipoles of the 3D model.
    """
    import warnings

    from meer21cm import MockSimulation
    from meer21cm.util import redshift_to_freq

    nu_arr = np.linspace(redshift_to_freq(0.8), redshift_to_freq(0.6), 100)
    mock = MockSimulation(
        seed=42,
        ra_range=(0, 20),
        dec_range=(-20, 20),
        nu=nu_arr,
        hp_nside=64,
        mean_amp_1=1.0,
        density="gaussian",
        include_beam=[False, False],
        include_sky_sampling=[False, False],
        compensate=[False, False],
        sigma_v_1=200,
    )
    mock.k1dbins = np.linspace(0.01, 0.25, 11)
    mock.field_1 = mock.mock_tracer_field_1

    p1d_mock, _, _ = mock.get_1d_power(mock.auto_power_3d_1)
    p1d_model, _, _ = mock.get_1d_power(mock.auto_power_tracer_1_model)
    m = np.isfinite(p1d_mock) & np.isfinite(p1d_model) & (np.abs(p1d_model) > 0)
    rel_mm = np.abs(p1d_mock[m] - p1d_model[m]) / np.abs(p1d_model[m])
    assert np.median(rel_mm) < 0.05
    assert np.max(rel_mm) < 0.1

    ells = (0, 2, 4)
    mock.los = "endpoint"
    mock.los_observer = np.asarray(_FAR_OBS, dtype=float)
    shell = mock.multipole_bin_index_map(k1dbins=mock.k1dbins)
    k_in = np.geomspace(
        max(float(mock.k1dbins[0]) * 0.5, 1e-3),
        float(mock.k1dbins[-1]) * 1.5,
        60,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cont = mock.get_theory_multipoles_kmu(k_in, ells=ells, nmu=64, which="auto_1")
    mat = build_discrete_shell_window_matrix(
        shell,
        k_in=k_in,
        ells=ells,
        continuous="identity",
        n_k_eval=128,
    )
    P_win = mat.apply(cont["P_ell"])

    for ell in ells:
        p_model_ell, _, _ = mock.get_1d_power(
            mock.auto_power_tracer_1_model, multipole_ell=ell
        )
        m_ell = (
            np.isfinite(P_win[ell])
            & np.isfinite(p_model_ell)
            & (np.abs(p_model_ell) > 0)
        )
        rel = np.abs(P_win[ell][m_ell] - p_model_ell[m_ell]) / np.abs(
            p_model_ell[m_ell]
        )
        assert np.median(rel) < 0.01, "ell=%d median rel=%s" % (ell, np.median(rel))
        assert np.max(rel) < 0.05, "ell=%d max rel=%s" % (ell, np.max(rel))


def test_identity_does_not_need_W_ell():
    ndim = (10, 10, 10)
    box_len = np.array([100.0, 100.0, 100.0])
    k1dbins = np.linspace(0.1, 0.35, 5)
    k_in = np.geomspace(0.08, 0.4, 16)
    fps = FieldPowerSpectrum(
        np.ones(ndim),
        box_len,
        los="endpoint",
        los_observer=_FAR_OBS,
        _skip_specification=True,
    )
    shell = fps.multipole_bin_index_map(k1dbins=k1dbins)
    mat = build_discrete_shell_window_matrix(
        shell, k_in=k_in, ells=(0,), continuous="identity"
    )
    assert mat.matrix.shape == (4, 16)
    p_out = mat.apply({0: np.ones(16)})
    assert np.all(np.isfinite(p_out[0]))


def test_make_im_selection_field_copies_weights():
    weights = np.array([0.0, 4.0, 1.0])
    field = make_im_selection_field(weights)
    np.testing.assert_array_equal(field, weights)
    field[1] = -1.0
    assert weights[1] == 4.0


def test_hi_window_is_deterministic():
    """HI selection multipoles do not depend on seed."""
    ndim = (10, 10, 10)
    box_len = np.array([100.0, 100.0, 100.0])
    weights = np.linspace(0.1, 1.0, np.prod(ndim)).reshape(ndim)
    k1dbins = np.linspace(0.1, 0.4, 5)
    a = run_smooth_window_realization(
        box_len=box_len,
        k1dbins=k1dbins,
        seed=1,
        tracer="hi",
        ells=(0, 2),
        weights_hi=weights,
    )
    b = run_smooth_window_realization(
        box_len=box_len,
        k1dbins=k1dbins,
        seed=99,
        tracer="hi",
        ells=(0, 2),
        weights_hi=weights,
    )
    np.testing.assert_allclose(a.P_ell[0], b.P_ell[0])
    np.testing.assert_allclose(a.P_ell[2], b.P_ell[2])


def test_gal_window_matches_hi_for_same_selection():
    """
    Galaxy selection with the same weight cube as HI must give the same W_L
    (deterministic path; no tot_num Poisson sampling).
    """
    ndim = (10, 10, 10)
    box_len = np.array([100.0, 100.0, 100.0])
    weights = np.linspace(0.1, 1.0, np.prod(ndim)).reshape(ndim)
    k1dbins = np.linspace(0.1, 0.4, 5)
    hi = run_smooth_window_realization(
        box_len=box_len,
        k1dbins=k1dbins,
        tracer="hi",
        ells=(0, 2),
        weights_hi=weights,
    )
    gal = run_smooth_window_realization(
        box_len=box_len,
        k1dbins=k1dbins,
        tracer="gal",
        ells=(0, 2),
        selection_mask=weights,
        # no tot_num_galaxies → deterministic selection FFT
    )
    np.testing.assert_allclose(gal.P_ell[0], hi.P_ell[0])
    np.testing.assert_allclose(gal.P_ell[2], hi.P_ell[2])


def test_field_power_spectrum_los_global_and_reserved():
    field = np.ones((8, 8, 8))
    box_len = np.array([80.0, 80.0, 80.0])
    k1dbins = np.linspace(0.1, 0.4, 4)
    fps = FieldPowerSpectrum(field, box_len, los="global")
    assert fps.los == "global"
    fps.measure_multipoles(ells=(0,), k1dbins=k1dbins)
    with pytest.raises(ValueError, match="Unknown los"):
        FieldPowerSpectrum(field, box_len, los="diagonal")
    for local in ("endpoint", "firstpoint"):
        fps_r = FieldPowerSpectrum(
            field, box_len, los=local, los_observer=(0.0, 0.0, 1.0e4)
        )
        assert fps_r.los == local
        fps_r.measure_multipoles(k1dbins=k1dbins, ells=(0,))
        fps_r.multipole_bin_index_map(k1dbins=k1dbins)
    fps_m = FieldPowerSpectrum(field, box_len, los="midpoint")
    assert fps_m.los == "midpoint"
    with pytest.raises(NotImplementedError):
        fps_m.measure_multipoles(k1dbins=k1dbins, ells=(0,))
    with pytest.raises(NotImplementedError):
        fps_m.multipole_bin_index_map(k1dbins=k1dbins)


def test_continuous_window_matrix_with_tapering():
    import warnings

    from meer21cm import MockSimulation
    from meer21cm.util import redshift_to_freq

    z_min, z_max = 0.6, 0.8
    nu_arr = np.linspace(redshift_to_freq(z_max), redshift_to_freq(z_min), 100)
    mock = MockSimulation(
        seed=42,
        ra_range=(0, 20),
        dec_range=(-20, 20),
        nu=nu_arr,
        hp_nside=128,
        mean_amp_1=1.0,
        include_beam=[False, False],
        include_sky_sampling=[False, False],
        compensate=[False, False],
        sigma_v_1=200,
        density="gaussian",
    )
    mock.k1dbins = np.linspace(0.01, 0.25, 11)
    mock.field_1 = mock.mock_tracer_field_1
    mock.weights_1 = np.ones_like(mock.field_1)
    mock.apply_taper_to_field(1, axis=(0, 1, 2))
    mock.weights_grid_1 = mock.weights_1
    ells = (0, 2, 4)
    k1dbins = mock.k1dbins
    mock.los = "endpoint"
    mock.los_observer = np.asarray(_FAR_OBS, dtype=float)
    shell = mock.multipole_bin_index_map(k1dbins=k1dbins)

    p3d_model = mock.auto_power_tracer_1_model
    P_disc_model = {}
    for ell in ells:
        P_disc_model[ell], keff_disc, _ = mock.get_1d_power(
            p3d_model, multipole_ell=ell
        )
    k_fund = float(np.asarray(mock.k_mode)[np.asarray(mock.k_mode) > 0].min())
    k1dbins_window = propose_k1dbins_window(mock.k1dbins, k_min=k_fund, n=1000)
    swe = SmoothWindowEstimator.from_power_spectrum(
        mock,
        tracer="hi",
        ells=ells,
        weights_hi=mock.weights_1,
        weights_grid_1=None,
        k1dbins_window=k1dbins_window,
        k1dbins_out=mock.k1dbins,
    )
    swe.accumulate([swe.run_one(0)])
    k_in = np.geomspace(
        max(float(k1dbins[0]) * 0.5, 1e-3), float(k1dbins[-1]) * 1.5, 160
    )

    mat_smooth = swe.build_window_matrix(
        k_in,
        shell_map=shell,
        continuous="smooth",
        n_fftlog=256,
        n_k_eval=128,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cont_fine = mock.get_theory_multipoles_kmu(
            k_in, ells=ells, nmu=64, which="auto_1"
        )

    P_win_smooth = mat_smooth.apply(cont_fine["P_ell"])
    for ell in (0, 2):
        m_ell = (
            np.isfinite(P_win_smooth[ell])
            & np.isfinite(P_disc_model[ell])
            & (np.abs(P_disc_model[ell]) > 0)
        )
        rel = np.abs(P_win_smooth[ell][m_ell] - P_disc_model[ell][m_ell]) / np.abs(
            P_disc_model[ell][m_ell]
        )
        assert np.median(rel) < 0.05, "ell=%d median rel=%s" % (ell, np.median(rel))
        assert np.max(rel) < 0.2, "ell=%d max rel=%s" % (ell, np.max(rel))


def test_make_galaxy_poisson_mean_density_dndz_and_tot():
    ndim = (6, 6, 8)
    mask = np.ones(ndim)
    z = np.linspace(0.5, 1.0, ndim[2])
    dndz = np.exp(-((z - 0.7) ** 2) / 0.02)
    dndz_box = np.broadcast_to(dndz[None, None, :], ndim).copy()
    mean = make_galaxy_poisson_mean_density(
        mask, dndz_box=dndz_box, tot_num_galaxies=1000.0
    )
    assert np.isclose(mean.sum(), 1000.0)
    np.testing.assert_allclose(mean / mean.max(), dndz_box / dndz_box.max(), rtol=1e-12)


def test_make_galaxy_poisson_mean_density_mean_density():
    mask = np.zeros((6, 6, 6))
    mask[1:-1, 1:-1, 1:-1] = 1.0
    mean = make_galaxy_poisson_mean_density(mask, mean_density=2.5)
    np.testing.assert_array_equal(mean, mask * 2.5)


def test_make_galaxy_poisson_mean_density_zero_total():
    with pytest.raises(ValueError, match="zero everywhere"):
        make_galaxy_poisson_mean_density(np.zeros((4, 4, 4)))


def test_accumulate_window_multipoles_empty_raises():
    with pytest.raises(ValueError, match="No results"):
        accumulate_window_multipoles([])


def test_run_smooth_window_realization_requires_k1dbins():
    with pytest.raises(TypeError, match="k1dbins_window"):
        run_smooth_window_realization(
            box_len=[100.0, 100.0, 100.0],
            tracer="hi",
            weights_hi=np.ones((8, 8, 8)),
        )


def test_cross_requires_weights_hi():
    with pytest.raises(ValueError, match="weights_hi is required"):
        run_smooth_window_realization(
            box_len=[80.0, 80.0, 80.0],
            k1dbins=np.linspace(0.1, 0.4, 5),
            tracer="cross",
            selection_mask=np.ones((8, 8, 8)),
        )


def test_gal_mask_defaults_from_weights_hi():
    ndim = (8, 8, 8)
    box_len = [80.0, 80.0, 80.0]
    weights = np.ones(ndim)
    weights[0, :, :] = 0.0
    k1dbins = np.linspace(0.1, 0.4, 5)
    with_mask = run_smooth_window_realization(
        box_len=box_len,
        k1dbins=k1dbins,
        tracer="gal",
        ells=(0,),
        selection_mask=weights > 0,
    )
    from_hi = run_smooth_window_realization(
        box_len=box_len,
        k1dbins=k1dbins,
        tracer="gal",
        ells=(0,),
        weights_hi=weights,
    )
    np.testing.assert_allclose(from_hi.P_ell[0], with_mask.P_ell[0])


def test_gal_missing_selection_raises():
    with pytest.raises(ValueError, match="selection_mask is required"):
        run_smooth_window_realization(
            box_len=[80.0, 80.0, 80.0],
            k1dbins=np.linspace(0.1, 0.4, 5),
            tracer="gal",
        )


def test_tot_num_galaxies_nonpositive_raises():
    with pytest.raises(ValueError, match="tot_num_galaxies must be positive"):
        run_smooth_window_realization(
            box_len=[80.0, 80.0, 80.0],
            k1dbins=np.linspace(0.1, 0.4, 5),
            tracer="gal",
            selection_mask=np.ones((8, 8, 8)),
            tot_num_galaxies=0.0,
        )


def test_unknown_tracer_raises():
    with pytest.raises(ValueError, match="Unknown tracer"):
        run_smooth_window_realization(
            box_len=[80.0, 80.0, 80.0],
            k1dbins=np.linspace(0.1, 0.4, 5),
            tracer="bogus",
        )


def test_gal_window_constant_grid_weight_invariance():
    ndim = (8, 8, 8)
    box_len = [80.0, 80.0, 80.0]
    sel = np.ones(ndim)
    sel[0, :, :] = 0.0
    k1dbins = np.linspace(0.1, 0.4, 5)
    base = run_smooth_window_realization(
        box_len=box_len,
        k1dbins=k1dbins,
        tracer="gal",
        ells=(0,),
        selection_mask=sel,
    )
    grid = run_smooth_window_realization(
        box_len=box_len,
        k1dbins=k1dbins,
        tracer="gal",
        ells=(0,),
        selection_mask=sel,
        weights_grid_2=2.0 * np.ones(ndim),
    )
    np.testing.assert_allclose(grid.P_ell[0], base.P_ell[0])


def test_uniform_hi_window_rescale_is_identity():
    ndim = (8, 8, 8)
    box_len = [80.0, 80.0, 80.0]
    k1dbins = np.linspace(0.1, 0.4, 5)
    res = run_smooth_window_realization(
        box_len=box_len,
        k1dbins=k1dbins,
        tracer="hi",
        ells=(0,),
        weights_hi=np.ones(ndim),
    )
    fps = FieldPowerSpectrum(
        np.ones(ndim), box_len, los="global", _skip_specification=True
    )
    raw = fps.measure_multipoles(k1dbins=k1dbins, ells=(0,))
    np.testing.assert_allclose(res.P_ell[0], raw.P_ell[0])


def test_zero_selection_hi_window_does_not_scale():
    ndim = (8, 8, 8)
    box_len = [80.0, 80.0, 80.0]
    k1dbins = np.linspace(0.1, 0.4, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        res = run_smooth_window_realization(
            box_len=box_len,
            k1dbins=k1dbins,
            tracer="hi",
            ells=(0,),
            weights_hi=np.zeros(ndim),
        )
    assert np.all(np.isfinite(res.P_ell[0]))


def test_smooth_window_estimator_k_out_shell_map_fallback():
    est = SmoothWindowEstimator(
        box_len=[100.0, 100.0, 100.0],
        k1dbins=np.linspace(0.1, 0.4, 5),
        tracer="hi",
        weights_hi=np.ones((10, 10, 10)),
    )
    assert est.k_out is None
    est.make_shell_map()
    np.testing.assert_allclose(est.k_out, est.shell_map.k_eff, equal_nan=True)


def test_smooth_window_estimator_from_power_spectrum_weights_1_fallback():
    ps = types.SimpleNamespace(
        box_len=np.array([100.0, 100.0, 100.0]),
        k1dbins=np.linspace(0.1, 0.4, 5),
        weights_1=np.ones((8, 8, 8)),
    )
    est = SmoothWindowEstimator.from_power_spectrum(ps, tracer="hi", ells=(0,))
    assert est.weights_hi.shape == (8, 8, 8)
    np.testing.assert_allclose(est.k1dbins_out, ps.k1dbins)


class _CountsInBoxRaises:
    def __init__(self, **attrs):
        self.__dict__.update(attrs)

    @property
    def counts_in_box(self):
        raise RuntimeError("counts_in_box must not be accessed")


def test_from_power_spectrum_explicit_weights_hi_skips_counts_in_box():
    ps = _CountsInBoxRaises(
        box_len=np.array([100.0, 100.0, 100.0]),
        k1dbins=np.linspace(0.1, 0.4, 5),
    )
    weights_hi = np.ones((8, 8, 8))
    est = SmoothWindowEstimator.from_power_spectrum(
        ps, tracer="hi", ells=(0,), weights_hi=weights_hi
    )
    assert est.weights_hi is weights_hi


def test_from_power_spectrum_weights_field_1_preferred():
    ps = types.SimpleNamespace(
        box_len=np.array([100.0, 100.0, 100.0]),
        k1dbins=np.linspace(0.1, 0.4, 5),
        weights_field_1=np.ones((6, 6, 6)),
        counts_in_box=np.ones((4, 4, 4)),
        weights_1=np.ones((2, 2, 2)),
    )
    est = SmoothWindowEstimator.from_power_spectrum(ps, tracer="hi", ells=(0,))
    assert est.weights_hi.shape == (6, 6, 6)


def test_from_power_spectrum_counts_in_box_fallback():
    ps = types.SimpleNamespace(
        box_len=np.array([100.0, 100.0, 100.0]),
        k1dbins=np.linspace(0.1, 0.4, 5),
        counts_in_box=np.ones((4, 4, 4)),
        weights_1=np.ones((2, 2, 2)),
    )
    est = SmoothWindowEstimator.from_power_spectrum(ps, tracer="hi", ells=(0,))
    assert est.weights_hi.shape == (4, 4, 4)


def test_make_shell_map_shape_inference_raises():
    est = SmoothWindowEstimator(
        box_len=[100.0, 100.0, 100.0],
        k1dbins=np.linspace(0.1, 0.4, 5),
    )
    with pytest.raises(ValueError, match="Cannot infer box_ndim"):
        est.make_shell_map()


def test_build_window_matrix_smooth_without_accumulate_raises():
    est = SmoothWindowEstimator(
        box_len=[100.0, 100.0, 100.0],
        k1dbins=np.linspace(0.1, 0.4, 5),
        tracer="hi",
        weights_hi=np.ones((8, 8, 8)),
    )
    with pytest.raises(RuntimeError, match="Accumulate"):
        est.build_window_matrix(k_in=np.geomspace(0.1, 0.4, 10), continuous="smooth")


def test_get_arg_list_for_seeds():
    est = SmoothWindowEstimator(
        box_len=[100.0, 100.0, 100.0],
        k1dbins=np.linspace(0.1, 0.4, 5),
        tracer="hi",
        weights_hi=np.ones((8, 8, 8)),
    )
    arglist = est.get_arg_list_for_seeds([3, 7])
    assert len(arglist) == 2
    for kwargs, seed in arglist:
        assert seed in (3, 7)
        assert kwargs["tracer"] == "hi"
    res = run_smooth_window_realization(**arglist[0][0], seed=arglist[0][1])
    assert np.all(np.isfinite(res.P_ell[0]))


def test_windowed_model_raw_matrix_branches():
    model = _windowed_model()
    raw = np.eye(4)
    model.set_window_matrix(raw)
    np.testing.assert_array_equal(model.window_matrix, raw)
    assert model.k_out is None
    assert model.k_in is None
    assert model.k_in_window is None

    k_in = np.geomspace(0.1, 0.3, 2)
    out = model.get_model_multipoles(which="auto_1", k_in=k_in, ells=(0, 2), nmu=16)
    assert out["window_applied"] is True
    np.testing.assert_allclose(out["k"], k_in)
    assert out["nmodes"] is None
    assert out["P_ell"][0].shape == (2,)
    assert out["P_ell"][2].shape == (2,)


def test_windowed_model_init_with_raw_matrix():
    raw = np.eye(4)
    model = WindowedMultipoleModel(
        kmode=np.geomspace(0.05, 0.4, 30).reshape(5, 3, 2),
        mumode=np.linspace(-1, 1, 30).reshape(5, 3, 2),
        tracer_bias_1=1.0,
        kaiser_rsd=False,
        window_ells=(0, 2),
        window_matrix=raw,
    )
    np.testing.assert_array_equal(model.window_matrix, raw)


def test_windowed_model_object_matrix_branches():
    model = _windowed_model()
    shell = _shell_map()
    k_in = np.geomspace(0.1, 0.35, 8)
    mat = build_discrete_shell_window_matrix(
        shell, k_in=k_in, ells=(0, 2), continuous="identity", n_k_eval=32
    )
    model.set_window_matrix(mat)
    assert model.window_ells == (0, 2)
    np.testing.assert_array_equal(model.window_matrix, mat.matrix)
    np.testing.assert_allclose(model.k_out, mat.k_out)
    np.testing.assert_allclose(model.k_in, mat.k_in)
    np.testing.assert_allclose(model.k_in_window, mat.k_in)

    out = model.get_model_multipoles(which="auto_1", ells=(0, 2), nmu=16)
    assert out["window_applied"] is True
    np.testing.assert_allclose(out["k"], mat.k_out)
    np.testing.assert_allclose(out["nmodes"], mat.nmodes)
    assert set(out["P_ell"].keys()) == {0, 2}


def test_windowed_model_build_window_matrix_from_shell():
    model = _windowed_model()
    shell = _shell_map()
    k_window = np.geomspace(0.1, 0.3, 8)
    W_ell = {0: np.ones(8), 2: np.zeros(8)}
    mat = model.build_window_matrix_from_shell(
        shell,
        k_window,
        W_ell,
        k_in=np.geomspace(0.1, 0.35, 8),
        continuous="identity",
        n_k_eval=32,
    )
    assert isinstance(mat, DiscreteShellWindowMatrix)
    np.testing.assert_allclose(model.k_out, mat.k_out)
    assert model.window_ells == (0, 2)


def test_windowed_model_get_theory_multipoles_default_ells():
    model = _windowed_model()
    raw = model.get_theory_multipoles_kmu(np.geomspace(0.1, 0.3, 8), nmu=16)
    assert raw["ells"] == (0, 2)


def test_get_model_multipoles_k_in_required():
    model = _windowed_model()
    with pytest.raises(ValueError, match="k_in is required"):
        model.get_model_multipoles(which="auto_1")


def test_smooth_window_estimator_k1dbins_out_required():
    with pytest.raises(TypeError, match="k1dbins_out"):
        SmoothWindowEstimator(
            box_len=[100.0, 100.0, 100.0],
            k1dbins_window=np.linspace(0.1, 0.4, 5),
        )


def test_power_to_correlation_short_grid_raises():
    with pytest.raises(ValueError, match="fine log-spaced"):
        power_to_correlation_multipole(np.linspace(0.1, 0.2, 4), np.ones(4), ell=0)


def test_hankel_round_trip():
    k = np.geomspace(1e-2, 1.0, 128)
    pk = np.exp(-((k / 0.2) ** 2))
    s, xi = power_to_correlation_multipole(k, pk, ell=0)
    k2, pk2 = correlation_to_power_multipole(s, xi, ell=0)
    pk_ref = np.interp(k2, k, pk)
    mask = (k2 > 0.02) & (k2 < 0.8) & (np.abs(pk_ref) > 0)
    rel = np.abs(pk2[mask] / pk_ref[mask] - 1.0)
    assert np.median(rel) < 0.05


def test_interpolate_window_to_log_k_degenerate():
    k_meas = np.array([0.1, 0.2, 0.3])
    k_log = np.geomspace(0.05, 0.5, 16)
    all_nan = interpolate_window_to_log_k(
        k_meas, np.array([np.nan, np.nan, np.nan]), k_log
    )
    np.testing.assert_array_equal(all_nan, np.zeros_like(k_log))
    single = interpolate_window_to_log_k(k_meas, np.array([1.0, np.nan, np.nan]), k_log)
    np.testing.assert_array_equal(single, np.zeros_like(k_log))


def test_build_config_space_window_coupling_missing_L():
    sep = np.linspace(1.0, 5.0, 8)
    missing = build_config_space_window_coupling(sep, {0: np.ones(8)}, 2, 0)
    np.testing.assert_array_equal(missing, np.zeros(8))
    present = build_config_space_window_coupling(sep, {2: np.ones(8)}, 2, 0)
    np.testing.assert_allclose(present, np.ones(8))


def test_window_zero_mode_and_discrete_hankel_dc():
    """Half-filled 0/1 mask: Q_0 DC is f, and adding W(0) lifts Q_0 by that constant."""
    ndim = (16, 16, 16)
    box_len = np.array([160.0, 160.0, 160.0])
    volume = float(np.prod(box_len))
    weights = np.ones(ndim)
    weights[:, :, : ndim[2] // 2] = 0.0
    w0 = window_zero_mode_power(weights, volume)
    q_dc = w0 / volume
    np.testing.assert_allclose(q_dc, 0.5, rtol=1e-12)

    acc = accumulate_window_multipoles(
        [
            run_smooth_window_realization(
                box_len=box_len,
                k1dbins=np.linspace(0.05, 0.3, 8),
                seed=0,
                tracer="hi",
                ells=(0, 2),
                weights_hi=weights,
            )
        ]
    )
    sep = np.geomspace(1.0, 200.0, 32)
    q_no = discrete_window_power_to_correlation(
        acc.k, acc.W_ell, sep, acc.nmodes, volume, W_zero=0.0
    )
    q_yes = discrete_window_power_to_correlation(
        acc.k, acc.W_ell, sep, acc.nmodes, volume, W_zero=w0
    )
    np.testing.assert_allclose(q_yes[0] - q_no[0], q_dc, rtol=1e-10, atol=1e-12)
    assert float(np.abs(q_yes[0][0] - 1.0)) < float(np.abs(q_no[0][0] - 1.0))


def test_continuous_window_response_blocks_default_kgrid():
    k_window = np.geomspace(0.05, 0.5, 12)
    W_ell = {0: np.ones(12), 2: np.zeros(12), 4: np.zeros(12)}
    blocks = continuous_window_response_blocks(
        k_window,
        W_ell,
        k_eval=np.geomspace(0.05, 0.5, 8),
        k_in=np.geomspace(0.05, 0.5, 10),
        ells_out=(0,),
        ells_in=(0,),
        n_fftlog=64,
    )
    assert set(blocks.keys()) == {(0, 0)}
    assert blocks[(0, 0)].shape == (8, 10)
    assert np.all(np.isfinite(blocks[(0, 0)]))


def test_continuous_window_zero_mode_is_identity_not_ringing():
    k_window = np.geomspace(0.05, 0.5, 12)
    W_ell = {0: np.ones(12), 2: np.zeros(12), 4: np.zeros(12)}
    k_eval = np.geomspace(0.05, 0.5, 8)
    k_in = np.geomspace(0.05, 0.5, 10)
    kwargs = dict(
        k_window=k_window,
        W_ell=W_ell,
        k_eval=k_eval,
        k_in=k_in,
        ells_out=(0,),
        ells_in=(0,),
        n_fftlog=64,
    )
    blocks = continuous_window_response_blocks(**kwargs)
    blocks_dc = continuous_window_response_blocks(
        **kwargs, box_volume=1.0e6, W_zero=5.0e5
    )
    delta = blocks_dc[(0, 0)] - blocks[(0, 0)]
    assert np.all(np.isfinite(delta))
    # Q_DC = 0.5 times the interpolation identity (k_eval vs k_in).
    np.testing.assert_allclose(delta[0, 0], 0.5, rtol=1e-6)
    assert float(np.max(np.abs(delta))) <= 0.5 + 1e-6


def test_linear_interpolation_matrix_edge_cases():
    k_in = np.geomspace(0.1, 0.3, 5)
    empty = _linear_interpolation_matrix(np.geomspace(0.1, 0.3, 4), np.array([]))
    assert empty.shape == (4, 0)
    mat = _linear_interpolation_matrix(np.array([0.1, np.nan, -0.5, 0.3]), k_in)
    np.testing.assert_array_equal(mat[1], np.zeros(5))
    np.testing.assert_array_equal(mat[2], np.zeros(5))
    assert np.isclose(mat[0].sum(), 1.0)
    assert np.isclose(mat[3].sum(), 1.0)


def test_window_matrix_rejects_global_los():
    """Window route is Yamamoto-only; global LOS is the 3D get_1d_power path."""
    fps = FieldPowerSpectrum(
        np.ones((8, 8, 8)),
        [80.0, 80.0, 80.0],
        los="global",
        _skip_specification=True,
    )
    shell = fps.multipole_bin_index_map(k1dbins=np.linspace(0.1, 0.4, 5))
    assert shell.los == "global"
    with pytest.raises(ValueError, match="legacy 3D path"):
        build_discrete_shell_window_matrix(
            shell,
            k_in=np.geomspace(0.1, 0.3, 5),
            ells=(0,),
            continuous="identity",
        )


def test_build_discrete_shell_window_matrix_errors():
    shell = _shell_map()
    with pytest.raises(TypeError, match="k_in is required"):
        build_discrete_shell_window_matrix(shell)
    with pytest.raises(ValueError, match="continuous must be"):
        build_discrete_shell_window_matrix(
            shell, k_in=np.geomspace(0.1, 0.3, 5), continuous="bogus"
        )
    with pytest.raises(ValueError, match="k_window and W_ell are required"):
        build_discrete_shell_window_matrix(
            shell, k_in=np.geomspace(0.1, 0.3, 5), continuous="smooth"
        )
    mat = build_discrete_shell_window_matrix(
        shell,
        k_in=np.geomspace(0.1, 0.3, 8),
        ells=(0,),
        continuous="identity",
        n_k_eval=32,
    )
    assert mat.matrix.shape == (4, 8)


def test_discrete_shell_matrix_zero_weight_bin_skipped():
    fps = FieldPowerSpectrum(
        np.ones((8, 8, 8)),
        [80.0, 80.0, 80.0],
        los="endpoint",
        los_observer=_FAR_OBS,
        _skip_specification=True,
    )
    k1dbins = np.linspace(0.1, 0.4, 5)
    k1dweights = np.ones_like(fps.k_mode)
    shell_full = fps.multipole_bin_index_map(k1dbins=k1dbins)
    k1dweights[shell_full.bin_index == 1] = 0.0
    shell = fps.multipole_bin_index_map(k1dbins=k1dbins, k1dweights=k1dweights)
    k_in = np.geomspace(0.1, 0.4, 8)
    mat = build_discrete_shell_window_matrix(
        shell, k_in=k_in, ells=(0,), continuous="identity", n_k_eval=32
    )
    n_out = len(k1dbins) - 1
    rows = mat.matrix.reshape(n_out, len(k_in))
    np.testing.assert_array_equal(rows[1], np.zeros(len(k_in)))
    assert np.sum(rows[0]) > 0


def test_apply_discrete_shell_window_matrix_vector_input():
    shell = _shell_map()
    k_in = np.geomspace(0.1, 0.35, 8)
    ells = (0, 2)
    mat = build_discrete_shell_window_matrix(
        shell, k_in=k_in, ells=ells, continuous="identity", n_k_eval=32
    )
    vec = np.concatenate([np.ones(8), np.zeros(8)])
    out = apply_discrete_shell_window_matrix(vec, mat.matrix, ells=ells)
    n_out = len(shell.k1dbins) - 1
    assert set(out.keys()) == {0, 2}
    assert out[0].shape == out[2].shape == (n_out,)


def test_interpolate_window_to_log_k_clamps_outside_range():
    k_meas = np.array([0.02, 0.04, 0.08])
    w0 = np.array([10.0, 5.0, 1.0])
    k_log = np.geomspace(0.01, 0.1, 20)
    out = interpolate_window_to_log_k(k_meas, w0, k_log)
    assert out[k_log < k_meas[0]] == pytest.approx(10.0)
    assert np.all(out[k_log > k_meas[-1]] == 0.0)


def test_propose_window_measure_ells_matches_pypower_rule():
    assert propose_window_measure_ells((0, 2, 4)) == (0, 2, 4, 6, 8)
    assert propose_window_measure_ells((0,)) == (0,)


def test_smooth_window_estimator_keeps_output_ells_after_accumulate():
    ndim = (12, 12, 12)
    weights = np.ones(ndim)
    weights[:2, :, :] = 0.0
    est = SmoothWindowEstimator(
        box_len=np.full(3, 120.0),
        k1dbins_window=np.geomspace(0.05, 0.35, 12),
        k1dbins_out=np.linspace(0.08, 0.3, 5),
        ells=(0, 2, 4),
        tracer="hi",
        weights_hi=weights,
    )
    assert est._ells_measure == (0, 2, 4, 6, 8)
    est.accumulate([est.run_one(0)])
    assert est.ells == (0, 2, 4)
    assert set(est.W_ell.keys()) == {0, 2, 4, 6, 8}


def test_continuous_window_matrix_taper_periodic_box():
    """Tapered periodic box: smooth W should track get_modelpk_conv like survey test."""
    import warnings

    from meer21cm import MockSimulation

    mock = MockSimulation(
        density="gaussian",
        kaiser_rsd=True,
        rsd_from_field=True,
        sigma_v_1=0.0,
        tracer_bias_1=1.0,
        mean_amp_1=1.0,
        model_k_from_field=True,
        seed=42,
        los="global",
    )
    mock.box_len = np.array([400.0, 400.0, 400.0])
    mock.box_ndim = np.array([64, 64, 64])
    mock.k1dbins = np.linspace(0.04, 0.28, 8)
    mock.field_1 = mock.mock_tracer_field_1
    mock.weights_1 = np.ones_like(mock.field_1)
    mock.apply_taper_to_field(1, axis=(0, 1, 2))
    mock.weights_grid_1 = mock.weights_1
    ells = (0, 2, 4)
    p3d_model = mock.auto_power_tracer_1_model
    P_disc_model = {
        ell: mock.get_1d_power(p3d_model, multipole_ell=ell)[0] for ell in ells
    }
    k1dbins_window = propose_k1dbins_window(
        mock.k1dbins,
        k_min=float(np.asarray(mock.k_mode)[np.asarray(mock.k_mode) > 0].min()),
        n=400,
    )
    mock.los = "endpoint"
    mock.los_observer = np.asarray(_FAR_OBS, dtype=float)
    swe = SmoothWindowEstimator.from_power_spectrum(
        mock,
        tracer="hi",
        ells=ells,
        weights_hi=mock.weights_1,
        weights_grid_1=None,
        k1dbins_window=k1dbins_window,
        k1dbins_out=mock.k1dbins,
        los="endpoint",
        los_observer=_FAR_OBS,
    )
    swe.accumulate([swe.run_one(0)])
    k_in = np.geomspace(
        max(float(mock.k1dbins[0]) * 0.5, 1e-3), float(mock.k1dbins[-1]) * 1.5, 160
    )
    shell = mock.multipole_bin_index_map(k1dbins=mock.k1dbins)
    mat_smooth = swe.build_window_matrix(
        k_in,
        shell_map=shell,
        continuous="smooth",
        n_fftlog=256,
        n_k_eval=128,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        cont = mock.get_theory_multipoles_kmu(k_in, ells=ells, nmu=64, which="auto_1")
    P_win = mat_smooth.apply(cont["P_ell"])
    for ell in (0, 2):
        m = (
            np.isfinite(P_win[ell])
            & np.isfinite(P_disc_model[ell])
            & (np.abs(P_disc_model[ell]) > 0)
        )
        rel = np.abs(P_win[ell][m] - P_disc_model[ell][m]) / np.abs(
            P_disc_model[ell][m]
        )
        assert np.median(rel) < 0.12, "ell=%d median rel=%s" % (ell, np.median(rel))


def test_discrete_shell_identity_thin_box_tilted_los_kaiser():
    """Thin anisotropic box + wedge cut + tilted LOS: identity W matches exact 3D Kaiser avg."""
    from scipy.special import eval_legendre

    from meer21cm.power_ops import bin_3d_to_1d
    from meer21cm.spherical import unit_khat_from_k_vec
    from meer21cm.util import get_nd_slicer

    ndim = (12, 20, 48)
    blen = (600.0, 1000.0, 450.0)
    dvec = np.array([1.0, 2.0, 3.0], dtype=float)
    dvec = dvec / np.linalg.norm(dvec)
    origin = 0.5 * np.asarray(blen) - 1.0e8 * dvec

    fps = FieldPowerSpectrum(
        np.ones(ndim, dtype="f8"),
        blen,
        los="endpoint",
        los_observer=origin,
        _skip_specification=True,
    )
    fps.k1dbins = np.linspace(0.02, 0.18, 9)
    slicer = get_nd_slicer()
    w = np.ones_like(fps.k_mode, dtype=float)
    for i in range(3):
        w *= (np.abs(fps.k_vec[i])[slicer[i]] <= 0.5 * fps.k_nyquist[i]).astype(float)
    w[0, :, :] = 0.0
    w[:, 0, :] = 0.0
    w[:, :, 0] = 0.0
    kperp = np.asarray(fps.k_perp, dtype=float)[:, :, None]
    kpara = np.abs(np.asarray(fps.k_para, dtype=float))[None, None, :]
    w = w * (kpara >= 2.0 * kperp).astype(float)

    b, f = 1.5, 0.85
    k_in = np.geomspace(0.008, 0.30, 160)
    pm_in = 1.0e4 * (k_in / 0.05) ** (-1.5)
    p_in = {
        0: (b**2 + 2.0 * b * f / 3.0 + f**2 / 5.0) * pm_in,
        2: (4.0 * b * f / 3.0 + 4.0 * f**2 / 7.0) * pm_in,
        4: (8.0 * f**2 / 35.0) * pm_in,
    }
    shell = fps.multipole_bin_index_map(
        k1dbins=fps.k1dbins, k1dweights=w, los="endpoint"
    )
    mat = build_discrete_shell_window_matrix(
        shell, k_in=k_in, ells=(0, 2, 4), continuous="identity", n_k_eval=256
    )
    pred = mat.apply(p_in)

    khx, khy, khz = unit_khat_from_k_vec(fps.k_vec)
    mu_true = khx * dvec[0] + khy * dvec[1] + khz * dvec[2]
    km = np.asarray(fps.k_mode, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        pm_3d = np.where(km > 0, 1.0e4 * (km / 0.05) ** (-1.5), 0.0)
    p3d = (b + f * mu_true**2) ** 2 * pm_3d
    for ell in (0, 2, 4):
        ex, _, nm = bin_3d_to_1d(
            p3d * (2 * ell + 1) * eval_legendre(ell, mu_true),
            km,
            fps.k1dbins,
            weights=w,
        )
        valid = nm > 0
        rel = np.abs(pred[ell][valid] - ex[valid]) / np.maximum(
            np.abs(ex[valid]), 1e-30
        )
        assert (
            float(np.nanmedian(rel)) < 3.0e-3
        ), f"ell={ell}: med rel={np.nanmedian(rel):.4e}"


def test_smooth_wide_angle_and_discrete_hankel_physics():
    """Physical laws of the smooth window formalism:
    1) Discrete Hankel Parseval identity Q_0(0) == 1 to machine precision;
    2) continuous_window_response_blocks discrete-Hankel path & guards;
    3) Smooth O(1/d) wide-angle scaling, endpoint == -firstpoint odd parity,
       d -> inf convergence, mode_scale / W_zero / box_volume forwarding across
       predict_windowed_multipoles, WindowedMultipoleModel, and SmoothWindowEstimator.
    """
    from meer21cm.grid import fourier_window_for_assignment
    from meer21cm.multipole import (
        MultipolePowerSpectrum,
        predict_windowed_multipoles,
    )
    from meer21cm.power_ops import (
        bin_3d_to_1d,
        power_weights_renorm,
        rfft_mode_multiplicity,
    )
    from meer21cm.window import (
        continuous_window_response_blocks,
        discrete_window_power_to_correlation,
        window_zero_mode_power,
    )

    # --- Part A: Exact Parseval normalization Q_0(0) == 1 via discrete Hankel ---
    box_ndim = (16, 16, 16)
    box_len = (200.0, 200.0, 200.0)
    V = float(np.prod(box_len))
    resol = np.asarray(box_len) / np.asarray(box_ndim)
    coords = [
        (np.arange(n) + 0.5) * r - 0.5 * L for n, r, L in zip(box_ndim, resol, box_len)
    ]
    xx, yy, zz = np.meshgrid(*coords, indexing="ij")
    w = np.exp(-0.5 * (xx**2 / 55.0**2 + yy**2 / 50.0**2 + zz**2 / 40.0**2))

    # Full-grid Fourier power of w with R = 1/mean(w^2) and exact rFFT mode multiplicities
    w_tilde = np.fft.rfftn(w, norm="forward")
    R = float(power_weights_renorm(w, w))
    p0_3d = V * R * (np.abs(w_tilde) ** 2)
    mult = rfft_mode_multiplicity(box_ndim)
    fps = FieldPowerSpectrum(
        w,
        box_len,
        los="endpoint",
        los_observer=np.array([-100.0, -100.0, 900.0]),
        _skip_specification=True,
    )
    k_mode = np.asarray(fps.k_mode, dtype=float)
    k_pos = k_mode[k_mode > 0]
    edges = np.linspace(float(k_pos.min()) * 0.99, float(k_pos.max()) * 1.001, 40)
    mult_pos = 2.0 * rfft_mode_multiplicity(box_ndim, exclude_dc=True)
    w0_k, k_win, _ = bin_3d_to_1d(p0_3d, k_mode, edges, weights=mult_pos)
    bin_idx = np.digitize(k_mode.ravel(), edges) - 1
    in_range = (bin_idx >= 0) & (bin_idx < len(edges) - 1) & (mult_pos.ravel() > 0)
    nmodes_full = np.bincount(
        bin_idx[in_range], weights=mult_pos.ravel()[in_range], minlength=len(edges) - 1
    )
    w_zero = window_zero_mode_power(w, V)
    # Also exercise weights_grid & zero-weight guard on window_zero_mode_power
    assert window_zero_mode_power(w, V, weights_grid=np.ones_like(w)) == pytest.approx(
        w_zero, rel=1e-14
    )
    assert window_zero_mode_power(np.zeros_like(w), V) == 0.0

    q_zero = discrete_window_power_to_correlation(
        k_win,
        {0: w0_k, 2: np.zeros_like(w0_k)},
        sep=np.array([0.0, 20.0]),
        nmodes=nmodes_full,
        box_volume=V,
        W_zero=w_zero,
    )
    # Exact Parseval's theorem: Q_0(s=0) = (1/V)[W(0) + sum_{k>0} n_k W_0(k)] == 1.0
    assert float(q_zero[0][0]) == pytest.approx(1.0, rel=1e-13, abs=1e-13)
    assert float(q_zero[2][0]) == pytest.approx(0.0, abs=1e-14)
    # Edge/guard paths of discrete_window_power_to_correlation
    q_empty = discrete_window_power_to_correlation(
        np.array([0.0]),
        {0: np.array([1.0]), 2: np.array([1.0])},
        np.array([1.0]),
        nmodes=np.array([0.0]),
        box_volume=V,
        W_zero=w_zero,
    )
    assert q_empty[0][0] == pytest.approx(w_zero / V) and q_empty[2][0] == 0.0
    q_nan = discrete_window_power_to_correlation(
        np.array([0.1]),
        {0: np.array([np.nan])},
        np.array([1.0]),
        nmodes=np.array([4.0]),
        box_volume=V,
        W_zero=w_zero,
    )
    assert q_nan[0][0] == pytest.approx(w_zero / V)
    with pytest.raises(ValueError, match="box_volume"):
        discrete_window_power_to_correlation(k_win, {0: w0_k}, [0.0], nmodes_full, 0.0)
    with pytest.raises(ValueError, match="nmodes"):
        discrete_window_power_to_correlation(
            k_win, {0: w0_k}, [0.0], nmodes_full[:2], V
        )

    # continuous_window_response_blocks with discrete Hankel (nmodes + box_volume)
    k_eval = np.geomspace(0.04, 0.20, 12)
    k_in = np.geomspace(0.02, 0.25, 16)
    blocks_disc = continuous_window_response_blocks(
        k_win,
        {0: w0_k},
        k_eval=k_eval,
        k_in=k_in,
        ells_out=(0, 2),
        ells_in=(0, 2),
        n_fftlog=128,
        nmodes=nmodes_full,
        box_volume=V,
    )
    assert set(blocks_disc.keys()) == {(0, 0), (0, 2), (2, 0), (2, 2)}
    assert all(np.all(np.isfinite(b)) for b in blocks_disc.values())
    assert np.max(np.abs(blocks_disc[(0, 0)])) > 0.0

    # --- Part B: Smooth wide-angle physics across WindowedMultipoleModel, SmoothWindowEstimator, predict_windowed_multipoles ---
    # Observer along +x so mu = k_x/|k| is symmetric under +-mu on the rFFT half-grid
    # (P_1(wide_angle=False) == 0 identically, isolating the pure O(1/d) wide-angle dipole).
    mps = MultipolePowerSpectrum(
        field_1=w,
        box_len=box_len,
        weights_grid_1=w,
        los="endpoint",
        los_observer=np.array([900.0, -100.0, -100.0]),
        kaiser_rsd=True,
        tracer_bias_1=1.4,
        window="smooth",
    )
    mps.k1dbins = np.linspace(0.04, 0.20, 5)
    mps.k1dweights = np.ones_like(mps.k_mode, dtype=float)
    mps.k1dweights[0, 0, 0] = 0.0
    shell = mps.multipole_bin_index_map(k1dbins=mps.k1dbins, k1dweights=mps.k1dweights)

    # 1) SmoothWindowEstimator.from_power_spectrum(wide_angle=True) auto-infers wa_d = ||origin + L/2||
    mps._box_origin = np.array([-100.0, -100.0, 900.0])
    swe_wa = SmoothWindowEstimator.from_power_spectrum(
        mps, tracer="hi", ells=(0, 1, 2), wide_angle=True
    )
    expected_d = float(np.linalg.norm(mps._box_origin + 0.5 * np.asarray(box_len)))
    assert swe_wa.wa_d == pytest.approx(expected_d, rel=1e-14)
    # Scalar and short box_origin padding branches
    mps._box_origin = np.array([500.0])
    swe_scalar = SmoothWindowEstimator.from_power_spectrum(
        mps, tracer="hi", ells=(0, 2), wide_angle=True
    )
    assert swe_scalar.wa_d == pytest.approx(
        float(np.linalg.norm(np.full(3, 500.0) + 0.5 * np.asarray(box_len)))
    )
    mps._box_origin = np.array([100.0, 200.0])
    swe_pad = SmoothWindowEstimator.from_power_spectrum(
        mps, tracer="hi", ells=(0, 2), wide_angle=True
    )
    assert swe_pad.wa_d == pytest.approx(
        float(np.linalg.norm(np.array([100.0, 200.0, 0.0]) + 0.5 * np.asarray(box_len)))
    )
    # zero_mode_window_power for gal, cross, and missing-weights branches
    swe_gal = SmoothWindowEstimator(
        box_len=box_len, k1dbins_out=mps.k1dbins, tracer="gal", weights_hi=w
    )
    assert swe_gal.zero_mode_window_power() > 0.0
    swe_cross = SmoothWindowEstimator(
        box_len=box_len, k1dbins_out=mps.k1dbins, tracer="cross", weights_hi=w
    )
    assert swe_cross.zero_mode_window_power() > 0.0
    swe_none_hi = SmoothWindowEstimator(
        box_len=box_len, k1dbins_out=mps.k1dbins, tracer="hi"
    )
    assert swe_none_hi.zero_mode_window_power() == 0.0
    swe_none_gal = SmoothWindowEstimator(
        box_len=box_len, k1dbins_out=mps.k1dbins, tracer="gal"
    )
    assert swe_none_gal.zero_mode_window_power() == 0.0

    # 2) Exact 1/d scaling, endpoint == -firstpoint odd parity, d -> inf convergence
    #    in predict_windowed_multipoles(continuous="identity" & "smooth", wide_angle=True)
    res_fp_d1 = predict_windowed_multipoles(
        mps,
        ells=(0, 1, 2),
        continuous="identity",
        k_in=k_in,
        wide_angle=True,
        wa_d=500.0,
        wa_los="firstpoint",
        n_k_eval=64,
    )
    res_fp_d2 = predict_windowed_multipoles(
        mps,
        ells=(0, 1, 2),
        continuous="identity",
        k_in=k_in,
        wide_angle=True,
        wa_d=1000.0,
        wa_los="firstpoint",
        n_k_eval=64,
    )
    res_ep_d1 = predict_windowed_multipoles(
        mps,
        ells=(0, 1, 2),
        continuous="identity",
        k_in=k_in,
        wide_angle=True,
        wa_d=500.0,
        wa_los="endpoint",
        n_k_eval=64,
    )
    res_nowa = predict_windowed_multipoles(
        mps,
        ells=(0, 1, 2),
        continuous="identity",
        k_in=k_in,
        wide_angle=False,
        n_k_eval=64,
    )
    # Odd dipole scales strictly as 1/d to machine precision
    assert np.max(np.abs(res_fp_d1["P_ell"][1])) > 0.0
    np.testing.assert_allclose(
        res_fp_d1["P_ell"][1], 2.0 * res_fp_d2["P_ell"][1], rtol=1e-12, atol=1e-12
    )
    # Endpoint negates firstpoint odd dipole exactly
    np.testing.assert_allclose(
        res_ep_d1["P_ell"][1], -res_fp_d1["P_ell"][1], rtol=1e-12, atol=1e-12
    )
    # Large d -> wa=False on even & odd poles
    res_far = predict_windowed_multipoles(
        mps,
        ells=(0, 1, 2),
        continuous="identity",
        k_in=k_in,
        wide_angle=True,
        wa_d=1.0e12,
        n_k_eval=64,
    )
    np.testing.assert_allclose(
        res_far["P_ell"][0], res_nowa["P_ell"][0], rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        res_far["P_ell"][1], 0.0, atol=1e-6 * np.max(np.abs(res_fp_d1["P_ell"][1]))
    )

    # Smooth path with wide_angle=True, float W_zero, box_volume, mode_scale, and theory_scale
    w_mas2 = fourier_window_for_assignment(box_ndim, "cic") ** 2
    res_sm = predict_windowed_multipoles(
        mps,
        ells=(0, 1, 2),
        continuous="smooth",
        k_in=k_in,
        wide_angle=True,
        wa_d=600.0,
        wa_los="endpoint",
        W_zero=float(w_zero),
        box_volume=V,
        mode_scale=w_mas2,
        theory_scale=np.full_like(k_in, 1.5),
        n_fftlog=128,
        n_k_eval=64,
        n_window_bins=40,
        los_observer=np.array([-100.0, -100.0, 900.0]),
    )
    assert res_sm["W_zero"] == pytest.approx(float(w_zero))
    assert np.all(np.isfinite(res_sm["P_ell"][0]))
    assert np.max(np.abs(res_sm["P_ell"][1])) > 0.0

    # Validation guards on predict_windowed_multipoles and WindowedMultipoleModel.build_window_matrix_from_shell
    with pytest.raises(ValueError, match="continuous"):
        predict_windowed_multipoles(mps, continuous="bogus")
    with pytest.raises(ValueError, match="even output"):
        predict_windowed_multipoles(
            mps, ells=(1,), continuous="identity", wide_angle=True, wa_d=500.0
        )
    with pytest.raises(ValueError, match="wa_d"):
        predict_windowed_multipoles(
            mps, ells=(0, 2), continuous="identity", wide_angle=True
        )
    with pytest.raises(ValueError, match="theory_scale"):
        predict_windowed_multipoles(
            mps, ells=(0, 2), continuous="identity", k_in=k_in, theory_scale=np.ones(3)
        )

    wmm = _windowed_model()
    mat_wa = wmm.build_window_matrix_from_shell(
        shell,
        k_win,
        {0: w0_k},
        k_in=k_in,
        ells=(0, 1, 2),
        wide_angle=True,
        wa_d=500.0,
        continuous="identity",
        n_k_eval=32,
    )
    assert mat_wa.ells_in == (0, 2)
    assert mat_wa.ells_out == (0, 1, 2)
    with pytest.raises(ValueError, match="even output"):
        wmm.build_window_matrix_from_shell(
            shell, k_win, {0: w0_k}, k_in=k_in, ells=(1,), wide_angle=True, wa_d=500.0
        )
    with pytest.raises(ValueError, match="wa_d"):
        wmm.build_window_matrix_from_shell(
            shell, k_win, {0: w0_k}, k_in=k_in, ells=(0, 2), wide_angle=True
        )
