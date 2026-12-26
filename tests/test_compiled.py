"""Tests for compiled power-spectrum / multipole models and sparse binning operators."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

import meer21cm
from meer21cm import (
    CompiledMultipoleModel,
    CompiledPowerSpectrumModel,
    PowerSpectrum,
    WindowedMultipoleModel,
)
from meer21cm.compiled import _eval_loglog_power
from meer21cm.multipole_model import SmoothWindowEstimator
from meer21cm.telescope import dish_beam_sigma
from meer21cm.power_ops import (
    BinningOperator,
    adjoint_window_conv_kernel,
    bin_3d_to_1d,
    build_1d_binning_matrix,
    build_cy_binning_matrix,
    get_modelpk_conv,
    precompute_window_conv_kernel,
)


def _make_configured_ps(
    *,
    box_ndim=(9, 11, 13),
    box_len=(360.0, 420.0, 480.0),
    weights=True,
    include_beam=(True, False),
    include_sky_sampling=(True, False),
    compensate=(True, False),
    mean_amp_1="average_hi_temp",
    mean_amp_2=1.0,
    fog_profile="lorentz",
    kaiser_rsd=True,
    sigma_z_1=0.002,
    sigma_z_2=0.004,
    sigma_beam_ch="default",
):
    ps = PowerSpectrum(
        band="L",
        survey="meerklass_2021",
        tracer_bias_1=1.4,
        tracer_bias_2=1.9,
        cross_coeff=0.92,
        sigma_v_1=140.0,
        sigma_v_2=210.0,
        sigma_z_1=sigma_z_1,
        sigma_z_2=sigma_z_2,
        fog_profile=fog_profile,
        kaiser_rsd=kaiser_rsd,
        mean_amp_1=mean_amp_1,
        mean_amp_2=mean_amp_2,
        include_beam=list(include_beam),
        include_sky_sampling=list(include_sky_sampling),
        compensate=list(compensate),
    )
    if sigma_beam_ch is None:
        ps.sigma_beam_ch = None
        ps.include_beam = [False, False]
    elif sigma_beam_ch == "default":
        ps.sigma_beam_ch = dish_beam_sigma(13.5, ps.nu)
        ps.include_beam = list(include_beam)
    else:
        ps.sigma_beam_ch = sigma_beam_ch
        ps.include_beam = list(include_beam)
    ps.box_len = np.asarray(box_len, dtype=float)
    ps.box_ndim = np.asarray(box_ndim, dtype=int)
    ps.sampling_resol = [8.0, 9.5, 6.0]
    if weights:
        rng = np.random.default_rng(12345)
        ps.weights_field_1 = rng.uniform(0.2, 1.5, size=box_ndim)
        ps.weights_field_2 = rng.uniform(0.1, 1.2, size=box_ndim)
        ps.weights_grid_1 = rng.uniform(0.5, 1.3, size=box_ndim)
        ps.weights_grid_2 = rng.uniform(0.4, 1.1, size=box_ndim)
    ps.propagate_field_k_to_model()
    ps.k1dbins = np.linspace(0.02, 0.14, 7)
    ps.kperpbins = np.linspace(0.01, 0.10, 4)
    ps.kparabins = np.linspace(0.01, 0.10, 4)
    return ps


# ---------------------------------------------------------------------------
# Phase 1: Sparse binning operators, cache tagging, and exact rfftn adjoint
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(8, 10, 12), (9, 11, 13)])
def test_build_1d_binning_matrix_matches_bin_3d_to_1d(shape):
    rng = np.random.default_rng(42)
    rfft_shape = (shape[0], shape[1], shape[2] // 2 + 1)
    k_mode = rng.uniform(0.0, 0.25, size=rfft_shape)
    k_mode[0, 0, 0] = 0.0
    field3d = rng.normal(10.0, 3.0, size=rfft_shape)
    weights = rng.uniform(0.1, 2.0, size=rfft_shape)
    weights[0, 0, 0] = 0.0
    # Include an intentionally empty outer bin
    edges = np.array([0.01, 0.06, 0.12, 0.20, 0.50, 0.80])

    # Unweighted & weighted monopole
    for w in (None, weights):
        op = build_1d_binning_matrix(k_mode, edges, weights=w)
        assert isinstance(op, BinningOperator)
        p_op, err_op = op.apply(field3d, error=True)
        p_ref, k_ref, n_ref = bin_3d_to_1d(
            field3d, k_mode, edges, weights=w, error=False
        )
        p_ref_e, err_ref, _, _ = bin_3d_to_1d(
            field3d, k_mode, edges, weights=w, error=True
        )
        assert np.array_equal(op.nmodes, n_ref)
        finite = np.isfinite(p_ref)
        assert np.array_equal(finite, np.isfinite(p_op))
        np.testing.assert_allclose(p_op[finite], p_ref[finite], rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(
            op.k_eff[finite], k_ref[finite], rtol=1e-13, atol=1e-14
        )
        np.testing.assert_allclose(
            err_op[finite], err_ref[finite], rtol=1e-13, atol=1e-14
        )

    # Multipole factor + batch apply
    mu = rng.uniform(-1.0, 1.0, size=rfft_shape)
    mult_fac = 5.0 * 0.5 * (3.0 * mu**2 - 1.0)
    op2 = build_1d_binning_matrix(
        k_mode, edges, weights=weights, multipole_factor=mult_fac
    )
    batch = rng.normal(size=(4,) + rfft_shape)
    batch_out = op2.apply_batch(batch)
    assert batch_out.shape == (4, edges.size - 1)
    for i in range(4):
        p_i, _, _ = bin_3d_to_1d(batch[i] * mult_fac, k_mode, edges, weights=weights)
        finite = np.isfinite(p_i)
        np.testing.assert_allclose(
            batch_out[i, finite], p_i[finite], rtol=1e-13, atol=1e-14
        )


def test_binning_operator_guardrails():
    k_mode = np.ones((4, 4, 3)) * 0.1
    with pytest.raises(ValueError, match="at least two"):
        build_1d_binning_matrix(k_mode, np.array([0.05]))
    with pytest.raises(ValueError, match="weights size"):
        build_1d_binning_matrix(k_mode, np.array([0.0, 0.2]), weights=np.ones((2, 2)))
    with pytest.raises(ValueError, match="multipole_factor size"):
        build_1d_binning_matrix(
            k_mode, np.array([0.0, 0.2]), multipole_factor=np.ones((2, 2))
        )
    op = build_1d_binning_matrix(k_mode, np.array([0.0, 0.2]))
    with pytest.raises(ValueError, match="does not match"):
        op.apply(np.ones((2, 2, 2)))
    with pytest.raises(ValueError, match="at least 2 dimensions"):
        op.apply_batch(np.ones(48))
    with pytest.raises(ValueError, match="does not match"):
        op.apply_batch(np.ones((3, 2, 2, 2)))

    # Non-monotonic custom edges + batch error=True
    op_nm = build_1d_binning_matrix(k_mode, np.array([0.0, 0.2, 0.05, 0.3]))
    b_val, b_err = op_nm.apply_batch(np.ones((2, 4, 4, 3)), error=True)
    assert b_val.shape == (2, 3) and b_err.shape == (2, 3)

    # Non-monotonic edges selecting zero modes -> all bins empty (NaN, nmodes=0)
    op_nm_empty = build_1d_binning_matrix(k_mode, np.array([0.5, 0.4, 0.6]))
    assert np.all(op_nm_empty.nmodes == 0)
    assert np.all(np.isnan(op_nm_empty.k_eff))
    assert np.all(np.isnan(op_nm_empty.apply(np.ones((4, 4, 3)))))

    k_perp = np.ones((4, 4)) * 0.1
    k_para = np.ones(3) * 0.1
    with pytest.raises(ValueError, match="at least two"):
        build_cy_binning_matrix(k_perp, k_para, np.array([0.0]), np.array([0.0, 0.2]))
    with pytest.raises(ValueError, match="weights shape"):
        build_cy_binning_matrix(
            k_perp,
            k_para,
            np.array([0.0, 0.2]),
            np.array([0.0, 0.2]),
            weights=np.ones((2, 2)),
        )
    with pytest.raises(ValueError, match="multipole_factor shape"):
        build_cy_binning_matrix(
            k_perp,
            k_para,
            np.array([0.0, 0.2]),
            np.array([0.0, 0.2]),
            multipole_factor=np.ones((2, 2)),
        )
    # Non-monotonic cylindrical edges and all-empty cylindrical grid
    op_cy_empty = build_cy_binning_matrix(
        k_perp, k_para, np.array([0.5, 0.4, 0.6]), np.array([0.5, 0.4, 0.6])
    )
    assert np.all(np.isnan(op_cy_empty.apply(np.ones((4, 4, 3)))))

    # Cylindrical bin with modes present but zero weight -> NaN (d2_val == 0)
    k_para_mix = np.array([0.0, 0.05, 0.15])
    w_cy_zero = np.ones((4, 4, 3))
    w_cy_zero[:, :, 2] = 0.0
    op_cy_zw = build_cy_binning_matrix(
        k_perp,
        k_para_mix,
        np.array([0.0, 0.2]),
        np.array([0.0, 0.1, 0.2]),
        weights=w_cy_zero,
    )
    p_zw = op_cy_zw.apply(np.full((4, 4, 3), 5.0))
    assert np.isclose(p_zw[0, 0], 5.0)
    assert np.isnan(p_zw[0, 1]) and op_cy_zw.nmodes[0, 1] == 0

    # Odd multipole L_1(mu) on strictly transverse (mu=0) bin vanishes identically
    mu_cy = np.zeros((4, 4, 3))
    mu_cy[:, :, 1:] = 0.7
    op_cy_odd = build_cy_binning_matrix(
        k_perp,
        k_para_mix,
        np.array([0.0, 0.2]),
        np.array([0.0, 0.02, 0.2]),
        multipole_factor=mu_cy,
    )
    p_odd = op_cy_odd.apply(np.full((4, 4, 3), 7.0))
    assert op_cy_odd.weight_sum[0, 0] > 0.0
    assert p_odd[0, 0] == 0.0
    assert np.isclose(p_odd[0, 1], 4.9)


def test_build_cy_binning_matrix_and_power_cache():
    ps = _make_configured_ps(box_ndim=(9, 11, 13), weights=False)
    rng = np.random.default_rng(7)
    p3d = rng.normal(5.0, 2.0, size=ps.k_mode.shape)
    w3d = rng.uniform(0.2, 1.8, size=ps.k_mode.shape)
    w3d_copy = w3d.copy()

    # Check 1D cache hit, caller weight immutability, cuts, and invalidation
    assert len(ps.binning_1d_cache) == 0
    p1a, k1a, n1a = ps.get_1d_power(p3d, k1dweights=w3d)
    assert len(ps.binning_1d_cache) == 1
    assert w3d[0, 0, 0] == w3d_copy[0, 0, 0]  # caller array untouched
    p1b, k1b, n1b = ps.get_1d_power(p3d * 2.0, k1dweights=w3d)
    assert len(ps.binning_1d_cache) == 1  # cache hit!
    np.testing.assert_allclose(p1b, 2.0 * p1a, rtol=1e-14)
    # Different cuts/multipole add cache entries
    ps.get_1d_power(
        p3d,
        k_xyz_min=[0.01, 0.01, 0.01],
        k_xyz_max=[0.12, 0.12, 0.12],
        k_perppara_min=[0.01, 0.01],
        k_perppara_max=[0.12, 0.12],
        multipole_ell=2,
    )
    assert len(ps.binning_1d_cache) == 2

    # Cylindrical cache hit + batch + error=True
    pcy, wcy = ps.get_cy_power(p3d, kcyweights=w3d, multipole_ell=2)
    assert len(ps.binning_cy_cache) == 1
    assert w3d[0, 0, 0] == w3d_copy[0, 0, 0]
    pcy2, wcy2 = ps.get_cy_power(p3d * 3.0, kcyweights=w3d, multipole_ell=2)
    assert len(ps.binning_cy_cache) == 1
    finite = np.isfinite(pcy)
    np.testing.assert_allclose(pcy2[finite], 3.0 * pcy[finite], rtol=1e-13)
    np.testing.assert_allclose(wcy2, wcy, rtol=1e-14)

    op_cy = next(iter(ps.binning_cy_cache.values()))
    p_err_val, p_err = op_cy.apply(p3d, error=True)
    assert p_err_val.shape == pcy.shape and p_err.shape == pcy.shape
    batch_cy = op_cy.apply_batch(np.stack([p3d, 2.0 * p3d], axis=0))
    assert batch_cy.shape == (2,) + pcy.shape
    np.testing.assert_allclose(batch_cy[0][finite], pcy[finite], rtol=1e-14)
    np.testing.assert_allclose(batch_cy[1][finite], 2.0 * pcy[finite], rtol=1e-14)

    # Box mutation clears both caches automatically via @tagging("box")
    ps.box_len = ps.box_len * 1.05
    assert len(ps.binning_1d_cache) == 0
    assert len(ps.binning_cy_cache) == 0


@pytest.mark.parametrize(
    "shape",
    [(6, 8, 10), (7, 9, 11), (6, 7, 9), (5, 6, 8)],
)
def test_adjoint_window_conv_kernel_exact_parseval(shape):
    rng = np.random.default_rng(100 + sum(shape))
    rfft_shape = (shape[0], shape[1], shape[2] // 2 + 1)
    u = rng.normal(size=rfft_shape)
    p = rng.normal(size=rfft_shape)
    w1 = rng.uniform(0.1, 2.0, size=shape)
    w2 = rng.uniform(0.2, 1.5, size=shape)

    for renorm in (True, False):
        w_real = precompute_window_conv_kernel(w1, w2, renorm=renorm)
        k_adj = adjoint_window_conv_kernel(u, w_real, shape)
        lhs = float(np.sum(u * get_modelpk_conv(p, w1, w2, renorm=renorm)))
        rhs = float(np.sum(k_adj * p))
        assert np.isclose(lhs, rhs, rtol=1e-13, atol=1e-13)

    # Uniform (None) kernel returns exact copy of u
    assert precompute_window_conv_kernel(None, None) is None
    np.testing.assert_array_equal(adjoint_window_conv_kernel(u, None, shape), u)


# ---------------------------------------------------------------------------
# Phase 2: CompiledPowerSpectrumModel (Tiers 1, 2, and 3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fog_profile", ["lorentz", "gaussian"])
@pytest.mark.parametrize("kaiser_rsd", [True, False])
def test_compiled_ps_tier1_multi_obs_multipoles(fog_profile, kaiser_rsd):
    ps = _make_configured_ps(
        box_ndim=(9, 11, 13),
        weights=True,
        fog_profile=fog_profile,
        kaiser_rsd=kaiser_rsd,
    )
    compiled = ps.compile_model(
        observables=("hi-auto", "cross", "gg-auto"),
        ells=(0, 2, 4),
        vary_beam=False,
        vary_ap=False,
    )
    assert not compiled.vary_beam
    assert not compiled.vary_ap
    max_rel = compiled.verify_against_power_spectrum(ps)
    assert max_rel < 1e-12

    # Verify return_dict keys and shapes
    d = compiled.predict(return_dict=True)
    assert set(d.keys()) == {
        (obs, ell) for obs in ("hi-auto", "cross", "gg-auto") for ell in (0, 2, 4)
    }
    for arr in d.values():
        assert arr.shape == (ps.k1dbins.size - 1,)

    # Verify predict_batch matches scalar predict
    om_b = np.array([ps.omega_hi_z_mean * 0.8, ps.omega_hi_z_mean * 1.2])
    b1_b = np.array([1.2, 1.8])
    sv1_b = np.array([100.0, 250.0])
    batch = compiled.predict_batch(omega_hi=om_b, tracer_bias_1=b1_b, sigma_v_1=sv1_b)
    assert batch.shape == (2, compiled.n_out_total)
    for i in range(2):
        s_i = compiled.predict(
            omega_hi=om_b[i], tracer_bias_1=b1_b[i], sigma_v_1=sv1_b[i]
        )
        np.testing.assert_allclose(batch[i], s_i, rtol=1e-14, atol=1e-15)

    # Empty batch and all-scalar batch
    empty = compiled.predict_batch(omega_hi=np.array([]))
    assert empty.shape == (0, compiled.n_out_total)
    scalar_batch = compiled.predict_batch(
        omega_hi=ps.omega_hi_z_mean * 1.1, tracer_bias_1=1.6
    )
    assert scalar_batch.shape == (1, compiled.n_out_total)
    np.testing.assert_allclose(
        scalar_batch[0],
        compiled.predict(omega_hi=ps.omega_hi_z_mean * 1.1, tracer_bias_1=1.6),
        rtol=1e-14,
        atol=1e-15,
    )


def test_compiled_ps_tier2_varying_beam_fgrowth_shot_noise_and_cylindrical():
    ps = _make_configured_ps(
        box_ndim=(8, 10, 12),
        weights=True,
        include_beam=(True, False),
        include_sky_sampling=(True, False),
        compensate=(True, True),
    )
    # Tier 2 auto-enabled because include_beam[0] is True and sigma_beam_ch is set
    compiled = ps.compile_model(
        observables=("hi-auto", "cross", "gg-auto"),
        ells=(0, 2),
        vary_beam="auto",
        vary_ap=False,
    )
    assert compiled.vary_beam
    assert not compiled.vary_ap

    # Verify both multiplicative beam_scale AND scalar sigma_beam_ch against PowerSpectrum
    test_pts = [
        {},
        {
            "omega_hi": ps.omega_hi_z_mean * 1.25,
            "tracer_bias_1": 1.7,
            "sigma_v_1": 220.0,
            "beam_scale": 1.3,
        },
        {
            "omega_hi": ps.omega_hi_z_mean * 0.85,
            "tracer_bias_2": 2.3,
            "cross_coeff": 0.78,
            "sigma_v_2": 180.0,
            "sigma_beam_ch": 0.48,
        },
    ]
    assert compiled.verify_against_power_spectrum(ps, test_points=test_pts) < 1e-12

    # Verify f_growth scaling matches exact Kaiser polynomial + window convolution
    fg_new = ps.f_growth_true * 1.22
    pred_fg = compiled.predict(f_growth=fg_new, return_dict=True)
    w1 = ps.weights_field_1 * ps.weights_grid_1
    w2 = ps.weights_field_2 * ps.weights_grid_2
    pk_mm = ps.auto_power_matter_model_r
    mu2 = ps.mumode**2
    fog1 = ps.fog_term(ps.deltav_to_deltar(ps.sigma_v_1)) * ps.fog_gaussian(
        ps.deltaz_to_deltar(ps.sigma_z_1)
    )
    fog2 = ps.fog_term(ps.deltav_to_deltar(ps.sigma_v_2)) * ps.fog_gaussian(
        ps.deltaz_to_deltar(ps.sigma_z_2)
    )
    b1, b2, rc = ps.tracer_bias_1, ps.tracer_bias_2, ps.cross_coeff
    b_beam = ps.beam_attenuation()
    b_samp = ps.map_sampling()
    b_comp = ps.gridding_compensation()
    p_hi_obs = (
        ps.mean_amp_value(1) ** 2
        * pk_mm
        * (b1**2 + 2 * fg_new * b1 * mu2 + fg_new**2 * mu2**2)
        * fog1**2
        * (b_beam**2)
        * (b_samp**2)
        * (b_comp**2)
    )
    p_cr_obs = (
        ps.mean_amp_value(1)
        * ps.mean_amp_value(2)
        * pk_mm
        * (b1 * b2 * rc + fg_new * (b1 + b2) * mu2 + fg_new**2 * mu2**2)
        * (fog1 * fog2)
        * b_beam
        * b_samp
        * (b_comp**2)
    )
    p_gg_obs = (
        ps.mean_amp_value(2) ** 2
        * pk_mm
        * (b2**2 + 2 * fg_new * b2 * mu2 + fg_new**2 * mu2**2)
        * fog2**2
        * (b_comp**2)
    )
    for obs, p_obs, wa, wb in (
        ("hi-auto", p_hi_obs, w1, w1),
        ("cross", p_cr_obs, w1, w2),
        ("gg-auto", p_gg_obs, w2, w2),
    ):
        p_conv = get_modelpk_conv(p_obs, wa, wb)
        for ell in (0, 2):
            ref, _, _ = ps.get_1d_power(p_conv, multipole_ell=ell, mu_model=ps.mu_mode)
            np.testing.assert_allclose(pred_fg[(obs, ell)], ref, rtol=1e-12, atol=1e-15)

    # Verify additive window-convolved shot noise
    sn1, sn2, snc = 12.5, 45.0, -3.2
    pred_sn = compiled.predict(
        shot_noise_1=sn1, shot_noise_2=sn2, cross_shot_noise=snc, return_dict=True
    )
    pred_base = compiled.predict(return_dict=True)
    ones_3d = np.ones_like(ps.k_mode)
    for obs, sn_val, wa, wb in (
        ("hi-auto", sn1, w1, w1),
        ("cross", snc, w1, w2),
        ("gg-auto", sn2, w2, w2),
    ):
        p_sn_conv = get_modelpk_conv(sn_val * ones_3d, wa, wb)
        for ell in (0, 2):
            ref_sn, _, _ = ps.get_1d_power(
                p_sn_conv, multipole_ell=ell, mu_model=ps.mu_mode
            )
            np.testing.assert_allclose(
                pred_sn[(obs, ell)] - pred_base[(obs, ell)],
                ref_sn,
                rtol=1e-12,
                atol=1e-14,
            )

    # Cylindrical 2D mode
    compiled_cy = ps.compile_model(
        observables=("hi-auto", "cross"),
        ells=(0, 2),
        mode="cylindrical",
        vary_beam=True,
    )
    assert compiled_cy.verify_against_power_spectrum(ps) < 1e-12
    cy_dict = compiled_cy.predict(beam_scale=1.15, return_dict=True)
    assert cy_dict[("hi-auto", 0)].shape == (
        ps.kperpbins.size - 1,
        ps.kparabins.size - 1,
    )


def test_compiled_ps_tier3_exact_ap_distortion():
    ps = _make_configured_ps(
        box_ndim=(9, 11, 13),
        weights=True,
        include_beam=(True, False),
        include_sky_sampling=(True, False),
        compensate=(True, False),
    )
    compiled = ps.compile_model(
        observables=("hi-auto", "cross", "gg-auto"),
        ells=(0, 2, 4),
        vary_beam=True,
        vary_ap=True,
    )
    assert compiled.vary_ap and compiled.vary_beam

    # Verify _eval_loglog_power directly including below kmin and above kmax
    k_probe = np.array(
        [0.0, 0.5 * compiled.k_arr[0], 0.05, 0.2, 2.0 * compiled.k_arr[-1]]
    )
    ap_fid_amp = 1.0 / (ps.alpha_iso**3)
    np.testing.assert_allclose(
        _eval_loglog_power(k_probe, compiled.k_arr, compiled.pk_arr_no_ap) * ap_fid_amp,
        ps.matter_power_spectrum_fnc(k_probe),
        rtol=1e-13,
        atol=1e-15,
    )

    # Compare Tier 3 against explicit AP-shifted PowerSpectrum evaluation
    base_beam = ps.sigma_beam_ch.copy()
    k_arr_orig = ps.matter_power_spectrum_fnc.x.copy()
    pk_arr_no_ap = ps.matter_power_spectrum_fnc.y.copy() * (ps.alpha_iso**3)
    orig_fnc = ps.matter_power_spectrum_fnc

    for a_perp, a_par, b_scale, sv1 in (
        (1.0, 1.0, 1.0, 140.0),
        (0.93, 1.08, 1.18, 220.0),
        (1.07, 0.91, 0.85, 80.0),
    ):
        pred = compiled.predict(
            alpha_perp=a_perp,
            alpha_parallel=a_par,
            beam_scale=b_scale,
            sigma_v_1=sv1,
            return_dict=True,
        )
        # Apply identical AP dilation + volume scaling + beam to PowerSpectrum
        from meer21cm.cosmology import _LogLogPowerInterpolator

        ps._alpha_perp = a_perp
        ps._alpha_parallel = a_par
        ap_amp = 1.0 / (a_perp * a_perp * a_par)
        ps._matter_power_spectrum_fnc = _LogLogPowerInterpolator(
            k_arr_orig, pk_arr_no_ap * ap_amp
        )
        ps.sigma_beam_ch = base_beam * b_scale
        ps.sigma_v_1 = sv1
        ps.propagate_field_k_to_model()
        ps.clean_cache(ps.kmode_dep_attr)

        for obs, prop in (
            ("hi-auto", "auto_power_tracer_1_model"),
            ("cross", "cross_power_tracer_model"),
            ("gg-auto", "auto_power_tracer_2_model"),
        ):
            p3d = getattr(ps, prop)
            for ell in (0, 2, 4):
                ref, _, _ = ps.get_1d_power(p3d, multipole_ell=ell, mu_model=ps.mu_mode)
                np.testing.assert_allclose(
                    pred[(obs, ell)], ref, rtol=1e-12, atol=1e-15
                )

    # Restore original fnc and verify Tier 3 batch + cylindrical + kaiser_rsd=False
    ps._matter_power_spectrum_fnc = orig_fnc
    ps._alpha_perp = 1.0
    ps._alpha_parallel = 1.0
    ps.sigma_beam_ch = base_beam
    ps.propagate_field_k_to_model()

    batch_ap = compiled.predict_batch(
        alpha_perp=np.array([0.94, 1.05]),
        alpha_parallel=np.array([1.06, 0.93]),
        beam_scale=np.array([0.9, 1.1]),
        shot_noise_1=np.array([0.0, 5.0]),
    )
    for i, (ap, al, bs, sn) in enumerate(
        [(0.94, 1.06, 0.9, 0.0), (1.05, 0.93, 1.1, 5.0)]
    ):
        np.testing.assert_allclose(
            batch_ap[i],
            compiled.predict(
                alpha_perp=ap, alpha_parallel=al, beam_scale=bs, shot_noise_1=sn
            ),
            rtol=1e-13,
            atol=1e-14,
        )

    # Empty bin + sigma_z=0 + return_dict on single-ell Tier 3
    ps_z0 = _make_configured_ps(
        box_ndim=(7, 9, 11),
        weights=False,
        sigma_z_1=0.0,
        sigma_z_2=0.0,
        sigma_beam_ch=None,
    )
    c_z0 = ps_z0.compile_model(
        observables=("hi-auto", "cross", "gg-auto"),
        k1dbins=np.array([0.02, 0.08, 0.50, 0.80]),
        vary_ap=True,
    )
    d_z0 = c_z0.predict_batch(alpha_perp=np.array([0.96, 1.04]), return_dict=True)
    assert d_z0["cross"].shape == (2, 3) and np.all(np.isnan(d_z0["cross"][:, -1]))

    ps_norsd = _make_configured_ps(
        box_ndim=(7, 9, 11), weights=False, kaiser_rsd=False, sigma_beam_ch=None
    )
    c_norsd = ps_norsd.compile_model(
        observables="cross", mode="cylindrical", vary_ap=True
    )
    assert c_norsd.verify_against_power_spectrum(ps_norsd) < 1e-12
    assert c_norsd.predict(alpha_perp=1.05, alpha_parallel=0.95).shape == (
        c_norsd.n_out_total,
    )

    # Analytic callable matter power spectrum (no .x/.y table attributes)
    ps_callable = _make_configured_ps(
        box_ndim=(7, 7, 7),
        weights=False,
        kaiser_rsd=False,
        sigma_beam_ch=None,
        mean_amp_1=1.0,
        mean_amp_2=1.0,
    )
    ps_callable._matter_power_spectrum_fnc = lambda k: 1.5e4 * (
        np.maximum(np.asarray(k, dtype=float), 1e-6) / 0.05
    ) ** (-1.5)
    c_call = ps_callable.compile_model(
        observables=("hi-auto",),
        vary_ap=True,
        vary_beam=False,
    )
    p_call_fid = c_call.predict()
    # Scale-invariant power law P(k) ~ k^-1.5 under isotropic AP alpha scales as
    # alpha^-3 (volume) * (1/alpha)^-1.5 (k_true shift) = alpha^-1.5
    # (small 5e-5 residual is linear interpolation between geomspace table nodes)
    alpha_iso = 1.08
    p_call_ap = c_call.predict(alpha_perp=alpha_iso, alpha_parallel=alpha_iso)
    fin_c = np.isfinite(p_call_fid)
    np.testing.assert_allclose(
        p_call_ap[fin_c], p_call_fid[fin_c] * (alpha_iso**-1.5), rtol=2e-4
    )
    # Linear np.interp on a 200-pt geomspace table of k^-1.5 has ~5e-4 node error
    assert c_call.verify_against_power_spectrum(ps_callable, rtol=1e-3) < 1e-3


def test_compiled_ps_transfer_cuts_serialization_and_guardrails():
    ps = _make_configured_ps(box_ndim=(9, 11, 13), weights=False)
    # Include an empty outer bin to exercise empty_mask NaN handling
    bins_with_empty = np.array([0.02, 0.06, 0.12, 0.50, 0.80])
    n_bins = bins_with_empty.size - 1
    tf_vec = np.linspace(0.7, 1.1, n_bins)

    c_no_tf = ps.compile_model(
        observables=("hi-auto", "cross"),
        k1dbins=bins_with_empty,
        k_xyz_min=[0.0, 0.0, 0.0],
        k_xyz_max=[0.15, 0.15, 0.15],
        include_mean_amp=False,
        mu_convention="model",
        vary_beam=False,
    )
    assert (
        c_no_tf.verify_against_power_spectrum(
            ps,
            k1dbins=bins_with_empty,
            k_xyz_min=[0.0, 0.0, 0.0],
            k_xyz_max=[0.15, 0.15, 0.15],
        )
        < 1e-12
    )
    p_no_tf = c_no_tf.predict(return_dict=True)
    assert np.isnan(p_no_tf["cross"][-1])

    # Transfer as dict, 1D per-bin array, and full concatenated array
    c_tf_dict = ps.compile_model(
        observables=("hi-auto", "cross"),
        k1dbins=bins_with_empty,
        include_mean_amp=False,
        transfer={"cross": tf_vec},
        vary_beam=False,
    )
    p_tf_dict = c_tf_dict.predict(return_dict=True)
    np.testing.assert_allclose(
        p_tf_dict["hi-auto"][:2], p_no_tf["hi-auto"][:2], rtol=1e-14
    )
    np.testing.assert_allclose(
        p_tf_dict["cross"][:2], p_no_tf["cross"][:2] * tf_vec[:2], rtol=1e-14
    )

    # Dict transfer with per-bin length tiled across multiple ells
    c_tf_dict_ell = ps.compile_model(
        observables=("hi-auto", "cross"),
        ells=(0, 2),
        k1dbins=bins_with_empty,
        include_mean_amp=False,
        transfer={"cross": tf_vec},
        vary_beam=False,
    )
    c_no_tf_ell = ps.compile_model(
        observables=("hi-auto", "cross"),
        ells=(0, 2),
        k1dbins=bins_with_empty,
        include_mean_amp=False,
        vary_beam=False,
    )
    p_tde = c_tf_dict_ell.predict(return_dict=True)
    p_nde = c_no_tf_ell.predict(return_dict=True)
    for ell in (0, 2):
        np.testing.assert_allclose(
            p_tde[("hi-auto", ell)][:2], p_nde[("hi-auto", ell)][:2], rtol=1e-14
        )
        np.testing.assert_allclose(
            p_tde[("cross", ell)][:2],
            p_nde[("cross", ell)][:2] * tf_vec[:2],
            rtol=1e-14,
        )

    c_tf_arr = ps.compile_model(
        observables=("hi-auto", "cross"),
        ells=(0, 2),
        k1dbins=bins_with_empty,
        transfer=tf_vec,
        vary_beam=False,
    )
    c_tf_full = ps.compile_model(
        observables=("hi-auto", "cross"),
        ells=(0, 2),
        k1dbins=bins_with_empty,
        transfer=np.tile(tf_vec, 4),
        vary_beam=False,
    )
    p_a = c_tf_arr.predict()
    p_f = c_tf_full.predict()
    fin = np.isfinite(p_a)
    np.testing.assert_allclose(p_a[fin], p_f[fin], rtol=1e-14)

    # Pickle + to_dict / from_dict roundtrip (including fallback without sigma_beam_mpc_per_unit)
    c_pkl = pickle.loads(pickle.dumps(c_tf_arr))
    payload = c_tf_arr.to_dict()
    c_dict = CompiledPowerSpectrumModel.from_dict(payload)
    for c_rt in (c_pkl, c_dict):
        p_rt = c_rt.predict(omega_hi=ps.omega_hi_z_mean * 1.1, tracer_bias_1=1.6)
        p_orig = c_tf_arr.predict(omega_hi=ps.omega_hi_z_mean * 1.1, tracer_bias_1=1.6)
        np.testing.assert_allclose(p_rt[fin], p_orig[fin], rtol=0.0, atol=0.0)

    # Transfer matching n_rows_per_obs and auto propagate_field_k_to_model
    ps._kmode = None
    c_rows_tf = ps.compile_model(
        observables=("hi-auto", "cross"),
        ells=(0, 2),
        k1dbins=bins_with_empty,
        transfer=np.ones(2 * n_bins),
        vary_beam=True,
    )
    p_rt2 = c_rows_tf.to_dict()
    p_rt2["sigma_beam_mpc_per_unit"] = None
    c_fallback_beam = CompiledPowerSpectrumModel.from_dict(p_rt2)
    assert np.all(np.isfinite(c_fallback_beam.predict(sigma_beam_ch=0.45)[fin]))

    # verify_against_power_spectrum mismatch guardrail
    c_corrupt = CompiledPowerSpectrumModel.from_dict(c_no_tf.to_dict())
    c_corrupt.blocks[0]["m_0"] = c_corrupt.blocks[0]["m_0"] * 2.0
    with pytest.raises(AssertionError, match="CompiledPowerSpectrumModel mismatch"):
        c_corrupt.verify_against_power_spectrum(
            ps,
            k1dbins=bins_with_empty,
            k_xyz_min=[0.0, 0.0, 0.0],
            k_xyz_max=[0.15, 0.15, 0.15],
        )

    # Error guardrails
    with pytest.raises(ValueError, match="mode must be"):
        ps.compile_model(mode="3d")
    with pytest.raises(ValueError, match="mu_convention"):
        ps.compile_model(mu_convention="bad")
    with pytest.raises(ValueError, match="observables must be non-empty"):
        ps.compile_model(observables=())
    with pytest.raises(ValueError, match="Unknown observable"):
        ps.compile_model(observables=("unknown",))
    with pytest.raises(ValueError, match="ells must be non-empty"):
        ps.compile_model(ells=())
    with pytest.raises(ValueError, match="vary_beam"):
        ps.compile_model(vary_beam="invalid")
    with pytest.raises(ValueError, match="transfer for"):
        ps.compile_model(observables=("cross",), transfer={"cross": np.ones(2)})
    with pytest.raises(ValueError, match="transfer length"):
        ps.compile_model(observables=("cross",), transfer=np.ones(2))

    # Runtime predict / predict_batch guardrails
    c_fixed = ps.compile_model(observables=("hi-auto",), vary_beam=False, vary_ap=False)
    with pytest.raises(ValueError, match="either beam_scale or sigma_beam_ch"):
        c_fixed.predict(beam_scale=1.0, sigma_beam_ch=0.5)
    with pytest.raises(ValueError, match="vary_beam=False"):
        c_fixed.predict(beam_scale=1.2)
    with pytest.raises(ValueError, match="finite and >= 0"):
        c_fixed.predict(beam_scale=-0.1)
    with pytest.raises(ValueError, match="vary_ap=False"):
        c_fixed.predict(alpha_perp=1.05)
    with pytest.raises(ValueError, match="finite and > 0"):
        c_fixed.predict(alpha_parallel=0.0)
    with pytest.raises(ValueError, match="vary_ap=False"):
        c_fixed.predict_batch(alpha_perp=np.array([1.0, 1.05]))
    with pytest.raises(ValueError, match="finite and > 0"):
        c_fixed.predict_batch(alpha_perp=np.array([1.0, -1.0]))
    with pytest.raises(ValueError, match="scalar or 1D"):
        c_fixed.predict_batch(omega_hi=np.ones((2, 2)))
    with pytest.raises(ValueError, match="does not match batch size"):
        c_fixed.predict_batch(omega_hi=np.ones(2), tracer_bias_1=np.ones(3))

    ps_nobeam = _make_configured_ps(
        box_ndim=(7, 7, 7), weights=False, sigma_beam_ch=None
    )
    c_nb = ps_nobeam.compile_model(observables=("hi-auto",))
    with pytest.raises(ValueError, match="no fiducial sigma_beam_ch"):
        c_nb.predict(sigma_beam_ch=0.5)

    ps_b2none = PowerSpectrum(band="L", survey="meerklass_2021", tracer_bias_1=1.4)
    ps_b2none.box_len = np.array([300.0, 300.0, 300.0])
    ps_b2none.box_ndim = np.array([7, 7, 7])
    ps_b2none.k1dbins = np.linspace(0.02, 0.1, 4)
    with pytest.raises(ValueError, match="tracer_bias_2 is not set"):
        ps_b2none.compile_model(observables=("cross",))


# ---------------------------------------------------------------------------
# Phase 3: CompiledMultipoleModel (fixed and varying AP, windowed & raw)
# ---------------------------------------------------------------------------


def _make_windowed_multipole_model(
    *, with_window=True, kaiser_rsd=True, fog_profile="lorentz"
):
    box_len = np.array([400.0, 400.0, 400.0])
    box_ndim = (11, 11, 11)
    k1dbins_out = np.linspace(0.02, 0.12, 5)
    k_in = np.linspace(0.01, 0.18, 24)
    wmm = WindowedMultipoleModel(
        band="L",
        survey="meerklass_2021",
        tracer_bias_1=1.4,
        tracer_bias_2=2.0,
        cross_coeff=0.9,
        sigma_v_1=150.0,
        sigma_v_2=200.0,
        sigma_z_1=0.002,
        sigma_z_2=0.003,
        mean_amp_1="average_hi_temp",
        mean_amp_2=1.0,
        kaiser_rsd=kaiser_rsd,
        fog_profile=fog_profile,
        window_ells=(0, 2, 4),
    )
    if with_window:
        swe = SmoothWindowEstimator(
            box_len=box_len,
            k1dbins_out=k1dbins_out,
            ells=(0, 2, 4),
            weights_hi=np.ones(box_ndim),
        )
        wm = swe.build_window_matrix(k_in=k_in, continuous="identity")
        wmm.set_window_matrix(wm)
    return wmm, k_in


@pytest.mark.parametrize("which", ["auto_1", "auto_2", "cross"])
@pytest.mark.parametrize("with_window", [True, False])
def test_compiled_multipole_fixed_ap_matches_wmm(which, with_window):
    wmm, k_in = _make_windowed_multipole_model(with_window=with_window)
    compiled = wmm.compile_model(
        which=which,
        k_in=None if with_window else k_in,
        nmu=32,
        apply_window=with_window,
        vary_ap=False,
    )
    assert compiled.verify_against_multipole_model(wmm) < 1e-12

    # Check return_dict, predict_batch, pickle, and to_dict/from_dict
    d = compiled.predict(return_dict=True)
    assert set(d.keys()) == {0, 2, 4}
    batch = compiled.predict_batch(
        omega_hi=np.array([wmm.omega_hi_z_mean * 0.9, wmm.omega_hi_z_mean * 1.15]),
        sigma_v_1=np.array([100.0, 240.0]),
    )
    assert batch.shape == (2, compiled.n_out_total)
    for i, (om, sv) in enumerate(
        [(wmm.omega_hi_z_mean * 0.9, 100.0), (wmm.omega_hi_z_mean * 1.15, 240.0)]
    ):
        np.testing.assert_allclose(
            batch[i], compiled.predict(omega_hi=om, sigma_v_1=sv), rtol=1e-14
        )
    assert compiled.predict_batch(omega_hi=np.array([])).shape == (
        0,
        compiled.n_out_total,
    )

    c_pkl = pickle.loads(pickle.dumps(compiled))
    c_dict = CompiledMultipoleModel.from_dict(compiled.to_dict())
    np.testing.assert_allclose(c_pkl.predict(), compiled.predict(), rtol=0.0, atol=0.0)
    np.testing.assert_allclose(c_dict.predict(), compiled.predict(), rtol=0.0, atol=0.0)


def test_compiled_multipole_varying_ap_shot_noise_and_guardrails():
    wmm, k_in = _make_windowed_multipole_model(with_window=True, fog_profile="gaussian")
    compiled = wmm.compile_model(which="cross", nmu=48, vary_ap=True)
    assert compiled.verify_against_multipole_model(wmm) < 1e-12

    # Verify continuous AP integral directly against first-principles Gauss-Legendre
    a_perp, a_par, fg_new, sn = 0.94, 1.07, wmm.f_growth_true * 1.15, 18.5
    pred_dict = compiled.predict(
        alpha_perp=a_perp,
        alpha_parallel=a_par,
        f_growth=fg_new,
        shot_noise=sn,
        return_dict=True,
    )
    mu_nodes, mu_w = np.polynomial.legendre.leggauss(48)
    from scipy.special import eval_legendre

    q_ap = a_perp / a_par
    fac = np.sqrt(1.0 + mu_nodes[None, :] ** 2 * (q_ap**2 - 1.0))
    k_true = (k_in[:, None] / a_perp) * fac
    mu_true = np.clip((mu_nodes[None, :] * q_ap) / fac, -1.0, 1.0)
    kpar_sq = (k_true * mu_true) ** 2
    pk_mm = wmm.matter_power_spectrum_fnc(k_true) / (a_perp**2 * a_par)
    sr1 = wmm.deltav_to_deltar(wmm.sigma_v_1)
    sr2 = wmm.deltav_to_deltar(wmm.sigma_v_2)
    sz1 = wmm.deltaz_to_deltar(wmm.sigma_z_1)
    sz2 = wmm.deltaz_to_deltar(wmm.sigma_z_2)
    kaiser = (
        wmm.tracer_bias_1 * wmm.tracer_bias_2 * wmm.cross_coeff
        + fg_new * (wmm.tracer_bias_1 + wmm.tracer_bias_2) * mu_true**2
        + fg_new**2 * mu_true**4
    )
    fog = np.exp(-0.5 * (sr1**2 + sr2**2 + sz1**2 + sz2**2) * kpar_sq)
    amp = wmm.mean_amp_value(1) * wmm.mean_amp_value(2)
    p_kmu = amp * pk_mm * kaiser * fog + sn
    p_ell_in = {}
    for ell in (0, 2, 4):
        p_ell_in[ell] = (
            (2 * ell + 1)
            / 2.0
            * np.sum(
                p_kmu * eval_legendre(ell, mu_nodes)[None, :] * mu_w[None, :], axis=1
            )
        )
    ref_conv = wmm._window_matrix_obj.apply(p_ell_in)
    for ell in (0, 2, 4):
        np.testing.assert_allclose(
            pred_dict[ell], ref_conv[ell], rtol=1e-12, atol=1e-15
        )

    # Raw ndarray window matrix + include_mean_amp=False + kaiser_rsd=False
    wmm_raw, k_in_r = _make_windowed_multipole_model(
        with_window=False, kaiser_rsd=False
    )
    raw_mat = np.eye(3 * k_in_r.size)
    wmm_raw.set_window_matrix(raw_mat)
    c_raw = wmm_raw.compile_model(
        which="auto_1",
        k_in=k_in_r,
        include_mean_amp=False,
        vary_ap=True,
    )
    assert c_raw.verify_against_multipole_model(wmm_raw) < 1e-12
    assert c_raw.predict(alpha_perp=1.03, alpha_parallel=0.97).shape == (
        3 * k_in_r.size,
    )

    # Fixed-AP isotropic real-space multipoles (kaiser_rsd=False): P_2 = P_4 = 0
    c_raw_fixed = wmm_raw.compile_model(
        which="auto_1",
        k_in=k_in_r,
        include_mean_amp=False,
        vary_ap=False,
    )
    assert c_raw_fixed.verify_against_multipole_model(wmm_raw) < 1e-12
    p_iso = c_raw_fixed.predict(return_dict=True)
    assert np.all(p_iso[0] > 0.0)
    np.testing.assert_allclose(p_iso[2] / p_iso[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(p_iso[4] / p_iso[0], 0.0, atol=1e-12)

    # Verify auto_1 / auto_2 with vary_ap=True and sigma_z=0, plus mismatch assertion
    for w_tr in ("auto_1", "auto_2"):
        wmm_z0, _ = _make_windowed_multipole_model(with_window=True)
        wmm_z0.sigma_z_1 = 0.0
        wmm_z0.sigma_z_2 = 0.0
        cm_z0 = wmm_z0.compile_model(which=w_tr, nmu=16, vary_ap=True)
        assert cm_z0.predict(alpha_perp=0.96, alpha_parallel=1.04).shape == (
            cm_z0.n_out_total,
        )
    cm_bad = CompiledMultipoleModel.from_dict(compiled.to_dict())
    cm_bad.amp_fid *= 2.0
    with pytest.raises(AssertionError, match="CompiledMultipoleModel mismatch"):
        cm_bad.verify_against_multipole_model(wmm)

    # Guardrails
    wmm_nomat, _ = _make_windowed_multipole_model(with_window=False)
    with pytest.raises(ValueError, match="k_in is required"):
        wmm_nomat.compile_model()
    with pytest.raises(ValueError, match="k_in must be non-empty"):
        wmm_nomat.compile_model(k_in=[])
    with pytest.raises(ValueError, match="ells must be non-empty"):
        wmm_nomat.compile_model(k_in=k_in, ells=())
    with pytest.raises(ValueError, match="nmu must be >= 4"):
        wmm_nomat.compile_model(k_in=k_in, nmu=2)
    wmm_badmat = WindowedMultipoleModel(
        band="L", survey="meerklass_2021", tracer_bias_1=1.4, window_matrix=np.eye(3)
    )
    with pytest.raises(ValueError, match="window_matrix column count"):
        wmm_badmat.compile_model(k_in=k_in)
    with pytest.raises(ValueError, match="tracer_bias_2 is not set"):
        wmm_badmat.compile_model(which="cross", k_in=k_in, apply_window=False)

    c_fixed = wmm.compile_model(which="auto_1", vary_ap=False)
    with pytest.raises(ValueError, match="vary_ap=False"):
        c_fixed.predict(alpha_perp=1.05)
    with pytest.raises(ValueError, match="finite and > 0"):
        c_fixed.predict(alpha_perp=-0.5)
    with pytest.raises(ValueError, match="vary_ap=False"):
        c_fixed.predict_batch(alpha_parallel=np.array([1.0, 1.05]))
    with pytest.raises(ValueError, match="finite and > 0"):
        c_fixed.predict_batch(alpha_parallel=np.array([1.0, 0.0]))
