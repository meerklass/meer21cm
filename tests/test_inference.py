import multiprocessing as mp

mp.set_start_method("spawn", force=True)
from meer21cm import PowerSpectrum
import numpy as np
from meer21cm.inference import (
    extract_model_fitting_inputs,
    SamplerEmcee,
    SamplerBase,
    SamplerNautilus,
)
import emcee
import os
import pytest


def test_emcee_run():
    ps = PowerSpectrum(
        band="L",
        survey="meerklass_2021",
        sigma_v_1=100,
        tracer_bias_1=1.5,
        tracer_bias_2=2.0,
    )
    ps._box_len = np.array([500, 500, 500])
    ps._box_ndim = np.array([2, 2, 2])
    ps.propagate_field_k_to_model()
    ps.k1dbins = np.linspace(0.0, 0.03, 3)
    pmodauto, keff, nmodes = ps.get_1d_power(ps.auto_power_tracer_1_model)
    pmodcross, keff, nmodes = ps.get_1d_power(ps.cross_power_tracer_model)
    pmodggauto, keff, nmodes = ps.get_1d_power(ps.auto_power_tracer_2_model)
    ps_dict = extract_model_fitting_inputs(ps)
    data_vector = np.array([pmodauto, pmodcross, pmodggauto]).ravel()
    data_covariance = np.diag(data_vector * 0.1) ** 2
    sampler = SamplerEmcee(
        ps_dict=ps_dict,
        data_vector=data_vector,
        data_covariance=data_covariance,
        params_name=["tracer_bias_1", "sigma_v_1"],
        params_prior=[
            ("uniform", 0.5, 2.5),
            ("gaussian", 100, 10),
        ],
        observables=["hi-auto", "cross", "gg-auto"],
        nwalkers=2,
        nsteps=1,
        nthreads=1,
        mp_backend="multiprocessing",
        save=True,
        save_filename="test_fit.h5",
        save_model_blobs=True,
    )
    assert sampler.log_prior(np.array([1.5, 100])) == 0.0
    sampler = SamplerEmcee(
        ps_dict=ps_dict,
        data_vector=data_vector,
        data_covariance=data_covariance,
        params_name=["tracer_bias_1"],
        params_prior=[
            ("uniform", 0.5, 2.5),
        ],
        observables=["hi-auto", "cross", "gg-auto"],
        nwalkers=2,
        nsteps=1,
        nthreads=1,
        mp_backend="multiprocessing",
        save=True,
        save_filename="test_fit.h5",
        save_model_blobs=True,
    )
    assert sampler.hartlap_factor == 1.0
    assert sampler.percival_factor == 1.0
    sampler.do_hartlap_correction = True
    sampler.do_percival_correction = True
    sampler.num_mocks = 1000000000
    assert np.allclose(sampler.hartlap_factor, 1.0)
    assert np.allclose(sampler.percival_factor, 1.0)
    ll_test = sampler.log_likelihood(np.array([1.5]))[0]
    assert np.isclose(ll_test, 0.0)
    ll_test, blob_test = sampler.log_likelihood(np.array([3]))
    assert not np.isfinite(ll_test)
    assert np.allclose(blob_test, np.zeros((3, 1)))
    sampler.save_model_blobs = False
    # test switching off blob
    ll_test = sampler.log_likelihood(np.array([1.5]))
    assert np.isclose(ll_test, 0.0)
    ll_test = sampler.log_likelihood(np.array([3]))
    assert not np.isfinite(ll_test)
    sampler.save_model_blobs = True
    sampler.run(resume=False, progress=False)
    # run another step
    sampler.nsteps = 2
    sampler.run(resume=True, progress=False)
    backend = emcee.backends.HDFBackend("test_fit.h5")
    assert backend.iteration == 2
    # run another step with reset
    sampler.nsteps = 1
    sampler.run(resume=False, progress=False)
    backend = emcee.backends.HDFBackend("test_fit.h5")
    assert backend.iteration == 1
    points = sampler.get_points()
    assert points.shape == (1, 2, 1)
    blobs = sampler.get_blobs()
    assert blobs.shape == (1, 2, 3, 2)
    log_prob = sampler.get_log_prob()
    assert log_prob.shape == (1, 2)
    sampler.save = False
    sampler.mp_backend = "mpi"
    sampler.nsteps = 1
    mcmc = sampler.run(resume=False, progress=False)
    with pytest.raises(ValueError):
        sampler.get_points()
    with pytest.raises(ValueError):
        sampler.get_blobs()
    points = sampler.get_points(mcmc)
    assert points.shape == (1, 2, 1)
    blobs = sampler.get_blobs(mcmc)
    assert blobs.shape == (1, 2, 3, 2)
    log_prob = sampler.get_log_prob(mcmc)
    assert log_prob.shape == (1, 2)
    os.remove("test_fit.h5")


def test_validate_input():
    ps = PowerSpectrum(
        band="L",
        survey="meerklass_2021",
        sigma_v_1=100,
        tracer_bias_1=1.5,
        tracer_bias_2=2.0,
    )
    ps._box_len = np.array([500, 500, 500])
    ps._box_ndim = np.array([20, 20, 20])
    ps.propagate_field_k_to_model()
    ps.k1dbins = np.linspace(0.05, 0.2, 11)
    ps_dict = extract_model_fitting_inputs(ps)
    data_vector = np.ones(30)
    data_covariance = np.eye(20)
    with pytest.raises(ValueError):
        sampler = SamplerBase(
            ps_dict=ps_dict,
            data_vector=data_vector,
            data_covariance=data_covariance,
            params_name=["tracer_bias_1", "sigma_v_1"],
            params_prior=[
                ("uniform", 0.5, 2.5),
                ("uniform", 0, 400),
            ],
            observables=["hi-auto", "cross", "gg-auto"],
        )
    data_covariance = np.eye(30)
    with pytest.raises(ValueError):
        sampler = SamplerBase(
            ps_dict=ps_dict,
            data_vector=data_vector,
            data_covariance=data_covariance,
            params_name=["tracer_bias_1", "sigma_v_1"],
            params_prior=[
                ("uniform", 0.5, 2.5),
                ("uniform", 0, 400),
                ("uniform", 0, 400),
            ],
        )
    with pytest.raises(ValueError):
        sampler = SamplerBase(
            ps_dict=ps_dict,
            data_vector=data_vector,
            data_covariance=data_covariance,
            params_name=["tracer_bias_1", "sigma_v_1"],
            params_prior=[
                ("uniform", 0.5, 2.5),
                ("uniform", 0, 400),
            ],
            # wrong observable name
            observables=["gg-cross"],
        )


def test_nautilus_run():
    ps = PowerSpectrum(
        band="L",
        survey="meerklass_2021",
        sigma_v_1=100,
        tracer_bias_1=1.5,
        tracer_bias_2=2.0,
    )
    ps._box_len = np.array([500, 500, 500])
    ps._box_ndim = np.array([20, 20, 20])
    ps.propagate_field_k_to_model()
    ps.k1dbins = np.linspace(0.05, 0.2, 11)
    pmodauto, keff, nmodes = ps.get_1d_power(ps.auto_power_tracer_1_model)
    pmodcross, keff, nmodes = ps.get_1d_power(ps.cross_power_tracer_model)
    pmodggauto, keff, nmodes = ps.get_1d_power(ps.auto_power_tracer_2_model)
    ps_dict = extract_model_fitting_inputs(ps)
    data_vector = np.array([pmodauto, pmodcross, pmodggauto]).ravel()
    data_covariance = np.diag(data_vector * 0.1) ** 2
    sampler = SamplerNautilus(
        ps_dict=ps_dict,
        data_vector=data_vector,
        data_covariance=data_covariance,
        # nautilus requires minumum 2 parameters
        params_name=["tracer_bias_1", "sigma_v_1"],
        params_prior=[
            ("uniform", 0.5, 2.5),
            ("gaussian", 100, 10),
        ],
        observables=["hi-auto", "cross", "gg-auto"],
        n_live_points=3,
        f_live=0.01,
        n_shell=1,
        n_eff=10000,
        nthreads=1,
        save=True,
        save_filename="tests/test_fit2.h5",
        save_model_blobs=True,
        timeout=1,
    )
    ll, blob = sampler.compute_log_likelihood(np.array([1.5, 100]))
    assert np.isclose(ll, 0.0)
    assert blob.shape == (3, 10)
    sampler.save_model_blobs = False
    sampler.run(resume=False, progress=False, run_sampler=False)
    points, log_w, log_l = sampler.get_posterior()
    sampler.save = False
    sampler.mp_backend = "mpi"
    sampler.run(resume=False, progress=False, run_sampler=False)
    # os.remove("test_fit2.h5")


def test_sampler_compiled_equivalence_and_fallback(tmp_path):
    from meer21cm.telescope import dish_beam_sigma

    ps = PowerSpectrum(
        band="L",
        survey="meerklass_2021",
        sigma_v_1=120.0,
        tracer_bias_1=1.5,
        tracer_bias_2=2.0,
        mean_amp_1="average_hi_temp",
    )
    ps.sigma_beam_ch = dish_beam_sigma(13.5, ps.nu)
    ps.include_beam = [True, False]
    ps.box_len = np.array([400.0, 400.0, 400.0])
    ps.box_ndim = np.array([9, 9, 9])
    ps.propagate_field_k_to_model()
    ps.k1dbins = np.linspace(0.03, 0.12, 5)
    p_hi, _, _ = ps.get_1d_power(ps.auto_power_tracer_1_model)
    p_cr, _, _ = ps.get_1d_power(ps.cross_power_tracer_model)
    p_gg, _, _ = ps.get_1d_power(ps.auto_power_tracer_2_model)
    ps_dict = extract_model_fitting_inputs(ps)
    data_vec = np.concatenate([p_hi, p_cr, p_gg])
    cov = np.diag(np.maximum(np.abs(data_vec) * 0.1, 1e-6)) ** 2

    # When sigma_beam_ch is None in ps_dict, auto falls back and True raises
    ps_dict_nobeam = dict(ps_dict, sigma_beam_ch=None, include_beam=[False, False])
    s_nb_auto = SamplerBase(
        ps_dict=ps_dict_nobeam,
        data_vector=data_vec,
        data_covariance=cov,
        params_name=["tracer_bias_1", "sigma_beam_ch"],
        params_prior=[("uniform", 0.5, 2.5), ("uniform", 0.2, 1.0)],
        observables=["hi-auto", "cross", "gg-auto"],
        use_compiled="auto",
    )
    assert s_nb_auto.compiled_model is None
    with pytest.raises(ValueError, match="sigma_beam_ch"):
        SamplerBase(
            ps_dict=ps_dict_nobeam,
            data_vector=data_vec,
            data_covariance=cov,
            params_name=["tracer_bias_1", "sigma_beam_ch"],
            params_prior=[("uniform", 0.5, 2.5), ("uniform", 0.2, 1.0)],
            observables=["hi-auto", "cross", "gg-auto"],
            use_compiled=True,
        )

    params = ["omega_hi", "tracer_bias_1", "sigma_v_1", "sigma_beam_ch"]
    priors = [
        ("uniform", 1e-4, 2e-3),
        ("uniform", 0.5, 2.5),
        ("uniform", 0.0, 400.0),
        ("uniform", 0.2, 1.0),
    ]
    s_auto = SamplerBase(
        ps_dict=ps_dict,
        data_vector=data_vec,
        data_covariance=cov,
        params_name=params,
        params_prior=priors,
        observables=["hi-auto", "cross", "gg-auto"],
        use_compiled="auto",
    )
    s_legacy = SamplerBase(
        ps_dict=ps_dict,
        data_vector=data_vec,
        data_covariance=cov,
        params_name=params,
        params_prior=priors,
        observables=["hi-auto", "cross", "gg-auto"],
        use_compiled=False,
    )
    assert s_auto.compiled_model is not None
    assert s_auto.compiled_model.vary_beam is True
    assert s_legacy.compiled_model is None

    pt = np.array([ps.omega_hi_z_mean * 1.15, 1.72, 185.0, 0.52])
    mv_c = s_auto.get_model_vector(pt)
    mv_l = s_legacy.get_model_vector(pt)
    assert mv_c.shape == mv_l.shape == (3, 4)
    np.testing.assert_allclose(mv_c, mv_l, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(
        s_auto.compute_log_likelihood(pt),
        s_legacy.compute_log_likelihood(pt),
        rtol=1e-12,
        atol=1e-12,
    )

    # Batch likelihood matches scalar likelihood
    pts_batch = np.array(
        [
            [ps.omega_hi_z_mean, 1.5, 120.0, 0.45],
            pt,
        ]
    )
    ll_batch_c = s_auto.compute_log_likelihood_batch(pts_batch)
    ll_batch_l = s_legacy.compute_log_likelihood_batch(pts_batch)
    np.testing.assert_allclose(ll_batch_c, ll_batch_l, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        s_auto.compute_log_likelihood_batch(pt),
        np.array([s_auto.compute_log_likelihood(pt)]),
        rtol=1e-13,
    )

    # Automatic fallback for CAMB cosmology parameter (sigma8_cold)
    s_cosmo = SamplerBase(
        ps_dict=ps_dict,
        data_vector=data_vec,
        data_covariance=cov,
        params_name=["sigma8_cold", "tracer_bias_1"],
        params_prior=[("uniform", 0.6, 1.0), ("uniform", 0.5, 2.5)],
        observables=["hi-auto", "cross", "gg-auto"],
        use_compiled="auto",
    )
    assert s_cosmo.compiled_model is None

    # use_compiled=True rejects unsupported CAMB parameters
    with pytest.raises(ValueError, match="not supported"):
        SamplerBase(
            ps_dict=ps_dict,
            data_vector=data_vec,
            data_covariance=cov,
            params_name=["sigma8_cold"],
            params_prior=[("uniform", 0.6, 1.0)],
            observables=["hi-auto", "cross", "gg-auto"],
            use_compiled=True,
        )

    # Standalone compiled_model without ps_dict (including AP params and real nautilus run)
    compiled_ap = ps.compile_model(
        observables=("cross",),
        ells=(0, 2),
        vary_ap=True,
        vary_beam=False,
    )
    d_ap = compiled_ap.predict()
    cov_ap = np.diag(np.maximum(np.abs(d_ap) * 0.1, 1e-6)) ** 2
    s_naut = SamplerNautilus(
        ps_dict=None,
        data_vector=d_ap,
        data_covariance=cov_ap,
        params_name=["tracer_bias_1", "alpha_perp", "alpha_parallel"],
        params_prior=[
            ("uniform", 1.2, 1.8),
            ("uniform", 0.9, 1.1),
            ("uniform", 0.9, 1.1),
        ],
        n_live_points=12,
        f_live=0.5,
        n_eff=20,
        nthreads=1,
        save=True,
        save_filename=str(tmp_path / "ap_naut.h5"),
        compiled_model=compiled_ap,
    )
    assert s_naut._use_vectorized_nautilus is True
    assert s_naut.model_blob_shape == (1, 2, 4)
    naut_obj = s_naut.run(resume=False, progress=False, run_sampler=True)
    pts, lw, ll = s_naut.get_posterior(naut_obj)
    assert pts.shape[1] == 3
    pts2, lw2, ll2 = s_naut.get_posterior()
    assert pts2.shape == pts.shape
    with pytest.raises(ValueError, match="get_model_instance requires ps_dict"):
        s_naut.get_model_instance([1.5, 1.0, 1.0])

    # Standalone compiled_model in SamplerEmcee with ps_dict=None
    s_em = SamplerEmcee(
        ps_dict=None,
        data_vector=d_ap,
        data_covariance=cov_ap,
        params_name=["tracer_bias_1", "alpha_perp"],
        params_prior=[("uniform", 1.2, 1.8), ("uniform", 0.9, 1.1)],
        nwalkers=4,
        nsteps=2,
        nthreads=1,
        save_model_blobs=True,
        compiled_model=compiled_ap,
    )
    em_obj = s_em.run(resume=False, progress=False, run_sampler=True)
    assert s_em.get_points(em_obj).shape == (2, 4, 2)
    assert s_em.get_blobs(em_obj).shape == (2, 4, 2, 4)

    # Multi-process vectorized SamplerNautilus (nthreads=2 -> pool=(None, pool))
    s_naut_mp = SamplerNautilus(
        ps_dict=None,
        data_vector=d_ap,
        data_covariance=cov_ap,
        params_name=["tracer_bias_1", "alpha_perp"],
        params_prior=[("uniform", 1.2, 1.8), ("uniform", 0.9, 1.1)],
        n_live_points=8,
        nthreads=2,
        save=False,
        compiled_model=compiled_ap,
    )
    s_naut_mp.run(resume=False, progress=False, run_sampler=False)

    # Bad mp_backend guardrail
    s_naut_mp.mp_backend = "invalid"
    with pytest.raises(ValueError, match="Unknown mp_backend"):
        s_naut_mp.run(resume=False, progress=False, run_sampler=False)

    # Legacy multi-ell shape + _default_init_param prior fallbacks
    s_leg_ell = SamplerBase(
        ps_dict=ps_dict,
        data_vector=np.tile(data_vec, 2),
        data_covariance=np.eye(2 * data_vec.size),
        params_name=["tracer_bias_1"],
        params_prior=[("uniform", 0.5, 2.5)],
        observables=["hi-auto", "cross", "gg-auto"],
        ells=(0, 2),
        use_compiled=False,
    )
    assert s_leg_ell.model_blob_shape == (3, 2, 4)
    assert s_leg_ell.get_model_vector([1.5]).shape == (3, 2, 4)
    assert s_leg_ell._default_init_param("unknown_p", ("uniform", 2.0, 4.0)) == 3.0
    assert s_leg_ell._default_init_param("unknown_p", ("gaussian", 1.25, 0.1)) == 1.25

    # CompiledMultipoleModel passed directly to SamplerBase
    from meer21cm import WindowedMultipoleModel

    wmm = WindowedMultipoleModel(
        band="L", survey="meerklass_2021", tracer_bias_1=1.5, window_ells=(0, 2)
    )
    cm_mult = wmm.compile_model(
        which="auto_1", k_in=np.linspace(0.02, 0.15, 6), apply_window=False
    )
    d_m = cm_mult.predict()
    s_mult = SamplerBase(
        ps_dict=None,
        data_vector=d_m,
        data_covariance=np.eye(d_m.size),
        params_name=["tracer_bias_1", "shot_noise"],
        params_prior=[("uniform", 0.5, 2.5), ("uniform", -10.0, 10.0)],
        compiled_model=cm_mult,
    )
    assert s_mult.model_blob_shape == (2, 6)
    assert np.isclose(s_mult.compute_log_likelihood([1.5, 0.0]), 0.0)

    # Generic custom compiled_model (neither CompiledPowerSpectrumModel nor CompiledMultipoleModel)
    class _LinearSurrogate:
        n_out_total = 4

        def __init__(self, template):
            self.template = np.asarray(template, dtype=float)

        def predict(self, tracer_bias_1=1.0):
            return tracer_bias_1 * self.template

        def predict_batch(self, tracer_bias_1):
            return (
                np.asarray(tracer_bias_1, dtype=float)[:, None] * self.template[None, :]
            )

    surr = _LinearSurrogate(np.linspace(1.0, 4.0, 4))
    d_surr = surr.predict(tracer_bias_1=1.5)
    s_surr = SamplerBase(
        ps_dict=None,
        data_vector=d_surr,
        data_covariance=np.eye(4),
        params_name=["tracer_bias_1"],
        params_prior=[("uniform", 0.5, 2.5)],
        compiled_model=surr,
    )
    assert s_surr.model_blob_shape == (4,)
    assert np.isclose(s_surr.compute_log_likelihood([1.5]), 0.0)
    np.testing.assert_allclose(
        s_surr.compute_log_likelihood_batch([[1.5], [2.0]]),
        np.array([0.0, -0.5 * np.sum((0.5 * surr.template) ** 2)]),
        rtol=1e-13,
    )

    # Validation guardrails
    with pytest.raises(ValueError, match="Either ps_dict or compiled_model"):
        SamplerBase(None, d_m, np.eye(d_m.size), ["tracer_bias_1"], [("uniform", 0, 2)])
    with pytest.raises(ValueError, match="use_compiled must be"):
        SamplerBase(
            ps_dict,
            data_vec,
            cov,
            ["tracer_bias_1"],
            [("uniform", 0.5, 2.5)],
            observables=["hi-auto", "cross", "gg-auto"],
            use_compiled="maybe",
        )
    with pytest.raises(ValueError, match="outputs"):
        SamplerBase(
            None,
            np.ones(3),
            np.eye(3),
            ["tracer_bias_1"],
            [("uniform", 0.5, 2.5)],
            compiled_model=compiled_ap,
        )
    with pytest.raises(ValueError, match="vary_ap=False"):
        SamplerBase(
            None,
            d_m,
            np.eye(d_m.size),
            ["alpha_perp"],
            [("uniform", 0.9, 1.1)],
            compiled_model=cm_mult,
        )
    with pytest.raises(ValueError, match="not supported"):
        SamplerBase(
            None,
            d_m,
            np.eye(d_m.size),
            ["sigma8_cold"],
            [("uniform", 0.6, 1.0)],
            compiled_model=cm_mult,
        )
    with pytest.raises(ValueError, match="vary_beam=False"):
        SamplerBase(
            None,
            d_ap,
            cov_ap,
            ["beam_scale"],
            [("uniform", 0.8, 1.2)],
            compiled_model=compiled_ap,
        )
    with pytest.raises(ValueError, match="ells must be non-empty"):
        SamplerBase(
            ps_dict,
            data_vec,
            cov,
            ["tracer_bias_1"],
            [("uniform", 0.5, 2.5)],
            observables=["hi-auto", "cross", "gg-auto"],
            ells=(),
        )


def test_percival_factor_divides_inverse_covariance():
    """Percival et al. (2014) Eq. 18 inflates parameter covariance (divides C^-1 by m_1)."""
    cov = np.eye(10) * 2.0
    sb = SamplerBase(
        ps_dict={},
        data_vector=np.ones(10),
        data_covariance=cov,
        params_name=["a", "b"],
        params_prior=[("uniform", 0.0, 1.0), ("uniform", 0.0, 1.0)],
        do_hartlap_correction=True,
        do_percival_correction=True,
        num_mocks=50,
    )
    assert sb.percival_factor > 1.0
    expected = (sb.hartlap_factor / sb.percival_factor) * np.linalg.inv(cov)
    np.testing.assert_allclose(sb.inverse_covariance, expected, rtol=1e-14)
