import warnings

import numpy as np
from meer21cm.power import *
import pytest
from scipy.signal import windows
from meer21cm import PowerSpectrum
from meer21cm.util import (
    center_to_edges,
    create_wcs,
    f_21,
    find_ch_id,
    radec_to_indx,
    redshift_to_freq,
)
from meer21cm.mock import generate_gaussian_field


def test_nyquist_k():
    box_len = np.array([100, 200, 60])
    box_dim = np.array([10, 20, 6])
    delta_x = np.zeros(box_dim)
    ps = FieldPowerSpectrum(
        delta_x,
        box_len,
        unitless_1=True,
        mean_center_1=True,
    )
    k_1 = [np.abs(ps.k_vec[i]).max() for i in range(3)]
    assert np.allclose(k_1, ps.k_nyquist)


def test_get_x_vector():
    box_len = np.array([100, 200, 60])
    box_dim = np.array([10, 20, 6])
    box_resol = box_len / box_dim
    xvec = get_x_vector(box_dim, box_resol)
    for i in range(3):
        xbins_i = center_to_edges(xvec[i])
        assert xbins_i[0] == 0.0
        assert xbins_i[-1] == box_len[i]
        assert np.diff(xbins_i).mean() == box_resol[i]


def test_get_k_vector():
    box_len = np.array([100, 200, 60])
    box_dim = np.array([10, 20, 6])
    box_resol = box_len / box_dim
    kvec = get_k_vector(box_dim, box_resol)
    for i in range(3):
        kvec_i = kvec[i]
        assert np.abs(kvec_i).max() == np.pi / box_resol[i]
        assert np.abs(kvec_i[kvec_i != 0]).min() == 2 * np.pi / box_len[i]


def test_get_vec_mode():
    vec1 = np.linspace(0, 5, 6)
    vec2 = np.linspace(8, 10, 3)
    vec3 = np.linspace(15, 19, 5)
    mode1 = get_vec_mode((vec1, vec2, vec3))
    mode2 = np.sqrt(
        vec1[:, None, None] ** 2 + vec2[None, :, None] ** 2 + vec3[None, None, :] ** 2
    )
    assert np.allclose(mode1, mode2)


def test_get_fourier_density():
    rand_arr = np.random.normal(size=(50, 50, 50))
    rand_fourier = get_fourier_density(rand_arr, norm="ortho")
    assert np.abs(np.std(rand_fourier) - 1.0) < 5e-2
    assert np.abs(np.mean(rand_fourier)) < 5e-2
    assert np.abs((np.abs(rand_fourier) ** 2).mean() - 1) < 5e-2
    rand_arr += 1
    rand_fourier = get_fourier_density(
        rand_arr,
        mean_center=True,
        unitless=True,
        norm="ortho",
    )
    assert np.abs(np.std(rand_fourier) - 1.0) < 5e-2
    assert np.abs(np.mean(rand_fourier)) < 5e-2
    assert np.abs((np.abs(rand_fourier) ** 2).mean() - 1) < 5e-2


def test_get_power_spectrum():
    complex_rand = np.random.normal(size=100000) + 1j * np.random.normal(size=100000)
    complex_rand /= np.sqrt(2)
    power_3d = get_power_spectrum(complex_rand, [1, 1, 1], weights=np.ones(100000))
    assert np.abs(power_3d.mean() - 1) < 2e-2
    assert np.abs(power_3d.std() - 1) < 2e-2
    spindx = np.random.uniform(-3, 0)
    box_len = np.array([100, 50, 100])
    box_dim = np.array([100, 200, 60])
    box_resol = box_len / box_dim
    kvec = get_k_vector(box_dim, box_resol)
    kmode = get_vec_mode(kvec)
    ps = kmode ** (spindx)
    ps[0, 0, 0] = 0.0
    delta_x = generate_gaussian_field(box_dim, box_len, ps, None)
    # note that, generate_gaussian_field deliberately does not use get_fourier_density
    delta_fourier = get_fourier_density(delta_x)
    mean_power = (
        (get_power_spectrum(delta_fourier, box_len) / kmode ** (spindx))[kmode > 0]
    ).mean()
    assert np.abs(mean_power - 1) < 0.1
    # test poisson galaxies
    delta_x = np.zeros(100**3)
    num_g = 1000
    rand_choice = np.random.choice(np.arange(100**3), num_g, replace=False)
    delta_x[rand_choice] += 1.0
    delta_x = delta_x.reshape((100, 100, 100))
    delta_fourier = get_fourier_density(delta_x, mean_center=True, unitless=True)
    power_3d = get_power_spectrum(delta_fourier, np.array([100, 100, 100]))
    power_sn = 1e6 / num_g
    assert np.abs(power_3d.mean() / power_sn - 1) < 5e-2
    assert np.abs(power_3d.std() / power_sn - 1) < 5e-2


def test_FieldPowerSpectrum():
    box_len = np.array([100, 50, 100])
    box_dim = np.array([100, 200, 60])
    box_resol = box_len / box_dim
    kvec = get_k_vector(box_dim, box_resol)
    kmode = get_vec_mode(kvec)
    delta_x = np.zeros(box_dim).ravel()
    num_g = 10000
    rand_choice = np.random.choice(np.arange(np.prod(box_dim)), num_g, replace=False)
    delta_x[rand_choice] += 1.0
    delta_x = delta_x.reshape(box_dim)
    sn = get_shot_noise(
        delta_x,
        box_len,
    )
    ps = FieldPowerSpectrum(
        delta_x,
        box_len,
        unitless_1=True,
        mean_center_1=True,
    )
    ps.box_len
    ps.box_resol
    ps.box_ndim
    ps.x_vec
    ps.x_mode
    for i in range(3):
        assert np.allclose(ps.k_vec[i], kvec[i])
    assert np.allclose(ps.k_mode, kmode)
    ps.k_perp
    ps.k_para
    ps.fourier_field_2
    ps.auto_power_3d_2
    ps.cross_power_3d
    ps.get_fourier_field_2()
    power = ps.auto_power_3d_1
    assert np.abs((power - sn).mean() / sn) < 2e-2

    ps = FieldPowerSpectrum(
        delta_x,
        box_len,
        unitless_1=True,
        mean_center_1=True,
        field_2=delta_x,
        mean_center_2=True,
        unitless_2=True,
    )
    power = ps.auto_power_3d_2
    assert np.abs((power.mean() - sn) / sn) < 2e-2
    power = ps.cross_power_3d
    assert np.abs((power.mean() - sn) / sn) < 2e-2

    ps = PowerSpectrum(
        delta_x,
        box_len,
        model_k_from_field=True,
        unitless_1=True,
        mean_center_1=True,
        field_2=delta_x,
        mean_center_2=True,
        unitless_2=True,
        k1dbins=np.linspace(0.1, 0.5, 5),
    )
    power = ps.auto_power_3d_2
    assert np.abs((power.mean() - sn) / sn) < 2e-2
    power = ps.cross_power_3d
    assert np.abs((power.mean() - sn) / sn) < 2e-2
    p1d, k1d, nmodes = ps.get_1d_power("cross_power_3d")


def test_get_shot_noise():
    # test poisson galaxies
    delta_x = np.zeros(100**3)
    num_g = 10000
    rand_choice = np.random.choice(np.arange(100**3), num_g, replace=False)
    delta_x[rand_choice] += 1.0
    delta_x = delta_x.reshape((100, 100, 100))
    box_len = np.array([100, 100, 100])
    power = get_shot_noise(
        delta_x,
        box_len,
    )
    power_sn = 1e6 / num_g
    assert power == power_sn
    # give weights
    weights = np.random.uniform(0, 1, size=delta_x.shape)
    power = get_shot_noise(
        delta_x,
        box_len,
        weights=weights,
    )
    # accuracy depends of num_g
    assert np.abs(power - power_sn) / power_sn < 2e-2


def test_raise_error():
    delta_x = np.ones([100, 100, 100])
    box_len = [1, 1, 1]
    delta_2 = np.ones([2, 2, 2])
    with pytest.raises(AssertionError):
        ps = PowerSpectrum(delta_x, box_len, field_2=delta_2)


def test_bin_functions():
    power_3d = np.ones([10, 10, 5])
    k_perp = np.linspace(0, 99, 100).reshape((10, 10))
    kperp_edges = np.linspace(0, 100, 11)
    power_cy = bin_3d_to_cy(
        power_3d,
        k_perp,
        kperp_edges,
    )
    assert np.allclose(power_cy.shape, [5, 10])
    assert np.allclose(power_cy, np.ones_like(power_cy))
    power_3d = np.linspace(0, 9, 10)
    k_mode = np.linspace(90, 99, 10)
    k1d_edges = np.linspace(90, 100, 11)
    ps1d, ps1derr, k1deff, nmodes = bin_3d_to_1d(
        power_3d,
        k_mode,
        k1d_edges,
        error=True,
    )
    assert np.allclose(ps1d, np.linspace(0, 9, 10))
    assert np.allclose(k1deff, k_mode)
    assert np.allclose(nmodes, np.ones_like(nmodes))
    assert np.allclose(ps1derr, np.zeros_like(nmodes))
    ps1d, k1deff, _ = bin_3d_to_1d(
        power_3d,
        k_mode,
        k1d_edges,
        error=False,
    )


def test_propagate_field_k_to_model():
    ps = PowerSpectrum(
        survey="meerklass_2021",
        band="L",
        true_cosmology="Planck15",
        fiducial_cosmology="WMAP1",
    )
    ps.get_enclosing_box()
    kmode_test = (
        ps.k_mode
        * ps.alpha_AP ** (1 / 3)
        / ps.alpha_iso
        * (1 + ps.mu_mode**2 * (1 / ps.alpha_AP**2 - 1)) ** (1 / 2)
    )
    assert np.allclose(ps.kmode, kmode_test)
    mumode_test = (
        ps.mu_mode
        / ps.alpha_AP
        * (1 + ps.mu_mode**2 * (1 / ps.alpha_AP**2 - 1)) ** (-1 / 2)
    )
    assert np.allclose(ps.mumode, mumode_test)


def test_cy_power_in_ps():
    ps = PowerSpectrum(
        kaiser_rsd=False,
    )
    ps.box_len = np.array([1000, 1000, 1000])
    ps.box_ndim = np.array([20, 20, 20])
    ps.propagate_field_k_to_model()
    ps.kperpbins = np.linspace(0, 0.09, 10)
    ps.kparabins = np.linspace(0, 0.06, 7)
    pscy, _ = ps.get_cy_power(
        "auto_power_matter_model",
    )
    kperpcen = (ps.kperpbins[1:] + ps.kperpbins[:-1]) / 2
    kparacen = (ps.kparabins[1:] + ps.kparabins[:-1]) / 2
    k_1d = np.sqrt(kperpcen[:, None] ** 2 + kparacen[None, :] ** 2)
    assert np.all(np.abs(ps.matter_power_spectrum_fnc(k_1d) / pscy - 1) < 1e-1)


def test_power_weights_renorm():
    # uniform weights should give 1
    weights = np.ones([10, 10, 10])
    assert np.allclose(power_weights_renorm(weights, weights), 1)
    assert np.allclose(power_weights_renorm(None, weights), 1)
    assert np.allclose(power_weights_renorm(weights, None), 1)
    assert np.allclose(power_weights_renorm(None, None), 1)

    # random noise, with random taper
    field_1 = np.random.normal(size=[100, 100, 101])
    power_1 = np.abs(np.fft.rfft(field_1)) ** 2
    taper_1 = np.random.uniform(0, 1, size=[100, 100, 101])
    taper_2 = np.random.uniform(0, 1, size=[100, 100, 101])
    assert np.allclose(
        get_modelpk_conv(power_1, taper_1, None).mean(), power_1.mean(), rtol=1e-2
    )
    assert np.allclose(
        get_modelpk_conv(power_1, None, taper_2).mean(), power_1.mean(), rtol=1e-2
    )
    assert np.allclose(
        get_modelpk_conv(power_1, None, None).mean(), power_1.mean(), rtol=1e-2
    )
    assert np.allclose(
        get_modelpk_conv(power_1, taper_1, taper_1).mean(), power_1.mean(), rtol=1e-2
    )
    assert np.allclose(
        get_modelpk_conv(power_1, taper_2, taper_2).mean(), power_1.mean(), rtol=1e-2
    )
    assert np.allclose(
        get_modelpk_conv(power_1, taper_1, taper_2).mean(), power_1.mean(), rtol=1e-2
    )

    # try a random thermal noise
    box_len = np.array([80, 50, 100])
    box_dim = np.array([100, 200, 41])
    rand_noise = np.random.normal(size=box_dim)
    ps = PowerSpectrum(
        rand_noise,
        box_len,
        unitless_1=False,
        mean_center_1=False,
    )
    # without taper
    power1 = ps.auto_power_3d_1
    floor1 = power1.mean()
    # with taper
    taper = windows.blackmanharris(box_dim[1])
    taper = taper[None, :, None] * np.ones(box_dim)
    ps = PowerSpectrum(
        rand_noise,
        box_len,
        unitless_1=False,
        mean_center_1=False,
        weights_grid_1=taper,
    )
    power2 = ps.auto_power_3d_1
    floor2 = power2.mean()
    assert np.abs((floor2 - floor1) / floor1) < 1e-2
    # test with one weight and no second weight
    ps = PowerSpectrum(
        rand_noise,
        box_len,
        unitless_1=False,
        mean_center_1=False,
        weights_grid_1=taper,
        field_2=rand_noise,
        mean_center_2=False,
        unitless_2=False,
    )
    power3 = ps.cross_power_3d
    floor3 = power3.mean()
    assert np.abs((floor3 - floor1) / floor1) < 1e-2
    # test clear cache for fields
    ps.field_1 = rand_noise
    # an update should clean fourier field
    assert ps._fourier_field_1 is None
    ps.field_2 = rand_noise
    assert ps._fourier_field_2 is None
    ps = PowerSpectrum(
        rand_noise,
        box_len,
        unitless_1=False,
        mean_center_1=False,
        weights_grid_1=taper,
        field_2=rand_noise,
        mean_center_2=False,
        unitless_2=False,
    )
    power3 = ps.cross_power_3d
    ps.weights_grid_1 = taper
    ps.weights_grid_2 = taper
    # an update should clean fourier field
    assert ps._fourier_field_1 is None
    assert ps._fourier_field_2 is None
    # test invoking
    ps.box_len
    ps.box_resol
    ps.box_ndim
    assert power_weights_renorm(None) == 1.0


def test_get_modelpk_conv():
    box_dim = np.array([100, 200, 40])
    test_ps = np.ones([100, 200, 21])
    # uniform weights
    test_ps_conv = get_modelpk_conv(
        test_ps, weights1_in_real=np.ones(box_dim), weights2=None, renorm=True
    )
    assert np.allclose(test_ps, test_ps_conv)
    # test a taper with ps with a spectral index
    field = PowerSpectrum(
        field_1=np.ones(box_dim),
        box_len=box_dim,
    )
    kmode = field.k_mode
    test_ps = np.zeros_like(kmode)
    # ns = 2
    test_ps[kmode != 0] = kmode[kmode != 0] ** (-2)
    # any direction would do
    taper = windows.blackmanharris(box_dim[0])[:, None, None] + np.zeros(box_dim)
    test_ps_conv = get_modelpk_conv(test_ps, weights1_in_real=taper, weights2=taper)
    # p * k^2 should be one
    assert np.abs((test_ps_conv * kmode**2).mean() - 1) < 1e-3
    # mode-mixing is small, so every k-mode should also be p * k^2 about 1, litte var
    assert (test_ps_conv * kmode**2).std() < 1e-2


def test_get_gaussian_noise_floor():
    box_len = np.array([80, 50, 100])
    box_dim = np.array([100, 200, 41])
    box_resol = box_len / box_dim
    rand_noise = np.random.normal(size=box_dim)
    ps = PowerSpectrum(
        rand_noise,
        box_len,
        unitless_1=False,
        mean_center_1=False,
    )
    power = ps.auto_power_3d_1
    floor1 = ps.auto_power_3d_1.mean()
    floor2 = get_gaussian_noise_floor(
        1,
        box_dim,
        box_volume=np.prod(ps.box_len),
    )
    assert np.abs((floor1 - floor2) / floor1) < 2e-2
    # test weights
    counts = np.random.randint(1, 100, size=rand_noise.shape)
    rand_noise = rand_noise / np.sqrt(counts)
    ps = PowerSpectrum(
        rand_noise,
        box_len,
        unitless_1=False,
        mean_center_1=False,
    )
    power = ps.auto_power_3d_1
    floor1 = ps.auto_power_3d_1.mean()
    floor2 = get_gaussian_noise_floor(
        1,
        box_dim,
        box_volume=np.prod(ps.box_len),
        counts=counts,
    )
    assert np.abs((floor1 - floor2) / floor1) < 2e-2


# def test_get_independent_fourier_modes():
#    rand_int = np.random.randint(2, 50)
#    box_dim = np.array([2 * rand_int, 2 * rand_int, 2 * rand_int])
#    indep_modes = get_independent_fourier_modes(box_dim)
#    assert indep_modes.sum() == np.prod(box_dim) - (np.prod(box_dim - 1) // 2)
#    box_dim += 1
#    indep_modes = get_independent_fourier_modes(box_dim)
#    assert indep_modes.sum() == np.prod(box_dim) // 2 + 1


def test_model_in_real_space():
    model = ModelPowerSpectrum(kaiser_rsd=False)
    # have mu=1, but no rsd
    model.mumode = np.ones_like(model.kmode)
    model.tracer_bias_1 = 2.0
    matter_ps_real = model.matter_power_spectrum_fnc(model.kmode)
    assert np.allclose(model.auto_power_tracer_1_model, matter_ps_real * 4)
    model.tracer_bias_2 = 3.0
    assert np.allclose(model.auto_power_tracer_2_model, matter_ps_real * 9)
    assert np.allclose(model.cross_power_tracer_model, matter_ps_real * 6)


def test_power_kmu_mean_amp_none_and_tracer_2():
    """Cover mean_amp=None → 1, auto_2 / cross with mean_amp, and bad which."""
    model = ModelPowerSpectrum(
        kaiser_rsd=False,
        tracer_bias_1=2.0,
        tracer_bias_2=3.0,
        mean_amp_1=None,
        mean_amp_2=None,
    )
    assert model.mean_amp_value(1) == 1.0
    assert model.mean_amp_value(2) == 1.0

    p1 = model.power_kmu("auto_1", include_mean_amp=True)
    p2 = model.power_kmu("auto_2", include_mean_amp=True)
    px = model.power_kmu("cross", include_mean_amp=True)
    np.testing.assert_allclose(p1, model.auto_power_tracer_1_model_noobs)
    np.testing.assert_allclose(p2, model.auto_power_tracer_2_model_noobs)
    np.testing.assert_allclose(px, model.cross_power_tracer_model_noobs)

    model.mean_amp_1 = 2.0
    model.mean_amp_2 = 5.0
    np.testing.assert_allclose(
        model.power_kmu("auto_2", include_mean_amp=True),
        model.auto_power_tracer_2_model_noobs * 25.0,
    )
    np.testing.assert_allclose(
        model.power_kmu("cross", include_mean_amp=True),
        model.cross_power_tracer_model_noobs * 2.0 * 5.0,
    )
    with pytest.raises(ValueError, match="auto_1"):
        model.power_kmu("auto_3")


def test_get_theory_multipoles_kmu_on_model():
    model = ModelPowerSpectrum(kaiser_rsd=False, tracer_bias_1=1.0, mean_amp_1=1.0)
    k_in = np.geomspace(0.05, 0.3, 12)
    # ModelPowerSpectrum has no los → no warning
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        raw = model.get_theory_multipoles_kmu(k_in, ells=(0, 2), nmu=32, which="auto_1")
    assert not any(issubclass(w.category, UserWarning) for w in caught)
    assert raw["P_ell"][0].shape == k_in.shape
    assert np.all(np.isfinite(raw["P_ell"][0]))


def test_get_theory_multipoles_kmu_warns_for_global_los():
    from meer21cm.power import PowerSpectrum

    box_len = np.array([80.0, 80.0, 80.0])
    field = np.ones((8, 8, 8))
    ps = PowerSpectrum(
        field,
        box_len,
        los="global",
        tracer_bias_1=1.0,
        mean_amp_1=1.0,
        kaiser_rsd=False,
        include_beam=[False, False],
        include_sky_sampling=[False, False],
        model_k_from_field=True,
    )
    k_in = np.geomspace(0.05, 0.3, 8)
    with pytest.warns(UserWarning, match="get_1d_power"):
        ps.get_theory_multipoles_kmu(k_in, ells=(0,), nmu=16, which="auto_1")


def test_warn_continuous_multipoles_skips_nonglobal_los():
    """``los`` present but not ``'global'`` → no continuous-multipole warning."""
    model = ModelPowerSpectrum(kaiser_rsd=False, tracer_bias_1=1.0, mean_amp_1=1.0)
    model.los = "endpoint"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model._warn_if_global_los_for_continuous_multipoles()
    assert not any(issubclass(w.category, UserWarning) for w in caught)


@pytest.mark.parametrize("fog_profile", ["gaussian", "lorentz"])
def test_ModelPowerSpectrum(fog_profile):
    # test fog
    model = ModelPowerSpectrum(fog_profile=fog_profile)
    assert np.allclose(model.fog_term(1), np.ones(model.kmode.shape))
    model.mumode = np.ones_like(model.kmode)
    assert np.allclose(model.fog_term(np.inf), np.zeros(model.kmode.shape))

    # test matter power with no rsd
    model = ModelPowerSpectrum(fog_profile=fog_profile)
    matter_ps_real = model.matter_power_spectrum_fnc(model.kmode)
    assert np.allclose(model.auto_power_matter_model, matter_ps_real)

    # add rsd, test kaiser term
    model.mumode = np.ones_like(model.kmode)
    matter_ps_rsd = model.auto_power_matter_model
    assert np.allclose(
        matter_ps_rsd / matter_ps_real, (1 + model.cospar_true.f_growth) ** 2
    )

    # has mumode, but turn off rsd
    model.kaiser_rsd = False
    assert np.allclose(model.auto_power_matter_model, matter_ps_real)

    # test tracer with no rsd but with bias
    model = ModelPowerSpectrum(tracer_bias_1=2.0, fog_profile=fog_profile)
    with pytest.raises(ValueError):
        _ = model.auto_power_tracer_2_model
    with pytest.raises(ValueError):
        _ = model.cross_power_tracer_model
    tracer_ps_rsd = model.auto_power_tracer_1_model
    assert np.allclose(tracer_ps_rsd, matter_ps_real * 4)

    # add rsd
    model.mumode = np.ones_like(model.kmode)
    tracer_ps_rsd = model.auto_power_tracer_1_model
    assert np.allclose(
        tracer_ps_rsd / matter_ps_real, (1 + model.cospar_true.f_growth / 2.0) ** 2 * 4
    )

    # test 2 tracers with no rsd but with bias
    model = ModelPowerSpectrum(
        tracer_bias_1=2.0,
        tracer_bias_2=2.0,
        cross_coeff=0.5,
        fog_profile=fog_profile,
    )
    # test tracer 2 dep
    model.auto_power_tracer_2_model
    model.cross_power_tracer_model
    # update
    model.tracer_bias_2 = 3.0
    tracer_ps_rsd = model.auto_power_tracer_1_model
    assert np.allclose(tracer_ps_rsd, matter_ps_real * 4)
    tracer_ps_rsd = model.auto_power_tracer_2_model
    assert np.allclose(tracer_ps_rsd, matter_ps_real * 9)

    # add rsd
    model.mumode = np.ones_like(model.kmode)
    tracer_ps_rsd = model.auto_power_tracer_2_model
    cross_ps_rsd = model.cross_power_tracer_model
    assert np.allclose(
        tracer_ps_rsd / matter_ps_real, (1 + model.cospar_true.f_growth / 3.0) ** 2 * 9
    )
    assert np.allclose(
        cross_ps_rsd / matter_ps_real,
        (1 + model.cospar_true.f_growth / 2.0)
        * (1 + model.cospar_true.f_growth / 3.0)
        * 6
        - 6
        + 6 * 0.5,
    )
    # test change r
    model.cross_coeff = 0.9
    cross_ps_rsd = model.cross_power_tracer_model
    assert np.allclose(
        cross_ps_rsd / matter_ps_real,
        (1 + model.cospar_true.f_growth / 2.0)
        * (1 + model.cospar_true.f_growth / 3.0)
        * 6
        - 6
        + 6 * 0.9,
    )
    # test change v
    model.sigma_v_1 = 1e20
    assert np.allclose(model.auto_power_tracer_1_model, np.zeros_like(model.kmode))
    model.sigma_v_2 = 1e20
    assert np.allclose(model.auto_power_tracer_2_model, np.zeros_like(model.kmode))
    model.weights_grid_1 = 1
    assert model._auto_power_tracer_1_model is None
    model.weights_grid_2 = 1
    assert model._auto_power_tracer_2_model is None
    model = ModelPowerSpectrum()
    model.compensate = False
    assert model.gridding_compensation() == 1.0


def test_sigma_z_model():
    model = ModelPowerSpectrum(tracer_bias_2=1.0)
    model.mumode = np.ones_like(model.kmode)
    matter_ps = model.auto_power_matter_model
    model.sigma_z_1 = 1e4
    matter_ps_2 = model.auto_power_matter_model
    tracer_ps_1_2 = model.auto_power_tracer_1_model
    # should not affect the matter power
    assert np.allclose(matter_ps_2, matter_ps)
    # tracer power should be almost 0
    assert np.allclose(tracer_ps_1_2, 0)
    model.sigma_z_2 = 1e4
    model.sigma_z_1 = 0
    assert np.all(model.auto_power_tracer_1_model > 0)
    assert np.allclose(model.auto_power_tracer_2_model, 0)
    assert np.allclose(model.cross_power_tracer_model, 0)


def test_gaussian_beam_attenuation():
    # small scale goes to almost zero
    Bbeam_test = gaussian_beam_attenuation(100, 1)
    assert Bbeam_test < 1e-3
    # large scale is not affected
    Bbeam_test = gaussian_beam_attenuation(1e-4, 1)
    assert np.abs(1 - Bbeam_test) < 1e-3
    # FWHM/2
    Bbeam_test = gaussian_beam_attenuation(np.sqrt(2 * np.log(2)), 1)
    assert np.allclose(Bbeam_test, 0.5)
    # without beam
    model = ModelPowerSpectrum(
        tracer_bias_1=2.0,
        tracer_bias_2=3.0,
        cross_coeff=0.5,
        # sigma_beam_ch=np.ones(100)
    )
    model.mumode = np.ones_like(model.kmode)
    tracer_ps_rsd_1 = model.auto_power_tracer_1_model
    tracer_ps_rsd_2 = model.auto_power_tracer_2_model
    cross_ps_rsd = model.cross_power_tracer_model
    # with beam
    model = ModelPowerSpectrum(
        tracer_bias_1=2.0,
        tracer_bias_2=3.0,
        cross_coeff=0.5,
        sigma_beam_ch=np.ones(model.nu.size),
    )
    model.mumode = np.ones_like(model.kmode)
    tracer_ps_rsd_1_b = model.auto_power_tracer_1_model
    tracer_ps_rsd_2_b = model.auto_power_tracer_2_model
    cross_ps_rsd_b = model.cross_power_tracer_model
    assert np.allclose(tracer_ps_rsd_1_b, tracer_ps_rsd_1)
    assert np.allclose(tracer_ps_rsd_2_b, tracer_ps_rsd_2)
    assert np.allclose(cross_ps_rsd_b, cross_ps_rsd)
    sigma_beam = model.sigma_beam_in_mpc
    fwhm_beam = sigma_beam / (np.sqrt(2 * np.log(2)))
    model = ModelPowerSpectrum(
        kmode=np.array([1 / fwhm_beam, 1 / fwhm_beam]),
        mumode=np.array([0, 0]),
        tracer_bias_1=2.0,
        tracer_bias_2=3.0,
        cross_coeff=0.5,
        sigma_beam_ch=np.ones(model.nu.size),
    )
    tracer_ps_rsd_1_b = model.auto_power_tracer_1_model
    tracer_ps_rsd_c_b = model.cross_power_tracer_model

    # test if tracer_2 can be updated when beam included
    model.include_beam = [True, True]
    tracer_ps_rsd_c_b2 = model.cross_power_tracer_model

    model = ModelPowerSpectrum(
        kmode=np.array([1 / fwhm_beam, 1 / fwhm_beam]),
        mumode=np.array([0, 0]),
        tracer_bias_1=2.0,
        tracer_bias_2=3.0,
        cross_coeff=0.5,
        # sigma_beam_ch=np.ones(100)
    )

    tracer_ps_rsd_1 = model.auto_power_tracer_1_model
    tracer_ps_rsd_c = model.cross_power_tracer_model
    assert np.allclose(tracer_ps_rsd_1 / tracer_ps_rsd_1_b, [4, 4])
    # tracer_2 does not have beam
    assert np.allclose(tracer_ps_rsd_c / tracer_ps_rsd_c_b, [2, 2])
    # tracer_2 has beam
    assert np.allclose(tracer_ps_rsd_c / tracer_ps_rsd_c_b2, [4, 4])


def test_set_corrtype():
    box_len = np.array([80, 50, 100])
    box_dim = np.array([100, 200, 41])
    box_resol = box_len / box_dim
    rand_noise = np.random.normal(size=box_dim)
    ps = PowerSpectrum(
        rand_noise,
        box_len,
        unitless_1=False,
        mean_center_1=False,
    )
    # simply test invoking
    ps.box_origin
    ps.box_len
    ps.box_resol
    ps.box_ndim
    ps.set_corr_type("gal", 1)
    assert ps.mean_center_1 == True
    assert ps.unitless_1 == True
    ps.set_corr_type("HI", 1)
    assert ps.mean_center_1 == False
    assert ps.unitless_1 == False
    power = ps.auto_power_3d_1
    floor1 = ps.auto_power_3d_1.mean()
    floor2 = get_gaussian_noise_floor(
        1,
        box_dim,
        box_volume=np.prod(ps.box_len),
    )
    assert np.abs((floor1 - floor2) / floor1) < 2e-2
    with pytest.raises(ValueError):
        ps.set_corr_type("gal", 3)
    with pytest.raises(ValueError):
        ps.set_corr_type("something", 1)


def test_step_window_attenuation():
    assert step_window_attenuation(1, 1) == np.sinc(1 / np.pi / 2)
    assert step_window_attenuation(0, 0) == 1.0


def test_temp_amp():
    box_len = np.array([80, 50, 100])
    box_dim = np.array([10, 20, 40])
    box_resol = box_len / box_dim
    rand_noise = np.random.normal(size=box_dim)
    ps = ModelPowerSpectrum()
    assert ps.map_sampling() == 1
    ps = PowerSpectrum(
        rand_noise,
        box_len,
        unitless_1=False,
        mean_center_1=False,
        field_2=rand_noise,
        mean_center_2=False,
        unitless_2=False,
        mean_amp_1="average_hi_temp",
        mean_amp_2="one",
        tracer_bias_2=1.0,
        # sampling_resol=[0.1, 0.1, 0.1],
        model_k_from_field=True,
        tracer_bias_1=1.0,
    )
    # test a custom avg
    ps.one = 1.0
    assert np.allclose(ps.auto_power_tracer_2_model, ps.auto_power_matter_model)
    assert np.allclose(
        ps.auto_power_tracer_1_model,
        ps.auto_power_matter_model * ps.average_hi_temp**2,
    )
    assert np.allclose(
        ps.cross_power_tracer_model, ps.auto_power_matter_model * ps.average_hi_temp
    )


def test_noise_power_from_map(test_W):
    sp = PowerSpectrum(
        sampling_resol="auto",
        survey="meerklass_2021",
        band="L",
    )
    sp.data = np.random.normal(size=sp.map_has_sampling.shape) * sp.map_has_sampling
    ps = sp
    ps.downres_factor_transverse = 1.5
    ps.downres_factor_radial = 2.0
    ps.box_buffkick = 10
    ps.compensate = False
    noise_map, noise_weights, pix_counts = ps.grid_data_to_field()
    ps.field_1 = noise_map
    ps.weights_field_1 = (ps.counts_in_box > 0).astype("float")
    ps.weights_grid_1 = None
    renorm = power_weights_renorm(ps.weights_field_1, ps.weights_field_1)
    sigma_n = np.zeros_like(ps.field_1)
    sigma_n[ps.counts_in_box > 0] = np.sqrt(1 / ps.counts_in_box[ps.counts_in_box > 0])
    ptn = (sigma_n**2).mean() * np.prod(ps.box_resol) * renorm
    assert np.abs((ps.auto_power_3d_1.mean() - ptn) / ptn) < 1e-2
    gaussian_ness = np.abs(
        (ps.auto_power_3d_1.mean() - ps.auto_power_3d_1.std())
        / ps.auto_power_3d_1.mean()
    )
    assert gaussian_ness < 0.05


def test_renorm_ps():
    # need better test later
    ps = PowerSpectrum()
    ps._box_len = np.array([10, 10, 10])
    ps._box_ndim = np.array([10, 10, 10])
    ps.weights_field_1 = np.ones_like(ps.kmode)
    ps.weights_field_2 = np.ones_like(ps.kmode)
    ps.unitless_1 = False
    ps.unitless_2 = False
    assert np.allclose(ps.renorm_ps_1, 1.0)
    assert np.allclose(ps.renorm_ps_2, 1.0)
    assert np.allclose(ps.renorm_ps_cross, 1.0)
    ps.unitless_1 = True
    ps.unitless_2 = True
    assert np.allclose(ps.renorm_ps_1, 1.0)
    assert np.allclose(ps.renorm_ps_2, 1.0)
    assert np.allclose(ps.renorm_ps_cross, 1.0)


def test_cache():
    ps = PowerSpectrum()
    ps.auto_power_matter_model
    ps.mumode = np.ones_like(ps.kmode)
    assert ps._auto_power_matter_model is None
    assert ps.beam_attenuation() == 1.0
    box_len = np.array([80, 50, 100])
    box_dim = np.array([100, 200, 41])
    box_resol = box_len / box_dim
    rand_noise = np.random.normal(size=box_dim)
    ps = FieldPowerSpectrum(
        rand_noise,
        box_len,
        unitless_1=False,
        mean_center_1=False,
        field_2=rand_noise,
        mean_center_2=False,
        unitless_2=False,
    )
    power1 = ps.auto_power_3d_1
    floor1 = power1.mean()
    power3 = ps.cross_power_3d
    floor3 = power3.mean()
    assert np.abs((floor3 - floor1) / floor1) < 1e-2
    ps.unitless_2 = False
    assert ps._fourier_field_2 is None
    ps.fourier_field_2
    ps.mean_center_2 = False
    assert ps._fourier_field_2 is None
    ps.fourier_field_2


def test_beam_attenuation_mu_roundoff_guard():
    ps = PowerSpectrum(sigma_beam_ch=np.ones(2))
    ps.kmode = np.ones((2, 2, 2))
    ps.mumode = np.ones((2, 2, 2), dtype=np.float32) * (1 + 1e-6)
    beam = ps.beam_attenuation()
    assert np.all(np.isfinite(beam))


def test_gridding_batch_number_equivalence(test_gal_fits, test_W):
    ps_base = PowerSpectrum(
        gal_file=test_gal_fits,
        survey="meerklass_2021",
        band="L",
    )
    ps_base.W_HI = (test_W * ps_base.nu[None, None, :]) > 0
    ps_base.data = ps_base.W_HI.astype(float) * np.random.normal(
        size=ps_base.W_HI.shape
    )
    ps_base.w_HI = ps_base.W_HI.astype(float)
    common_kwargs = dict(
        gal_file=test_gal_fits,
        data=ps_base.data,
        map_has_sampling=ps_base.W_HI,
        weights_map_pixel=ps_base.w_HI,
        init_box_from_map_data=True,
        include_sky_sampling=[True, True],
        survey="meerklass_2021",
        band="L",
        tracer_bias_2=1.0,
    )
    ps_single = PowerSpectrum(batch_number=1, **common_kwargs)
    ps_batch = PowerSpectrum(batch_number=3, **common_kwargs)
    ps_single.read_gal_cat()
    ps_batch.read_gal_cat()

    dmap_1, wmap_1, cmap_1 = ps_single.grid_data_to_field()
    dmap_b, wmap_b, cmap_b = ps_batch.grid_data_to_field()
    dmap_1_partial, wmap_1_partial, cmap_1_partial = ps_single.grid_data_to_field(
        partial_sel=np.arange(5)
    )
    dmap_b_partial, wmap_b_partial, cmap_b_partial = ps_batch.grid_data_to_field(
        partial_sel=np.arange(5)
    )
    assert np.allclose(np.isnan(dmap_1), np.isnan(dmap_b))
    assert np.allclose(np.nansum(dmap_1), np.nansum(dmap_b), rtol=1e-3, atol=1e-6)
    assert np.allclose(wmap_1.sum(), wmap_b.sum(), rtol=1e-6, atol=1e-8)
    assert np.allclose(cmap_1.sum(), cmap_b.sum(), rtol=1e-6, atol=1e-8)
    assert np.allclose(
        np.nansum(dmap_1_partial), np.nansum(dmap_b_partial), rtol=1e-6, atol=1e-8
    )
    assert np.allclose(wmap_1_partial.sum(), wmap_b_partial.sum(), rtol=1e-6, atol=1e-8)
    assert np.allclose(cmap_1_partial.sum(), cmap_b_partial.sum(), rtol=1e-6, atol=1e-8)

    gmap_1, gw_1, gc_1 = ps_single.grid_gal_to_field()
    gmap_b, gw_b, gc_b = ps_batch.grid_gal_to_field()
    assert np.allclose(np.nansum(gmap_1), np.nansum(gmap_b), rtol=1e-6, atol=1e-8)
    assert np.allclose(gw_1.sum(), gw_b.sum(), rtol=1e-6, atol=1e-8)
    assert np.allclose(gc_1.sum(), gc_b.sum(), rtol=1e-6, atol=1e-8)


def test_grid_data_to_field_all_masked_map(test_W):
    ps = PowerSpectrum(
        data=(test_W > 0).astype(float),
        map_has_sampling=(test_W > 0),
        weights_map_pixel=(test_W > 0).astype(float),
        init_box_from_map_data=True,
        include_sky_sampling=[True, True],
        survey="meerklass_2021",
        band="L",
    )
    ps.get_enclosing_box()
    ps.W_HI = np.zeros_like(ps.W_HI, dtype=bool)
    ps.data = np.zeros_like(ps.data)
    ps.w_HI = np.zeros_like(ps.w_HI)
    himap_rg, hiweights_rg, hicounts_rg = ps.grid_data_to_field()
    assert np.allclose(himap_rg, 0.0)
    assert np.allclose(hiweights_rg, 0.0)
    assert np.allclose(hicounts_rg, 0.0)
    assert np.allclose(ps.field_1, 0.0)


def test_shot_noise_tapering():
    ps = PowerSpectrum(
        nu=[f_21, f_21],
        include_sky_sampling=[False, False],
        box_len=[200, 400, 600],
        box_ndim=[40, 80, 120],
        survey="meerklass_2021",
        band="L",
    )
    num_g = 100000
    pos = [
        np.random.uniform(0, ps.box_len[i], size=num_g) for i in range(len(ps.box_ndim))
    ]
    pos = np.array(pos)
    box_edges = [
        np.linspace(0, ps.box_len[i], ps.box_ndim[i] + 1)
        for i in range(len(ps.box_ndim))
    ]
    field, _ = np.histogramdd(pos.T, bins=box_edges)
    ps.field_1 = field
    ps.mean_center_1 = True
    ps.unitless_1 = True
    psn = np.prod(ps.box_len) / num_g
    num_g = 100000
    pos = [
        np.random.uniform(0, ps.box_len[i], size=num_g) for i in range(len(ps.box_ndim))
    ]
    pos = np.array(pos)
    box_edges = [
        np.linspace(0, ps.box_len[i], ps.box_ndim[i] + 1)
        for i in range(len(ps.box_ndim))
    ]
    field, _ = np.histogramdd(pos.T, bins=box_edges)
    ps.field_1 = field
    ps.mean_center_1 = True
    ps.unitless_1 = True
    assert (np.abs(ps.auto_power_3d_1.mean() - psn) / psn) < 2e-2
    taper = [ps.taper_func(ps.box_ndim[i]) for i in range(3)]
    taper = taper[0][:, None, None] * taper[1][None, :, None] * taper[2][None, None, :]
    ps.weights_1 = taper
    assert (np.abs(ps.auto_power_3d_1.mean() - psn) / psn) < 5e-2


def test_rot_back():
    ps = PowerSpectrum(
        include_sky_sampling=[False, False],
        survey="meerklass_2021",
        band="L",
    )
    ps.W_HI = np.ones_like(ps.W_HI)
    ps.get_enclosing_box()
    ra_test, dec_test, z_test, _ = ps.ra_dec_z_for_coord_in_box(ps.pix_coor_in_box)
    z_test = z_test.reshape((-1, len(ps.nu)))
    ra_test = ra_test.reshape((-1, len(ps.nu)))
    dec_test = dec_test.reshape((-1, len(ps.nu)))
    # map pixels should just be map pixels
    assert np.allclose(z_test[0], ps.z_ch)
    assert np.allclose(ps.ra_map.ravel(), ra_test[:, 0])
    assert np.allclose(ps.dec_map.ravel(), dec_test[:, 0])


def test_poisson_gal_gen_paired_wcs_pixels():
    """RA and Dec must come from the same selected pixel (no independent draws)."""
    from meer21cm.grid import _random_radec_in_radec_rectangles

    ps = PowerSpectrum(
        ra_range=(334, 357),
        dec_range=(-35, -26.5),
        survey="meerklass_2021",
        band="L",
        num_particle_per_pixel=1,
    )
    # Two well-separated pixels only.
    sel = np.zeros_like(ps.W_HI[..., 0], dtype=bool)
    flat = sel.ravel()
    idx = np.flatnonzero(ps.W_HI[..., 0].ravel())
    i0, i1 = idx[0], idx[len(idx) // 2]
    flat[i0] = True
    flat[i1] = True
    sel = flat.reshape(sel.shape)
    ra0 = np.array([ps.ra_map.ravel()[i0], ps.ra_map.ravel()[i1]])
    dec0 = np.array([ps.dec_map.ravel()[i0], ps.dec_map.ravel()[i1]])
    # Centres are far apart relative to pixel size.
    assert np.hypot(ra0[0] - ra0[1], dec0[0] - dec0[1]) > 5 * ps.pix_resol

    ra, dec, freq = ps.gen_random_poisson_galaxy(sel=sel, num_g_rand=2000, seed=7)
    assert ra.shape == dec.shape == freq.shape == (2000,)
    half = ps.pix_resol / 2
    d0 = np.hypot(ra - ra0[0], dec - dec0[0])
    d1 = np.hypot(ra - ra0[1], dec - dec0[1])
    # Every galaxy must land near exactly one of the two centres.
    assert np.all((d0 < 2 * half) | (d1 < 2 * half))
    assert np.all(~((d0 < 2 * half) & (d1 < 2 * half)))

    # Helper: sin(δ) sampling stays inside the rectangle in Dec.
    rng = np.random.default_rng(0)
    ra_t, dec_t = _random_radec_in_radec_rectangles(
        np.full(5000, 10.0), np.full(5000, -30.0), 0.5, 0.5, rng
    )
    assert ra_t.min() >= 9.5 and ra_t.max() <= 10.5
    assert dec_t.min() >= -30.5 and dec_t.max() <= -29.5


def test_poisson_gal_gen_healpix():
    """HEALPix footprint must work; samples stay in selected pixels."""
    import healpy as hp

    ps = PowerSpectrum(
        hp_nside=64,
        ra_range=(40, 50),
        dec_range=(-5, 5),
        nu=np.linspace(900e6, 950e6, 8),
        num_particle_per_pixel=1,
    )
    ps._ra_gal = np.ones(5000)
    ps._dec_gal = np.ones(5000)
    ps._z_gal = np.ones(5000)
    ra, dec, freq = ps.gen_random_poisson_galaxy(seed=11)
    assert ra.shape == dec.shape == freq.shape == (5000,)
    pix = hp.ang2pix(ps.hp_nside, ra, dec, lonlat=True)
    assert np.all(np.isin(pix, ps.pixel_id[ps.W_HI[..., 0]]))

    # Empty selection / shape mismatch.
    with pytest.raises(ValueError, match="empty"):
        ps.gen_random_poisson_galaxy(sel=np.zeros_like(ps.W_HI[..., 0], dtype=bool))
    with pytest.raises(ValueError, match="sel shape"):
        ps.gen_random_poisson_galaxy(sel=np.ones((3, 3), dtype=bool))


def test_1d_k_cut():
    ps = PowerSpectrum()
    ps._box_len = np.array([10, 10, 10]) * np.pi
    ps._box_ndim = np.array([10, 10, 10])
    ps.k1dbins = np.linspace(0, 10, 2)
    _, _, nmodes = ps.get_1d_power(np.ones_like(ps.k_mode), k_xyz_min=[0.1, 0.1, 0.1])
    assert nmodes[0] == 9**2 * 5
    _, _, nmodes = ps.get_1d_power(np.ones_like(ps.k_mode), k_xyz_max=[0.1, 100, 100])
    assert nmodes[0] == 1 * 10 * 6 - 1
    _, _, nmodes = ps.get_1d_power(np.ones_like(ps.k_mode), k_perppara_min=[0.1, 0.1])
    assert nmodes[0] == 99 * 5
    _, _, nmodes = ps.get_1d_power(np.ones_like(ps.k_mode), k_perppara_max=[0.1, 100])
    assert nmodes[0] == 1 * 6 - 1


def test_no_init_power():
    ps = PowerSpectrum()
    with pytest.raises(ValueError):
        _ = ps.auto_power_tracer_2_model_noobs
    with pytest.raises(ValueError):
        _ = ps.cross_power_tracer_model_noobs


def test_map_sampling():
    ps = PowerSpectrum(
        np.ones((10, 10, 10)),
        np.array([10, 10, 10]),
        model_k_from_field=True,
    )
    ps.sampling_resol = ps.box_resol
    # if sampling resol is the same as box resol, then compensate and step sampling is the same
    assert np.allclose(ps.gridding_compensation(), ps.map_sampling())


def test_average_model_hi_temp():
    raminMK, ramaxMK = 334, 357
    decminMK, decmaxMK = -35, -26.5
    ra_range = (raminMK, ramaxMK)
    dec_range = (decminMK, decmaxMK)
    # all the other settings follow the default, which corresponds to the MeerKLASS L-band deep-field survey
    ps = PowerSpectrum(
        survey="meerklass_2021",
        band="L",
        mean_amp_1="average_hi_temp",
        ra_range=ra_range,
        dec_range=dec_range,
    )
    assert np.allclose(ps.average_model_hi_temp, ps.average_hi_temp, rtol=1e-3)
    ps.get_enclosing_box()
    temp_box_avg = (
        ps.model_hi_temp_in_box * ps.counts_in_box
    ).sum() / ps.counts_in_box.sum()
    assert np.allclose(temp_box_avg, ps.average_model_hi_temp, rtol=1e-3)


def test_grid_field_to_sky_map_los_sel_shape_validation():
    ps = PowerSpectrum(
        include_sky_sampling=[False, False],
        survey="meerklass_2021",
        band="L",
    )
    ps.get_enclosing_box()
    los_sel = np.arange(min(3, ps.box_ndim[2]), dtype=int)
    bad_field = np.zeros((ps.box_ndim[0], ps.box_ndim[1], los_sel.size + 1))
    with pytest.raises(
        ValueError, match="field shape .* does not match expected shape"
    ):
        ps.grid_field_to_sky_map(bad_field, los_sel=los_sel)


def test_update_cosmo():
    ps = ModelPowerSpectrum(
        survey="meerklass_2021",
        band="L",
        tracer_bias_2=1.0,
    )
    ps_m = ps.auto_power_matter_model
    ps_t1 = ps.auto_power_tracer_1_model
    ps_t2 = ps.auto_power_tracer_2_model
    ps_c = ps.cross_power_tracer_model
    ps_c_noobs = ps.cross_power_tracer_model_noobs
    ps_t1_noobs = ps.auto_power_tracer_1_model_noobs
    ps_t2_noobs = ps.auto_power_tracer_2_model_noobs
    # update fiducial does not change model power
    ps.fiducial_cosmology = "WMAP1"
    ps_m_new = ps.auto_power_matter_model
    ps_t1_new = ps.auto_power_tracer_1_model
    ps_t2_new = ps.auto_power_tracer_2_model
    ps_c_new = ps.cross_power_tracer_model
    ps_c_noobs_new = ps.cross_power_tracer_model_noobs
    ps_t1_noobs_new = ps.auto_power_tracer_1_model_noobs
    ps_t2_noobs_new = ps.auto_power_tracer_2_model_noobs
    assert np.allclose(ps_m, ps_m_new)
    assert np.allclose(ps_t1, ps_t1_new)
    assert np.allclose(ps_t2, ps_t2_new)
    assert np.allclose(ps_c, ps_c_new)
    assert np.allclose(ps_c_noobs, ps_c_noobs_new)
    assert np.allclose(ps_t1_noobs, ps_t1_noobs_new)
    assert np.allclose(ps_t2_noobs, ps_t2_noobs_new)
    # update true changes model power
    ps.true_cosmology = "WMAP1"
    ps_m_new = ps.auto_power_matter_model
    ps_t1_new = ps.auto_power_tracer_1_model
    ps_t2_new = ps.auto_power_tracer_2_model
    ps_c_new = ps.cross_power_tracer_model
    ps_c_noobs_new = ps.cross_power_tracer_model_noobs
    ps_t1_noobs_new = ps.auto_power_tracer_1_model_noobs
    ps_t2_noobs_new = ps.auto_power_tracer_2_model_noobs
    assert not np.allclose(ps_m, ps_m_new)
    assert not np.allclose(ps_t1, ps_t1_new)
    assert not np.allclose(ps_t2, ps_t2_new)
    assert not np.allclose(ps_c, ps_c_new)
    assert not np.allclose(ps_c_noobs, ps_c_noobs_new)
    assert not np.allclose(ps_t1_noobs, ps_t1_noobs_new)
    assert not np.allclose(ps_t2_noobs, ps_t2_noobs_new)


def test_manual_box():
    ps = PowerSpectrum()
    ps._box_len = np.array([100, 100, 100])
    ps._box_ndim = np.array([10, 10, 10])
    assert np.allclose(ps.box_voxel_redshift, ps.z)


@pytest.mark.parametrize("average", [True, False])
def test_grid_field_to_sky_map_healpix(average):
    z_min = 0.4
    z_max = 1.1
    nu_min = redshift_to_freq(z_max)
    nu_max = redshift_to_freq(z_min)
    nu_arr = np.linspace(nu_min, nu_max, 100)
    mock = PowerSpectrum(
        nu=nu_arr,
        hp_nside=128,
        ra_range=(200, 220),
        dec_range=(-5, 15),
        downres_factor_radial=1 / 3,
        downres_factor_transverse=1 / 3,
    )
    mock.get_enclosing_box()
    mock.data, counts = mock.grid_field_to_sky_map(
        np.random.normal(0, 1, mock.box_ndim),
        average=average,
        mask=True,
    )
    if average:
        test_arr = mock.data * np.sqrt(counts)
    else:
        test_arr = mock.data / np.sqrt(counts)
    assert np.abs(np.std(test_arr) - 1) < 1e-2
    assert np.abs(np.mean(test_arr**2) - 1) < 1e-2
    # test raise shape error
    if average:
        bad_field = np.zeros((mock.box_ndim[0], mock.box_ndim[1], mock.box_ndim[2] + 1))
        with pytest.raises(
            ValueError, match="field shape .* does not match expected shape"
        ):
            mock.grid_field_to_sky_map(bad_field)


def test_grid_field_to_sky_map_wcs_pixel_and_channel_centres():
    """A voxel must land on round(world_to_pixel) and find_ch_id.

    The lower half of a pixel, and the parts of a channel the old
    ``nu.max - nu.min`` axis stretched into the neighbouring channel, are
    included. ``radec_to_indx(..., to_int=True)`` and ``find_ch_id`` are the
    reference, not the painter's index arithmetic.
    """
    n_pix = 6
    n_ch = 8
    nu = np.linspace(900.0e6, 980.0e6, n_ch)
    wproj = create_wcs(
        150.0,
        -30.0,
        [n_pix, n_pix],
        0.3,
        crpix=[3.0, 2.0],
    )
    ps = PowerSpectrum(
        nu=nu,
        wproj=wproj,
        num_pix_x=n_pix,
        num_pix_y=n_pix,
        map_has_sampling=np.ones((n_pix, n_pix, n_ch), dtype=bool),
        downres_factor_transverse=0.4,
        downres_factor_radial=0.25,
        box_buffkick=5,
        num_particle_per_pixel=1,
        model_k_from_field=False,
        include_beam=[False, False],
        include_sky_sampling=[False, False],
    )
    ps.get_enclosing_box()
    x_vec, y_vec, z_vec = ps.x_vec
    nx, ny, nz = x_vec.size, y_vec.size, z_vec.size
    pos = np.empty((nx * ny * nz, 3), dtype=float)
    pos[:, 0] = np.repeat(x_vec, ny * nz)
    pos[:, 1] = np.tile(np.repeat(y_vec, nz), nx)
    pos[:, 2] = np.tile(z_vec, nx * ny)
    ra, dec, z, _ = ps.ra_dec_z_for_coord_in_box(pos)
    freq = redshift_to_freq(z)
    ix_f, iy_f = radec_to_indx(ra, dec, ps.wproj, to_int=False)
    ix_i, iy_i = radec_to_indx(ra, dec, ps.wproj, to_int=True)
    ch = find_ch_id(freq, ps.nu)
    ch_coord = (freq - ps.nu[0]) / ps.freq_resol
    frac_x = ix_f - np.floor(ix_f)
    frac_y = iy_f - np.floor(iy_f)
    usable = (
        (ix_i >= 0)
        & (ix_i < n_pix)
        & (iy_i >= 0)
        & (iy_i < n_pix)
        & (ch >= 0)
        & (ch < n_ch)
        & (np.abs(frac_x - 0.5) > 0.08)
        & (np.abs(frac_y - 0.5) > 0.08)
        & (ix_f > ix_i - 0.5 + 0.05)
        & (ix_f < ix_i + 0.5 - 0.05)
        & (iy_f > iy_i - 0.5 + 0.05)
        & (iy_f < iy_i + 0.5 - 0.05)
        & (ch_coord > ch - 0.5 + 0.05)
        & (ch_coord < ch + 0.5 - 0.05)
    )
    # Lower half of the rounded pixel: fractional part above 0.5. The old
    # floor into mesh cells [i, i+1) sent these to the previous pixel.
    # Ignore the map edge, where that previous pixel is clamped back.
    old_ix = np.floor(ix_f).astype(int)
    old_iy = np.floor(iy_f).astype(int)
    lower_half = usable & (
        ((frac_x > 0.5) & (old_ix >= 0) & (old_ix != ix_i))
        | ((frac_y > 0.5) & (old_iy >= 0) & (old_iy != iy_i))
    )
    length = float(ps.nu.max() - ps.nu.min())
    old_coord = (freq - ps.nu.min()) / (length / n_ch)
    old_ch = np.clip(np.floor(old_coord), 0, n_ch - 1).astype(int)
    freq_mismatch = (
        usable & (old_ch != ch) & (np.abs(old_coord - np.round(old_coord)) > 1e-6)
    )
    assert lower_half.any()
    assert freq_mismatch.any()
    assert np.any(usable & (ch == 0))
    assert np.any(usable & (ch == n_ch - 1))
    chosen = (
        int(np.flatnonzero(lower_half)[0]),
        int(np.flatnonzero(usable & (ch == 0))[0]),
        int(np.flatnonzero(usable & (ch == n_ch - 1))[0]),
        int(np.flatnonzero(freq_mismatch)[0]),
    )
    for flat_index in chosen:
        field = np.zeros(ps.box_ndim, dtype=float)
        field.flat[flat_index] = 1.0
        sky, _counts = ps.grid_field_to_sky_map(field, average=False, mask=False)
        assert np.allclose(sky.sum(), 1.0)
        assert np.allclose(
            sky[int(ix_i[flat_index]), int(iy_i[flat_index]), int(ch[flat_index])],
            1.0,
        )


def test_sync_k_skip():
    ps = PowerSpectrum(model_k_from_field=False)
    assert ps._sync_model_k_from_field() is None


def test_gen_random_poisson_galaxy_error():
    ps = PowerSpectrum(
        survey="meerklass_2021",
        band="L",
        num_particle_per_pixel=1,
    )
    ps._ra_gal = np.ones(1000)
    ps._dec_gal = np.ones(1000)
    ps._z_gal = np.ones(1000)
    # negative number of galaxies
    with pytest.raises(ValueError, match="num_g_rand must be non-negative"):
        ps.gen_random_poisson_galaxy(num_g_rand=-1)
    # dndz array shape mismatch
    with pytest.raises(
        ValueError, match="dndz array must match frequency-channel redshift shape"
    ):
        ps.gen_random_poisson_galaxy(dndz=np.ones(10))
    # dndz is negative
    with pytest.raises(
        ValueError, match="dndz weights are zero everywhere in the survey range"
    ):
        ps.gen_random_poisson_galaxy(dndz=lambda z: -np.ones(len(z)))


def test_rfft_mode_multiplicity_matches_full_fftn_and_zeros_cubic_p2():
    """rfft_mode_multiplicity matches full-FFT sums and eliminates cubic kz=0 P2 leakage."""
    from scipy.special import eval_legendre

    from meer21cm.power_ops import (
        get_k_vector,
        get_vec_mode,
        rfft_mode_multiplicity,
    )

    for ndim in [(8, 10, 12), (7, 9, 11)]:
        w = rfft_mode_multiplicity(ndim, exclude_dc=True)
        assert w.shape == (ndim[0], ndim[1], ndim[2] // 2 + 1)
        assert w[0, 0, 0] == 0.0
        assert float(np.sum(w)) == pytest.approx((int(np.prod(ndim)) - 1) / 2.0)

        w_dc = rfft_mode_multiplicity(ndim, exclude_dc=False)
        assert w_dc[0, 0, 0] == 0.5
        assert float(np.sum(w_dc)) == pytest.approx(int(np.prod(ndim)) / 2.0)

        # Weighted rfftn average of an even function equals unweighted full-fftn average
        resol = (10.0, 12.0, 8.0)
        k_rfft = get_k_vector(ndim, resol)
        km_r = get_vec_mode(k_rfft)
        mu_r = np.where(
            km_r > 0, k_rfft[2][None, None, :] / np.where(km_r > 0, km_r, 1.0), 0.0
        )
        f_r = km_r**2 + 3.0 * eval_legendre(2, mu_r) + 5.0 * eval_legendre(4, mu_r)
        avg_rfft = float(np.sum(w * f_r) / np.sum(w))

        k_full = [2.0 * np.pi * np.fft.fftfreq(n, d=d) for n, d in zip(ndim, resol)]
        km_f = get_vec_mode(k_full)
        mu_f = np.where(
            km_f > 0, k_full[2][None, None, :] / np.where(km_f > 0, km_f, 1.0), 0.0
        )
        f_f = km_f**2 + 3.0 * eval_legendre(2, mu_f) + 5.0 * eval_legendre(4, mu_f)
        mask_f = km_f > 0
        avg_fftn = float(np.mean(f_f[mask_f]))
        assert avg_rfft == pytest.approx(avg_fftn, rel=1e-13, abs=1e-13)

    # Cubic box: exact Hermitian multiplicity eliminates monopole -> P2 leakage
    ndim_c = (16, 16, 16)
    k_c = get_k_vector(ndim_c, (10.0, 10.0, 10.0))
    km_c = get_vec_mode(k_c)
    mu_c = np.where(
        km_c > 0, k_c[2][None, None, :] / np.where(km_c > 0, km_c, 1.0), 0.0
    )
    w_mult = rfft_mode_multiplicity(ndim_c, exclude_dc=True)
    w_raw = np.ones_like(w_mult)
    w_raw[0, 0, 0] = 0.0
    shell = (km_c >= 0.08) & (km_c < 0.22)
    l2 = 5.0 * eval_legendre(2, mu_c)
    mean_mult = float(np.sum((w_mult * l2)[shell]) / np.sum(w_mult[shell]))
    mean_raw = float(np.sum((w_raw * l2)[shell]) / np.sum(w_raw[shell]))
    assert abs(mean_mult) < 1e-14
    assert abs(mean_raw) > 0.05


def test_bin_3d_to_1d_fast_path_edge_cases():
    """O(N) bin_3d_to_1d matches dense mask semantics on empty, boundary, duplicate, weighted & complex inputs."""
    from meer21cm.power_ops import bin_3d_to_1d

    def _naive_bin_3d_to_1d(
        ps3d, kfield, k1dedges, weights=None, error=False, vectorize=False
    ):
        if not vectorize:
            ps3d = np.array(ps3d)[None, ...]
        if weights is None:
            weights = np.ones_like(ps3d[0])
        ps3d = np.array(ps3d).reshape(len(ps3d), -1)
        kfield = np.array(kfield).ravel()
        weights = np.array(weights).ravel()
        indx = (kfield[:, None] >= k1dedges[None, :-1]) * (
            kfield[:, None] < k1dedges[None, 1:]
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            ps1d = np.sum(
                ps3d[:, :, None] * indx[None, :, :] * weights[None, :, None], 1
            ) / np.sum(indx[None, :, :] * weights[None, :, None], 1)
            k1deff = np.sum(kfield[:, None] * indx * weights[:, None], 0) / np.sum(
                indx * weights[:, None], 0
            )
            if error:
                ps1derr = np.sqrt(
                    np.sum(
                        (ps3d[:, :, None] - ps1d[:, None, :]) ** 2
                        * (indx[None, :, :] * weights[None, :, None]) ** 2,
                        1,
                    )
                    / np.sum((indx[None, :, :] * weights[None, :, None]), 1) ** 2
                )
        if not vectorize:
            ps1d = ps1d[0]
            if error:
                ps1derr = ps1derr[0]
        nmodes = np.sum(indx * (weights[:, None] > 0), 0)
        return (ps1d, ps1derr, k1deff, nmodes) if error else (ps1d, k1deff, nmodes)

    rng = np.random.default_rng(101)
    k = np.array([0.0, 0.1, 0.15, 0.2, 0.2, 0.25, 0.3, 0.4, 0.55, 0.6]).reshape(2, 5)
    w = np.array([0.0, 1.0, 0.0, 2.5, 0.5, 1.2, 3.0, 0.0, 1.5, 2.0]).reshape(2, 5)
    # Edges include an empty bin [0.35, 0.50), a zero-width duplicate [0.2, 0.2), and boundary hits
    edges = np.array([0.1, 0.2, 0.2, 0.35, 0.5, 0.6])
    ps_single = rng.normal(size=(2, 5))
    ps_vec = rng.normal(size=(3, 2, 5))
    ps_cpx = ps_single + 1j * rng.normal(size=(2, 5))

    for arr, vec in ((ps_single, False), (ps_vec, True), (ps_cpx, False)):
        for weights in (None, w):
            for err in (False, True):
                got = bin_3d_to_1d(
                    arr, k, edges, weights=weights, error=err, vectorize=vec
                )
                ref = _naive_bin_3d_to_1d(
                    arr, k, edges, weights=weights, error=err, vectorize=vec
                )
                assert len(got) == len(ref)
                for g_i, r_i in zip(got, ref):
                    np.testing.assert_allclose(
                        g_i, r_i, rtol=1e-13, atol=1e-13, equal_nan=True
                    )


def test_power_kmu_on_grid_preserves_3d_caches_and_matches_power_kmu():
    """Direct power_kmu_on_grid matches power_kmu to <1e-13 without wiping 3D model caches."""
    model = ModelPowerSpectrum(
        tracer_bias_1=1.4,
        tracer_bias_2=2.2,
        sigma_v_1=250.0,
        sigma_v_2=150.0,
        sigma_z_1=0.002,
        sigma_z_2=0.0,
        cross_coeff=0.85,
        mean_amp_1=2.5,
        mean_amp_2=0.7,
        kaiser_rsd=True,
        fog_profile="lorentz",
    )
    # Populate 3D caches on model's own kmode / mumode
    p_m0 = model.auto_power_matter_model_r.copy()
    p_t1_0 = model.auto_power_tracer_1_model_noobs.copy()
    p_t2_0 = model.auto_power_tracer_2_model_noobs.copy()
    p_cx_0 = model.cross_power_tracer_model_noobs.copy()
    id_m = id(model._auto_power_matter_model_r)

    k_in = np.geomspace(0.02, 0.3, 12)
    mu = np.linspace(-1.0, 1.0, 11)
    for which in ("auto_1", "auto_2", "cross"):
        for inc_amp in (False, True):
            got = model.power_kmu_on_grid(
                k_in, mu, which=which, include_mean_amp=inc_amp
            )
            # Verify 3D caches were NOT wiped or mutated
            assert model._auto_power_matter_model_r is not None
            assert id(model._auto_power_matter_model_r) == id_m
            assert model._auto_power_tracer_1_model_noobs is not None
            assert model._auto_power_tracer_2_model_noobs is not None
            assert model._cross_power_tracer_model_noobs is not None
            # Compare against a fresh reference model evaluated directly on (k_mesh, mu_mesh)
            k_mesh = np.broadcast_to(k_in[:, None], (k_in.size, mu.size)).copy()
            mu_mesh = np.broadcast_to(mu[None, :], (k_in.size, mu.size)).copy()
            ref_m = ModelPowerSpectrum(
                kmode=k_mesh,
                mumode=mu_mesh,
                tracer_bias_1=1.4,
                tracer_bias_2=2.2,
                sigma_v_1=250.0,
                sigma_v_2=150.0,
                sigma_z_1=0.002,
                sigma_z_2=0.0,
                cross_coeff=0.85,
                mean_amp_1=2.5,
                mean_amp_2=0.7,
                kaiser_rsd=True,
                fog_profile="lorentz",
            )
            ref = ref_m.power_kmu(which=which, include_mean_amp=inc_amp)
            np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)

    np.testing.assert_allclose(model.auto_power_matter_model_r, p_m0)
    np.testing.assert_allclose(model.auto_power_tracer_1_model_noobs, p_t1_0)
    np.testing.assert_allclose(model.auto_power_tracer_2_model_noobs, p_t2_0)
    np.testing.assert_allclose(model.cross_power_tracer_model_noobs, p_cx_0)

    # H_z_true cache invalidates cleanly when nu changes
    hz_1 = model.H_z_true
    model.nu = np.array([800e6, 850e6])
    assert model._H_z_true is None
    assert model.H_z_true != hz_1


def test_configure_k1d_bins_and_overlapping_bin_fallback():
    """configure_k1d_bins Nyquist cut, overlapping bin_3d_to_1d fallback, and no-RSD power_kmu_on_grid."""
    from meer21cm.estimator import FieldPowerSpectrum
    from meer21cm.power_ops import (
        bin_3d_to_1d,
        configure_k1d_bins,
        rfft_mode_multiplicity,
    )

    # 1. configure_k1d_bins on an anisotropic rectangular box
    fps = FieldPowerSpectrum(
        np.ones((12, 16, 10), dtype="f8"),
        [120.0, 200.0, 80.0],
        los="global",
        _skip_specification=True,
    )
    configure_k1d_bins(fps, n_bins=8, kmax_frac=0.5, k_lo_floor=0.01)
    assert fps.k1dweights[0, 0, 0] == 0.0
    k_nyq = np.asarray(fps.k_nyquist, dtype=float)
    kx, ky, kz = [np.abs(v) for v in fps.k_vec]
    expected_mask = (
        (kx[:, None, None] <= 0.5 * k_nyq[0])
        & (ky[None, :, None] <= 0.5 * k_nyq[1])
        & (kz[None, None, :] <= 0.5 * k_nyq[2])
    ).astype(float)
    expected_mask[0, 0, 0] = 0.0
    np.testing.assert_array_equal(fps.k1dweights, expected_mask)
    assert len(fps.k1dbins) == 9
    k_kept = fps.k_mode[fps.k1dweights > 0]
    assert fps.k1dbins[0] == pytest.approx(max(0.01, float(k_kept.min())))
    assert fps.k1dbins[-1] <= 0.5 * float(k_nyq.min()) + 1e-12

    # 2. bin_3d_to_1d non-monotonic / overlapping bin-edge fallback (vectorize & error combinations)
    rng = np.random.default_rng(202)
    k = np.array([0.02, 0.08, 0.12, 0.18, 0.22, 0.28, 0.32, 0.40]).reshape(2, 4)
    w = np.array([1.0, 2.0, 0.5, 3.0, 1.5, 0.0, 2.5, 1.0]).reshape(2, 4)
    edges = np.array(
        [0.05, 0.25, 0.10, 0.35]
    )  # non-monotonic: bin 1 is [0.25, 0.10) empty, bin 2 [0.10, 0.35) overlaps bin 0
    ps1 = rng.normal(size=(2, 4))
    psv = rng.normal(size=(3, 2, 4))
    for arr, vec in ((ps1, False), (psv, True)):
        p_out, k_eff, nm = bin_3d_to_1d(
            arr, k, edges, weights=w, error=False, vectorize=vec
        )
        p_err_val, err_out, k_eff2, nm2 = bin_3d_to_1d(
            arr, k, edges, weights=w, error=True, vectorize=vec
        )
        np.testing.assert_allclose(p_out, p_err_val, equal_nan=True)
        np.testing.assert_allclose(k_eff, k_eff2, equal_nan=True)
        np.testing.assert_array_equal(nm, nm2)
        # Verify bin 0 ([0.05, 0.25)) and bin 2 ([0.10, 0.35)) match exact weighted averages
        assert nm[1] == 0 and np.isnan(k_eff[1])
        m2 = (k >= 0.10) & (k < 0.35)
        w2 = w[m2]
        assert k_eff[2] == pytest.approx(float(np.sum(k[m2] * w2) / np.sum(w2)))
        if not vec:
            mean2 = float(np.sum(arr[m2] * w2) / np.sum(w2))
            assert p_out[2] == pytest.approx(mean2)
            expected_err2 = float(
                np.sqrt(
                    np.sum(((arr[m2] - mean2) ** 2) * (w2**2)) / (np.sum(w2) ** 2)
                )
            )
            assert err_out[2] == pytest.approx(expected_err2)
        else:
            for r in range(arr.shape[0]):
                mean2 = float(np.sum(arr[r][m2] * w2) / np.sum(w2))
                assert p_out[r, 2] == pytest.approx(mean2)

    with pytest.raises(ValueError, match="positive integers"):
        rfft_mode_multiplicity(())

    # 3. ModelPowerSpectrum.power_kmu_on_grid(kaiser_rsd=False) for auto_2 & cross + guards
    mod = ModelPowerSpectrum(
        kmode=np.geomspace(0.05, 0.3, 12).reshape(2, 3, 2),
        mumode=np.linspace(-1, 1, 12).reshape(2, 3, 2),
        tracer_bias_1=1.3,
        tracer_bias_2=2.1,
        cross_coeff=0.8,
        mean_amp_1=2.0,
        mean_amp_2=0.5,
        kaiser_rsd=False,
    )
    k_in = np.geomspace(0.05, 0.3, 5)
    mu = np.array([-0.8, 0.0, 0.8])
    pm = np.asarray(
        mod.matter_power_spectrum_fnc(k_in.astype(mod.real_dtype)), dtype=float
    )
    p_a2 = mod.power_kmu_on_grid(k_in, mu, which="auto_2", include_mean_amp=True)
    p_cr = mod.power_kmu_on_grid(k_in, mu, which="cross", include_mean_amp=True)
    ones_mu = np.ones((1, mu.size), dtype=float)
    np.testing.assert_allclose(
        p_a2, (2.1**2 * 0.5**2) * pm[:, None] * ones_mu, rtol=1e-13
    )
    np.testing.assert_allclose(
        p_cr, (0.8 * 1.3 * 2.1 * 2.0 * 0.5) * pm[:, None] * ones_mu, rtol=1e-13
    )
    with pytest.raises(ValueError, match="which must be"):
        mod.power_kmu_on_grid(k_in, mu, which="bogus")
    mod.tracer_bias_2 = None
    with pytest.raises(ValueError, match="tracer_bias_2"):
        mod.power_kmu_on_grid(k_in, mu, which="auto_2")
