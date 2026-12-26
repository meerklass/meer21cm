"""Tests for the shared 1D line-of-sight transverse projection model."""

import numpy as np
import pytest

from meer21cm import (
    LineOfSightPowerSpectrum,
    PowerSpectrum,
    Stacking,
    TransverseProjectionModel,
)
from meer21cm.los_model import (
    azimuthal_pixel_window,
    beam_window,
    chi_nodes_and_weights,
    discrete_beam_window,
    pixel_window_power,
)
from meer21cm.util import create_wcs


def _make_ps(n_pix=5, n_ch=12, sigma_beam=0.6, **extra):
    wcs = create_wcs(180.0, 0.0, [n_pix, n_pix], 0.5)
    nu = np.linspace(700e6, 724e6, n_ch)
    params = dict(
        data=np.zeros((n_pix, n_pix, n_ch)),
        weights_map_pixel=np.ones((n_pix, n_pix, n_ch)),
        nu=nu,
        wproj=wcs,
        num_pix_x=n_pix,
        num_pix_y=n_pix,
        tracer_bias_1=1.4,
        tracer_bias_2=2.0,
        sigma_v_1=200.0,
        sigma_v_2=50.0,
        mean_amp_1="average_hi_temp",
        mean_amp_2=1.0,
        sigma_beam_ch=None if sigma_beam is None else np.full(n_ch, sigma_beam),
        filter_map_los=False,
        auto_set_radecnu_bounds=False,
        init_box_from_map_data=False,
    )
    params.update(extra)
    return PowerSpectrum(**params)


def test_window_helpers_exponents_and_validation():
    kperp = np.linspace(0.0, 0.3, 32)
    assert np.allclose(pixel_window_power(0.0, 0.0, 15.0), 1.0)
    assert np.allclose(beam_window(kperp, 20.0, power=0.0), 1.0)
    assert np.allclose(
        beam_window(kperp, 20.0, power=2.0),
        beam_window(kperp, 20.0, power=1.0) ** 2,
    )
    assert np.allclose(
        beam_window(kperp, 20.0, power=1.5),
        beam_window(kperp, 20.0, power=1.0) ** 1.5,
    )
    with pytest.raises(ValueError, match="power must be non-negative"):
        beam_window(kperp, 20.0, power=-1.0)

    # Pixel window validation & exponents
    w_p0 = azimuthal_pixel_window(kperp, 20.0, pixel_power=0.0)
    w_p1 = azimuthal_pixel_window(kperp, 20.0, pixel_power=1.0)
    w_p15 = azimuthal_pixel_window(kperp, 20.0, pixel_power=1.5)
    w_p2 = azimuthal_pixel_window(kperp, 20.0, pixel_power=2.0)
    assert np.allclose(w_p0, 1.0)
    assert w_p2[5] < w_p15[5] < w_p1[5] < w_p0[5]
    with pytest.raises(ValueError, match="dperp"):
        azimuthal_pixel_window(kperp, -1.0)
    with pytest.raises(ValueError, match="n_phi"):
        azimuthal_pixel_window(kperp, 20.0, n_phi=2)
    with pytest.raises(ValueError, match="pixel_power"):
        azimuthal_pixel_window(kperp, 20.0, pixel_power=-1.0)

    # 8-fold square symmetry for off-centre lags
    w_12 = azimuthal_pixel_window(kperp, 20.0, di=1, dj=2)
    for di, dj in ((2, 1), (-1, 2), (1, -2), (-2, -1)):
        assert np.allclose(
            azimuthal_pixel_window(kperp, 20.0, di=di, dj=dj),
            w_12,
            rtol=1e-13,
            atol=1e-15,
        )

    # Discrete beam with beam_power=0, 1, 1.5, 2 and pixel_power=0/1/1.5/2
    w_bp0 = discrete_beam_window(kperp, 20.0, 25.0, beam_power=0.0)
    w_pix = azimuthal_pixel_window(kperp, 20.0, pixel_power=2.0)
    assert np.allclose(w_bp0, w_pix)
    w_bp1 = discrete_beam_window(kperp, 20.0, 25.0, beam_power=1.0)
    w_bp15 = discrete_beam_window(kperp, 20.0, 25.0, beam_power=1.5)
    w_bp2 = discrete_beam_window(kperp, 20.0, 25.0, beam_power=2.0)
    assert w_bp2[5] < w_bp15[5] < w_bp1[5] < w_bp0[5]
    w_disc_p0 = discrete_beam_window(kperp, 20.0, 25.0, pixel_power=0.0, beam_power=1.0)
    w_disc_p15 = discrete_beam_window(
        kperp, 20.0, 25.0, pixel_power=1.5, beam_power=1.0
    )
    assert w_bp1[5] < w_disc_p15[5] < w_disc_p0[5]
    with pytest.raises(ValueError, match="beam_power must be non-negative"):
        discrete_beam_window(kperp, 20.0, 25.0, beam_power=-0.5)


def test_chi_nodes_and_weights_validation_and_edges():
    with pytest.raises(ValueError, match="n_chi"):
        chi_nodes_and_weights([1000.0, 1100.0], n_chi=0)
    with pytest.raises(ValueError, match="chi_grid"):
        chi_nodes_and_weights([], n_chi=3)
    with pytest.raises(ValueError, match="weights length"):
        chi_nodes_and_weights([1000.0, 1100.0], n_chi=2, weights=[1.0])
    nodes, w = chi_nodes_and_weights([1000.0, 1000.0], n_chi=3)
    assert nodes.shape == (1,) and w[0] == pytest.approx(1.0)


def test_transverse_projection_model_standalone_and_shared_consistency():
    ps = _make_ps(n_pix=5, n_ch=12, sigma_beam=0.6)
    m1d = TransverseProjectionModel(ps, n_chi=3, n_kperp=64, beam_power=1.0)
    assert m1d.dchi_ch.shape == (12,)
    assert m1d.dk_perp.shape == (64,)
    kpar = np.array([0.02, 0.08, 0.2])

    # Matches Stacking.model_1d_power identically and preserves ps._kmode/_mumode
    orig_kmode = None if ps._kmode is None else np.array(ps._kmode, copy=True)
    orig_mumode = None if ps._mumode is None else np.array(ps._mumode, copy=True)
    st = Stacking.from_power_spectrum(ps, n_chi=3, n_kperp=64)
    p_m1d = m1d.model_1d_power(kpar, which="cross")
    p_stack = st.model_1d_power(kpar, which="cross")
    assert np.allclose(p_m1d, p_stack, rtol=1e-13, atol=0.0)
    if orig_kmode is None:
        assert ps._kmode is None
    else:
        assert np.array_equal(ps._kmode, orig_kmode)
    if orig_mumode is None:
        assert ps._mumode is None
    else:
        assert np.array_equal(ps._mumode, orig_mumode)

    # Live mutation on bound ps is reflected immediately without state desync
    ps.tracer_bias_2 = 4.0
    p_doubled = m1d.model_1d_power(kpar, which="cross")
    assert np.all(p_doubled > p_m1d)

    # Matches LineOfSightPowerSpectrum with beam_power=2 on same chi_u / taper weights
    los = LineOfSightPowerSpectrum.from_power_spectrum(
        ps, n_chi=3, n_kperp=64, beam_power=2.0, beam_mode="discrete"
    )
    m1d_los = TransverseProjectionModel(
        los, n_chi=3, n_kperp=64, beam_power=2.0, beam_mode="discrete"
    )
    chi_u = los.chi_u
    from meer21cm.util import taper_values

    w2 = taper_values(los.taper, chi_u.size) ** 2
    assert np.allclose(
        m1d_los.model_1d_power(
            kpar,
            which="auto_1",
            chi_min=float(chi_u.min()),
            chi_grid=chi_u,
            node_weights=w2,
        ),
        los.model_1d_power(which="auto_1", kpar=kpar),
        rtol=1e-13,
        atol=0.0,
    )

    # Validation errors on TransverseProjectionModel constructor & methods
    with pytest.raises(ValueError, match="n_chi"):
        TransverseProjectionModel(ps, n_chi=0)
    with pytest.raises(ValueError, match="n_kperp"):
        TransverseProjectionModel(ps, n_kperp=4)
    with pytest.raises(ValueError, match="beam_mode"):
        TransverseProjectionModel(ps, beam_mode="airy")
    with pytest.raises(ValueError, match="kperp_edges"):
        TransverseProjectionModel(ps, kperp_edges=[0.1])
    with pytest.raises(ValueError, match="first zero"):
        TransverseProjectionModel(
            ps, kperp_max=1e-4, enforce_first_zero=True
        ).kperp_edges
    with pytest.raises(ValueError, match="kperp_max"):
        TransverseProjectionModel(ps, kperp_max=-0.1).kperp_edges
    with pytest.raises(ValueError, match="beam_power"):
        m1d.beam_window_nodes(m1d.chi_nodes()[0], beam_power=-1.0)


def test_pixel_and_beam_node_factorisation():
    ps = _make_ps(n_pix=5, n_ch=12, sigma_beam=0.6)
    tm = TransverseProjectionModel(ps, n_chi=4, n_kperp=48, beam_power=1.0)
    kperp = tm.kperp

    for di, dj in ((0, 0), (1, 0), (1, 2)):
        for use_pix in (True, False):
            for use_beam in (True, False):
                for bp in (0.0, 1.0, 2.0):
                    nodes, w, wpix = tm.pixel_window_nodes(
                        di=di,
                        dj=dj,
                        include_pixel_window=use_pix,
                        kperp=kperp,
                    )
                    b_nodes = tm.beam_window_nodes(
                        nodes,
                        include_beam_window=use_beam,
                        beam_power=bp,
                        kperp=kperp,
                    )
                    contracted = np.einsum("c,ck,ck->k", w, wpix, b_nodes)
                    direct = tm.transverse_window(
                        di=di,
                        dj=dj,
                        include_pixel_window=use_pix,
                        include_beam_window=use_beam,
                        beam_power=bp,
                        kperp=kperp,
                    )
                    assert np.allclose(contracted, direct, rtol=1e-14, atol=1e-15)

    # Beam scaling matches scaling sigma_beam_ch directly
    nodes, w, wpix = tm.pixel_window_nodes(di=1, dj=1, kperp=kperp)
    b_scaled = tm.beam_window_nodes(nodes, beam_scale=1.3, kperp=kperp)
    ps_scaled = _make_ps(n_pix=5, n_ch=12, sigma_beam=0.6 * 1.3)
    tm_scaled = TransverseProjectionModel(
        ps_scaled, n_chi=4, n_kperp=48, beam_power=1.0
    )
    assert np.allclose(
        np.einsum("c,ck,ck->k", w, wpix, b_scaled),
        tm_scaled.transverse_window(di=1, dj=1, kperp=kperp),
        rtol=1e-13,
        atol=1e-15,
    )

    # No-beam spec produces unit beam_nodes
    ps_nobeam = _make_ps(n_pix=5, n_ch=12, sigma_beam=None)
    tm_nb = TransverseProjectionModel(ps_nobeam, n_chi=3, n_kperp=32)
    nodes_nb, _, _ = tm_nb.pixel_window_nodes()
    assert np.allclose(tm_nb.beam_window_nodes(nodes_nb), 1.0)


@pytest.mark.parametrize("which", ["cross", "auto_1", "auto_2"])
@pytest.mark.parametrize("kaiser_rsd", [True, False])
@pytest.mark.parametrize("fog_profile", ["lorentz", "gaussian"])
@pytest.mark.parametrize("include_mean_amp", [True, False])
def test_eval_power_kmu_from_matter_matches_eval_power_kmu(
    which, kaiser_rsd, fog_profile, include_mean_amp
):
    ps = _make_ps(
        n_pix=4,
        n_ch=8,
        kaiser_rsd=kaiser_rsd,
        fog_profile=fog_profile,
        cross_coeff=0.85,
        sigma_z_1=0.002,
        sigma_z_2=0.004,
    )
    tm = TransverseProjectionModel(ps, n_chi=2, n_kperp=32)
    kpar = np.array([0.0, 0.03, 0.12, 0.35])
    k_mesh, mu_mesh, ref = tm.eval_power_kmu(
        kpar,
        which=which,
        include_mean_amp=include_mean_amp,
        cross_shot_noise=2.5e-5,
        preserve_cache=True,
    )
    pk_mm_r = ps.matter_power_spectrum_fnc(k_mesh)
    fast = tm.eval_power_kmu_from_matter(
        kpar,
        pk_mm_r,
        which=which,
        include_mean_amp=include_mean_amp,
        cross_shot_noise=lambda k: np.full_like(k, 2.5e-5),
        k_mesh=k_mesh,
        mu_mesh=mu_mesh,
    )
    assert np.allclose(fast, ref, rtol=1e-13, atol=1e-15)


def test_eval_power_kmu_from_matter_custom_func_and_errors():
    ps = _make_ps(n_pix=4, n_ch=8, tracer_bias_2=None)
    kpar = np.array([0.02, 0.1])
    tm = TransverseProjectionModel(ps, n_chi=2, n_kperp=16)
    k_mesh, mu_mesh = tm.build_mesh(kpar)
    pk_mm_r = ps.matter_power_spectrum_fnc(k_mesh)

    with pytest.raises(ValueError, match="tracer_bias_2"):
        tm.eval_power_kmu_from_matter(kpar, pk_mm_r, which="cross")
    with pytest.raises(ValueError, match="which must be"):
        tm.eval_power_kmu_from_matter(kpar, pk_mm_r, which="bad")
    with pytest.raises(ValueError, match="pk_mm_r shape"):
        tm.eval_power_kmu_from_matter(kpar, np.ones((2, 2)), which="auto_1")

    tm_fn = TransverseProjectionModel(
        ps,
        n_chi=2,
        n_kperp=16,
        power_kmu_func=lambda k, mu: 2.0 + k + mu,
    )
    got = tm_fn.eval_power_kmu_from_matter(kpar, pk_mm_r)
    assert np.allclose(got, 2.0 + k_mesh + mu_mesh)

    tm_bad = TransverseProjectionModel(
        ps, n_chi=2, n_kperp=16, power_kmu_func=lambda k, mu: np.ones(3)
    )
    with pytest.raises(ValueError, match="returned shape"):
        tm_bad.eval_power_kmu_from_matter(kpar, pk_mm_r)

    # Also cover preserve_cache=False (both analytic and power_kmu_func) & callable shot noise
    km1, mm1, p_no_preserve = tm.eval_power_kmu(
        kpar,
        which="auto_1",
        preserve_cache=False,
        cross_shot_noise=lambda k: np.full_like(k, 1.5),
    )
    assert np.array_equal(ps.kmode, km1)
    assert np.array_equal(ps.mumode, mm1)
    assert p_no_preserve.shape == km1.shape

    km2, mm2, p_fn_np = tm_fn.eval_power_kmu(kpar, preserve_cache=False)
    assert np.allclose(p_fn_np, 2.0 + km2 + mm2)
