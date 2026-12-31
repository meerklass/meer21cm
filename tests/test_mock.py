import numpy as np
import pytest

from meer21cm.mock import (
    MockSimulation,
    HIGalaxySimulation,
    hi_mass_to_flux_profile,
    generate_gaussian_field,
    generate_colored_noise,
)
from meer21cm import Specification
from meer21cm.util import create_udres_wproj, create_wcs
from meer21cm.util import center_to_edges
from meer21cm.util import radec_to_indx, find_ch_id, redshift_to_freq
from meer21cm.util import get_nd_slicer
from scipy.signal import windows
from scipy.interpolate import interp1d


def test_seed_clean_cache():
    mock = MockSimulation(
        survey="meerklass_2021",
        band="L",
        kaiser_rsd=True,
        parallel_plane=True,
        density="lognormal",
        tracer_bias_2=1.5,
    )
    mock.seed = 42
    field_1 = np.array(mock.mock_tracer_field_1)
    mock.seed = 43
    assert mock._mock_tracer_field_1 is None
    field_2 = np.array(mock.mock_tracer_field_2)
    assert not np.allclose(field_1, field_2)


def test_tot_num_source_in_box_cache():
    mock = MockSimulation(
        survey="meerklass_2021",
        band="L",
        ra_range=(334, 357),
        dec_range=(-35, -26.5),
        tracer_bias_1=1.5,
        num_discrete_source=100,
    )
    mock.get_enclosing_box()
    # cache starts empty and is populated on first access
    assert mock._tot_num_source_in_box is None
    v1 = mock.tot_num_source_in_box
    assert mock._tot_num_source_in_box is not None
    # repeated access returns the cached value
    assert mock.tot_num_source_in_box == v1
    # the cached attribute is registered against all its dependency tags
    assert "_tot_num_source_in_box" in mock.discrete_dep_attr
    assert "_tot_num_source_in_box" in mock.box_dep_attr
    assert "_tot_num_source_in_box" in mock.nu_dep_attr
    assert "_tot_num_source_in_box" in mock.cosmo_model_dep_attr
    # changing a discrete-tagged setting clears the cache and triggers a recompute
    mock.num_discrete_source = 200
    assert mock._tot_num_source_in_box is None
    v2 = mock.tot_num_source_in_box
    assert np.isclose(v2, v1 * 2)


def test_dndz_renorm_cache():
    mock = MockSimulation(
        survey="meerklass_2021",
        band="L",
        ra_range=(334, 357),
        dec_range=(-35, -26.5),
        tracer_bias_1=1.5,
        num_discrete_source=100,
    )
    mock.get_enclosing_box()
    # dndz_renorm is now an independent cached, tagged property (no longer a
    # side-effect of accessing tot_num_source_in_box)
    assert mock._dndz_renorm is None
    fnc = mock.dndz_renorm
    assert mock._dndz_renorm is not None
    assert callable(fnc)
    # the cached attribute is registered against all its dependency tags
    assert "_dndz_renorm" in mock.discrete_dep_attr
    assert "_dndz_renorm" in mock.box_dep_attr
    assert "_dndz_renorm" in mock.nu_dep_attr
    assert "_dndz_renorm" in mock.cosmo_model_dep_attr
    # changing a discrete-tagged setting clears the cache
    mock.num_discrete_source = 200
    assert mock._dndz_renorm is None
    # the realised mean comoving number density [Mpc^-3] is recovered as
    # tot_num_source_in_box / prod(box_len) * (volume-weighted mean of dndz_renorm),
    # which for the lightcone case has volume-weighted mean of unity
    n_bar = mock.tot_num_source_in_box / np.prod(mock.box_len)
    z_ch = mock.z_ch
    weight = mock.dndz_renorm(z_ch)
    assert np.isfinite(weight).all()
    assert n_bar > 0


@pytest.mark.parametrize("parallel_plane", [True, False])
def test_rsd_from_field(parallel_plane):
    # rsd from field only works at quite large scales
    mock = MockSimulation(
        survey="meerklass_2021",
        band="L",
        kaiser_rsd=True,
        parallel_plane=parallel_plane,
        density="lognormal",
        tracer_bias_2=1.5,
        num_discrete_source=1e7,
        rsd_from_field=True,
        k1dbins=np.linspace(0.01, 0.2, 21),
        kmax=20,
        seed=1,
    )
    mock.nu = np.linspace(5.8e8, 1e9, 100)
    mock.field_2 = mock.mock_tracer_field_2
    p1d_mock, keff, _ = mock.get_1d_power(mock.auto_power_3d_2)
    p1d_model, keff, _ = mock.get_1d_power(mock.auto_power_tracer_2_model)
    ratio1 = p1d_mock / p1d_model - 1
    assert np.all(np.abs(ratio1) < 2e-1)
    tracer_positions = mock.mock_tracer_position_in_box
    grid_bins = [center_to_edges(mock.x_vec[i]) for i in range(3)]
    count, _ = np.histogramdd(tracer_positions, bins=grid_bins)
    mock.field_2 = count.astype(np.float32)
    mock.mean_center_2 = True
    mock.unitless_2 = True
    shot_noise = np.prod(mock.box_len) / count.sum()
    p1d_mock, keff, _ = mock.get_1d_power(mock.auto_power_3d_2)
    p1d_model, keff, _ = mock.get_1d_power(mock.auto_power_tracer_2_model)
    ratio2 = (p1d_mock - shot_noise) / p1d_model - 1
    # curved sky the galaxy mock at small scales is not accurate
    assert np.all(np.abs(ratio2) < 2e-1)
    # trigger the warning
    if not parallel_plane:
        with pytest.warns(UserWarning):
            mock = MockSimulation(
                survey="meerklass_2021",
                band="L",
                kaiser_rsd=True,
                parallel_plane=parallel_plane,
                rsd_from_field=False,
            )
        with pytest.warns(UserWarning):
            mock = MockSimulation(
                survey="meerklass_2021",
                band="L",
                true_cosmology="WMAP1",
                fiducial_cosmology="Planck18",
            )


@pytest.mark.parametrize("density", [("lognormal"), ("gaussian"), ("test")])
def test_matter_mock(test_W, density):
    # default is Planck18, so use WMAP1 to test
    # if cosmo is properly updated throughout
    k1dedges = np.geomspace(0.05, 1.5, 20)

    mock = MockSimulation(
        survey="meerklass_2021",
        band="L",
        density=density,
        true_cosmology="WMAP1",
        k1dbins=k1dedges,
        model_k_from_field=True,
        upgrade_sampling_from_gridding=True,
        kaiser_rsd=False,
        seed=1,
    )
    mock.map_has_sampling = (test_W * np.ones_like(mock.nu)[None, None, :]) > 0
    mock.get_enclosing_box()
    # underlying code has been tested in grid
    # simply test invoking
    mock.box_origin
    mock.box_len
    mock.box_resol
    mock.box_ndim
    mock.rot_mat_sky_to_box
    mock.pix_coor_in_cartesian
    mock.pix_coor_in_box
    # test input and output power consistency
    mock.k1dbins = k1dedges
    if density != "test":
        mock.field_1 = mock.mock_matter_field
        pfield_i, keff, nmodes = mock.get_1d_power(
            "auto_power_3d_1",
        )

        pmatter3d = mock.matter_power_spectrum_fnc(mock.kmode)
        pm1d, _, _ = mock.get_1d_power(
            pmatter3d,
        )
        avg_deviation = np.sqrt(
            ((np.abs((pfield_i - pm1d) / pm1d)) ** 2 * nmodes).sum() / nmodes.sum()
        )
        assert avg_deviation < 2e-1
        # test RSD
        mock.kaiser_rsd = True
        # mock.get_mock_matter_field()
        mock.field_1 = mock.mock_matter_field
        pfield_i_rsd, keff, nmodes = mock.get_1d_power(
            "auto_power_3d_1",
        )
        pm1d_rsd, _, _ = mock.get_1d_power(mock.auto_power_matter_model)
        avg_deviation = np.sqrt(
            ((np.abs((pfield_i_rsd - pm1d_rsd) / pm1d_rsd)) ** 2 * nmodes).sum()
            / nmodes.sum()
        )
        assert avg_deviation < 2e-1
    else:
        with pytest.raises(ValueError):
            mock.field_1 = mock.mock_matter_field


@pytest.mark.parametrize(
    "tracer_i, kaiser_rsd, parallel_plane",
    [(1, True, True), (2, True, False), (1, False, False)],
)
def test_tracer_mock(tracer_i, kaiser_rsd, parallel_plane):
    mock = MockSimulation(
        survey="meerklass_2021",
        band="L",
        kaiser_rsd=kaiser_rsd,
        parallel_plane=parallel_plane,
        tracer_bias_1=1.5,
        tracer_bias_2=1.5,
        rsd_from_field=True,
        seed=1,
    )
    mock.ones_func = 1
    setattr(mock, f"mean_amp_{tracer_i}", "ones_func")
    mock.field_2 = getattr(mock, f"mock_tracer_field_{tracer_i}")
    ratio = mock.auto_power_3d_2 / mock.auto_power_tracer_2_model
    # mumode will be slightly smaller if not using parallel plane
    assert np.abs(ratio.mean() - 1) < 2e-1
    setattr(mock, f"mock_amp_{tracer_i}", "ones_func")
    mock.field_2 = getattr(mock, f"mock_tracer_field_{tracer_i}")
    ratio = mock.auto_power_3d_2 / mock.auto_power_tracer_2_model
    # mumode will be slightly smaller if not using parallel plane
    assert np.abs(ratio.mean() - 1) < 2e-1


def test_tracer_position():
    raminGAMA, ramaxGAMA = 339, 351
    decminGAMA, decmaxGAMA = -35, -30
    ra_range = (raminGAMA, ramaxGAMA)
    dec_range = (decminGAMA, decmaxGAMA)
    with pytest.raises(ValueError):
        mock = MockSimulation(
            survey="meerklass_2021",
            band="L",
            ra_range=ra_range,
            dec_range=dec_range,
            kaiser_rsd=True,
            seed=42,
            discrete_base_field="3",
        )
    # now do a proper mock based on tracer 2
    mock = MockSimulation(
        survey="meerklass_2021",
        band="L",
        ra_range=ra_range,
        dec_range=dec_range,
        kaiser_rsd=True,
        discrete_base_field=2,
    )
    mock.data = np.ones(mock.W_HI.shape)
    mock.w_HI = np.ones(mock.W_HI.shape)
    mock.counts = np.ones(mock.W_HI.shape)
    mock.trim_map_to_range()
    mock.downres_factor_radial = 1 / 2.0
    mock.downres_factor_transverse = 1 / 2.0
    mock.get_enclosing_box()
    mock.tracer_bias_2 = 1.9
    mock.num_discrete_source = 10000
    mock.propagate_mock_tracer_to_gal_cat()
    # ensure that galaxies are there
    assert len(mock.ra_mock_tracer) > mock.num_discrete_source
    assert len(mock.dec_mock_tracer) > mock.num_discrete_source
    assert len(mock.z_mock_tracer) > mock.num_discrete_source
    assert np.abs((mock.mock_inside_range).sum() - mock.num_discrete_source) < 2000
    assert np.abs(len(mock.ra_gal) - mock.num_discrete_source) < 2000
    # test of power spectrum is performed in pipeline tests


def test_tracer_position_zero_density_chunk_path():
    mock = MockSimulation(
        survey="meerklass_2021",
        band="L",
        tracer_bias_1=1.0,
        num_discrete_source=100,
    )
    mock.get_enclosing_box()
    mock._mock_tracer_field_1 = np.zeros(mock.box_ndim, dtype=mock.real_dtype)
    # after +1 in routine this becomes exactly zero, forcing norm==0 path
    density_field = -np.ones(mock.box_ndim, dtype=mock.real_dtype)
    mock.get_mock_tracer_position_in_box(tracer_i=1, density_field=density_field)
    tracer_positions = mock._mock_tracer_position_in_box
    assert tracer_positions.shape == (0, len(mock.box_ndim))


def test_propagate_mock_field_average_false_chunk_merge():
    mock = MockSimulation(
        survey="meerklass_2021",
        band="L",
        tracer_bias_1=1.0,
        batch_number=3,
    )
    mock.get_enclosing_box()
    field = np.ones(mock.box_ndim, dtype=mock.real_dtype)
    out = mock.propagate_mock_field_to_data(
        field=field,
        beam=False,
        highres_sim=None,
        average=False,
    )
    assert out.shape == (mock.num_pix_x, mock.num_pix_y, mock.nu.size)


def test_propagate_mock_field_wcs_highres_deprecated():
    mock = MockSimulation(
        survey="meerklass_2021",
        band="L",
        tracer_bias_1=1.0,
        highres_sim=2,
    )
    mock.get_enclosing_box()
    field = np.ones(mock.box_ndim, dtype=mock.real_dtype)
    with pytest.warns(DeprecationWarning, match="highres_sim is deprecated"):
        out = mock.propagate_mock_field_to_data(field, beam=False)
    assert out.shape == (mock.num_pix_x, mock.num_pix_y, mock.nu.size)


def test_hi_mass_to_flux():
    raminMK, ramaxMK = 334, 357
    decminMK, decmaxMK = -35, -26.5
    ra_range_MK = (raminMK, ramaxMK)
    dec_range_MK = (decminMK, decmaxMK)
    num_g = 10000
    mock = MockSimulation(
        survey="meerklass_2021",
        band="L",
        ra_range=ra_range_MK,
        dec_range=dec_range_MK,
        tracer_bias_1=1.5,
        tracer_bias_2=1.9,
        num_discrete_source=num_g,
    )
    mock.propagate_mock_tracer_to_gal_cat()
    # some random galaxies
    himass_g = np.random.uniform(9, 11, mock.z_mock_tracer.size)
    hifluxd_ch = hi_mass_to_flux_profile(
        himass_g,
        mock.z_mock_tracer,
        mock.nu,
        cosmo=mock.astropy_cosmo_true,
        seed=mock.seed,
    )
    # approximate from 1705.04210
    approx_mass = (
        hifluxd_ch.sum(0)
        * mock.freq_resol
        * mock.astropy_cosmo_true.luminosity_distance(mock.z_mock_tracer).value ** 2
        * 49.7
    )
    ratio = approx_mass / 10**himass_g
    # scaling should be exact
    assert np.allclose(ratio.std(), 0)
    # mean is about 1
    assert np.abs(1 - ratio.mean()) < 5e-2
    # now with velocity
    hifluxd_ch = hi_mass_to_flux_profile(
        himass_g,
        mock.z_mock_tracer,
        mock.nu,
        cosmo=mock.astropy_cosmo_true,
        seed=mock.seed,
        tf_slope=3.66,
        tf_zero=1.6,
        no_vel=False,
    )
    # approximate from 1705.04210
    approx_mass = (
        hifluxd_ch.sum(0)
        * mock.freq_resol
        * mock.astropy_cosmo_true.luminosity_distance(mock.z_mock_tracer).value ** 2
        * 49.7
    )
    ratio = approx_mass / 10**himass_g
    # scaling should be exact
    assert np.allclose(ratio.std(), 0)
    # mean is about 1
    assert np.abs(1 - ratio.mean()) < 5e-2
    # with enough galaxy should be symmetric
    average_profile = hifluxd_ch.mean(-1)
    # mid point should be peak
    assert np.argmax(average_profile) == average_profile.size // 2
    # symmetric
    assert np.max(np.abs(average_profile[::-1] - average_profile)) < 3e-5


def test_mock_hi_profile():
    raminMK, ramaxMK = 334, 357
    decminMK, decmaxMK = -35, -26.5
    ra_range_MK = (raminMK, ramaxMK)
    dec_range_MK = (decminMK, decmaxMK)
    num_g = 10000
    hisim = HIGalaxySimulation(
        survey="meerklass_2021",
        band="L",
        ra_range=ra_range_MK,
        dec_range=dec_range_MK,
        tracer_bias_1=1.5,
        # tracer_bias_2=1.9,
        num_discrete_source=num_g,
        num_ch_ext_on_each_side=3,
        flat_sky=True,
    )
    # test initialization
    assert hisim.tracer_bias_2 == 1.0
    hisim.tracer_bias_2 = 1.9
    hifluxd_ch = hisim.hi_profile_mock_tracer
    approx_mass = (
        hifluxd_ch.sum(0)
        * hisim.freq_resol
        * hisim.astropy_cosmo_true.luminosity_distance(hisim.z_mock_tracer).value ** 2
        * 49.7
    )
    ratio = approx_mass / 10**hisim.hi_mass_mock_tracer
    # scaling should be exact
    assert np.allclose(ratio.std(), 0)
    # mean is about 1
    assert np.abs(1 - ratio.mean()) < 5e-2
    # add velocity
    hisim.tf_slope = 3.66
    hisim.tf_zero = 1.6
    hisim.no_vel = False
    # test cache
    assert hisim._hi_profile_mock_tracer is None
    assert hisim._halo_mass_mock_tracer is not None
    assert hisim._hi_mass_mock_tracer is not None
    hisim.hi_mass_from = "hod"
    assert hisim._hi_mass_mock_tracer is None
    assert hisim._halo_mass_mock_tracer is not None
    hifluxd_ch = hisim.hi_profile_mock_tracer
    assert hifluxd_ch.shape[0] > 1
    approx_mass = (
        hifluxd_ch.sum(0)
        * hisim.freq_resol
        * hisim.astropy_cosmo_true.luminosity_distance(hisim.z_mock_tracer).value ** 2
        * 49.7
    )
    # scaling should be exact
    assert np.allclose(ratio.std(), 0)
    # mean is about 1
    assert np.abs(1 - ratio.mean()) < 5e-2
    average_profile = hifluxd_ch.mean(-1)
    # mid point should be peak
    assert np.argmax(average_profile) == average_profile.size // 2
    # symmetric
    assert np.max(np.abs(average_profile[::-1] - average_profile)) < 5e-5


@pytest.mark.parametrize("highres", [(None), (3)])
def test_project_hi_profile(highres):
    raminMK, ramaxMK = 334, 357
    decminMK, decmaxMK = -35, -26.5
    ra_range_MK = (raminMK, ramaxMK)
    dec_range_MK = (decminMK, decmaxMK)
    # tests
    hisim = HIGalaxySimulation(
        survey="meerklass_2021",
        band="L",
        # ra_range=ra_range_MK,
        # dec_range=dec_range_MK,
        tracer_bias_1=1.5,
        tracer_bias_2=1.9,
        num_discrete_source=5,
        downres_factor_radial=1 / 3,
        downres_factor_transverse=1 / 3,
        kmax=20,
        nonlinear="both",
        tf_slope=3.66,
        tf_zero=1.6,
        no_vel=False,
        highres_sim=highres,
        num_ch_ext_on_each_side=3,
        flat_sky=True,
    )
    if highres is not None:
        wproj_hires = create_udres_wproj(hisim.wproj, highres)
    else:
        wproj_hires = hisim.wproj
    hifluxd_ch = hisim.hi_profile_mock_tracer
    hi_map_in_jy = hisim.propagate_hi_profile_to_map(return_highres=False, beam=True)
    # extremely rarely, the galaxies are exactly at the edge of the grid so highres
    # down to lowres and directly from lowres will have a misplacement of one pixel
    # this is to avoid that
    if highres is None:
        indx_0, indx_1 = radec_to_indx(
            hisim.ra_mock_tracer, hisim.dec_mock_tracer, hisim.wproj
        )
    else:
        sp_hires = Specification(
            wproj=wproj_hires,
            num_pix_x=hisim.num_pix_x * highres + 100,
            num_pix_y=hisim.num_pix_y * highres + 100,
        )
        indx_test = radec_to_indx(
            hisim.ra_mock_tracer,
            hisim.dec_mock_tracer,
            wproj_hires,
        )
        ratest, dectest = sp_hires.ra_map[indx_test], sp_hires.dec_map[indx_test]
        indx_0, indx_1 = radec_to_indx(ratest, dectest, hisim.wproj)
    indx_z = find_ch_id(redshift_to_freq(hisim.z_mock_tracer), hisim.nu)
    num_ch_vel = hifluxd_ch.shape[0] // 2
    sel = (
        ((indx_z - num_ch_vel) >= 0)
        * ((indx_z + num_ch_vel + 1) < hisim.nu.size)
        * (indx_0 >= 0)
        * (indx_0 < hi_map_in_jy.shape[0])
        * (indx_1 >= 0)
        * (indx_1 < hi_map_in_jy.shape[1])
    )
    if sel.sum() == 0:
        return 1.0
    profile_in_map = hi_map_in_jy[
        indx_0[sel],
        indx_1[sel],
    ]
    for i in range(len(profile_in_map)):
        test1 = profile_in_map[i][
            indx_z[sel][i] - num_ch_vel : indx_z[sel][i] + num_ch_vel + 1
        ]
        test2 = hifluxd_ch[:, sel][:, i]
        assert np.allclose(test1, test2)
    # add in an extremely small beam just to trigger the tests
    hisim.sigma_beam_ch = np.zeros(hisim.nu.size) + 1e-5
    hi_map_in_jy = hisim.propagate_hi_profile_to_map(return_highres=False, beam=True)
    profile_in_map = hi_map_in_jy[
        indx_0[sel],
        indx_1[sel],
    ]
    for i in range(len(profile_in_map)):
        if sel[i]:
            test1 = profile_in_map[i][
                indx_z[sel][i] - num_ch_vel : indx_z[sel][i] + num_ch_vel + 1
            ]
            test2 = hifluxd_ch[:, sel][:, i]
            assert np.allclose(test1, test2)


def test_apply_weighted_convolution_explicit_beam_slices():
    """Non-lazy beam path: ``beam_image[..., ch_sel]`` inside batch loop."""
    mock = MockSimulation(survey="meerklass_2021", band="L")
    nch = len(mock.nu)
    nx, ny = 8, 8
    rng = np.random.RandomState(0)
    map_data = rng.standard_normal((nx, ny, nch)).astype(mock.real_dtype)
    map_counts = np.ones_like(map_data)
    beam_image = np.ones((nx, ny, nch), dtype=float)
    out = mock._apply_weighted_convolution_in_batches(
        map_data,
        map_counts,
        beam_image=beam_image,
    )
    assert out.shape == map_data.shape


def test_propagate_hi_profile_explicit_beam_image():
    """Convolution branch that passes ``beam_image`` explicitly (non-None)."""
    hisim = HIGalaxySimulation(
        survey="meerklass_2021",
        band="L",
        tracer_bias_1=1.5,
        tracer_bias_2=1.9,
        num_discrete_source=5,
        downres_factor_radial=1 / 3,
        downres_factor_transverse=1 / 3,
        kmax=20,
        nonlinear="both",
        tf_slope=3.66,
        tf_zero=1.6,
        no_vel=False,
        num_ch_ext_on_each_side=3,
        flat_sky=True,
    )
    hi_map_plain = hisim.propagate_hi_profile_to_map(return_highres=True, beam=False)
    beam_image = np.ones_like(hi_map_plain)
    hi_conv = hisim.propagate_hi_profile_to_map(
        return_highres=True,
        beam=True,
        beam_image=beam_image,
    )
    assert hi_conv.shape == hi_map_plain.shape


def test_generate_colored_noise():
    rand_arr = [generate_colored_noise([100], [100], np.ones(51)) for i in range(1000)]
    rand_arr = np.array(rand_arr)
    assert np.allclose(rand_arr.mean(), 0.0)
    assert np.abs(rand_arr.std() - 1.0) < 0.1


def test_dndz():
    mock = MockSimulation(
        survey="meerklass_2021",
        band="L",
    )
    dndz = interp1d(
        np.linspace(mock.z_ch.min(), mock.z_ch.max(), 100),
        windows.blackmanharris(100),
        bounds_error=False,
        fill_value=0,
    )
    raminMK, ramaxMK = 334, 357
    decminMK, decmaxMK = -35, -26.5
    ra_range = (raminMK, ramaxMK)
    dec_range = (decminMK, decmaxMK)
    # all the other settings follow the default, which corresponds to the MeerKLASS L-band deep-field survey
    mock = MockSimulation(
        survey="meerklass_2021",
        band="L",
        flat_sky=True,
        num_discrete_source=1e5,
        tracer_bias_2=1.0,
        ra_range=ra_range,
        dec_range=dec_range,
        discrete_source_dndz=dndz,
        seed=12345,
    )
    # generate the mock tracer
    mock.propagate_mock_tracer_to_gal_cat()
    # grid to galaxy number count
    gal_count, _, _ = mock.grid_gal_to_field()
    kernel = gal_count.sum(axis=(0, 1))
    kernel /= kernel.max()
    input_dndz = dndz(mock.z_ch)
    input_dndz /= input_dndz.max()
    assert np.abs(input_dndz - kernel).mean() < 1e-1


def test_lightcone_count_and_dndz():
    """
    For the lightcone (non-flat-sky) mock, check that:

    1. the total number of generated galaxies inside the survey footprint matches
       ``num_discrete_source`` (within cosmic variance + Poisson scatter), and
    2. the recovered line-of-sight redshift distribution follows the input
       ``discrete_source_dndz`` shape.

    A non-uniform (linearly ramped) dN/dz is used so that the z-shape check is
    discriminating: a uniform distribution would give a shape MAE of ~0.3 against
    this ramp, well above the threshold below.
    """
    ra_range = (339, 351)
    dec_range = (-35, -30)
    # use the survey redshift range to build a ramped comoving number density
    base = MockSimulation(
        survey="meerklass_2021",
        band="L",
        ra_range=ra_range,
        dec_range=dec_range,
    )
    zmin, zmax = base.z_ch.min(), base.z_ch.max()
    zgrid = np.linspace(zmin - 0.05, zmax + 0.05, 200)
    ramp = 1.0 + 3.0 * (zgrid - zmin) / (zmax - zmin)
    ramp[zgrid < zmin] = 0
    ramp[zgrid > zmax] = 0
    dndz = interp1d(zgrid, ramp, bounds_error=False, fill_value=0)

    num = 40000
    seeds = [1, 2, 3]
    z_gal_list = []
    total_count = 0
    for seed in seeds:
        mock = MockSimulation(
            survey="meerklass_2021",
            band="L",
            ra_range=ra_range,
            dec_range=dec_range,
            kaiser_rsd=True,
            discrete_base_field=2,
            seed=seed,
            discrete_source_dndz=dndz,
        )
        mock.data = np.ones(mock.W_HI.shape)
        mock.w_HI = np.ones(mock.W_HI.shape)
        mock.counts = np.ones(mock.W_HI.shape)
        mock.trim_map_to_range()
        mock.downres_factor_radial = 1 / 2.0
        mock.downres_factor_transverse = 1 / 2.0
        mock.get_enclosing_box()
        mock.tracer_bias_2 = 1.9
        mock.num_discrete_source = num
        mock.propagate_mock_tracer_to_gal_cat()
        z_gal_list.append(mock.z_gal)
        total_count += len(mock.z_gal)

    # 1. total count matches num_discrete_source (averaged over seeds to suppress
    # per-realisation cosmic variance; 10% tolerance covers the residual scatter)
    mean_count = total_count / len(seeds)
    assert np.abs(mean_count / num - 1) < 0.1

    # 2. recovered redshift distribution follows the input dN/dz shape.
    # bin galaxies in comoving distance so that each bin is an equal-volume slice
    # (the box has constant transverse area), giving counts proportional to the
    # comoving number density dN/dz at the bin redshift.
    z_gal = np.concatenate(z_gal_list)
    chi = mock.astropy_cosmo_true.comoving_distance(z_gal).value
    n_bin = 8
    edges = np.linspace(chi.min(), chi.max(), n_bin + 1)
    centres = 0.5 * (edges[1:] + edges[:-1])
    counts, _ = np.histogram(chi, bins=edges)
    z_centres = mock.z_as_func_of_comov_dist(centres)
    shape_meas = counts / counts.max()
    shape_in = dndz(z_centres)
    shape_in = shape_in / shape_in.max()
    assert np.abs(shape_meas - shape_in).mean() < 0.1
    assert np.corrcoef(shape_meas, shape_in)[0, 1] > 0.9


def test_save_mock_products(saved_mock_prefix):
    import os
    import pickle

    hi_path = saved_mock_prefix + "HI_mock_0.pkl"
    gal_path = saved_mock_prefix + "gal_mock_0.fits"
    assert os.path.isfile(hi_path)
    assert os.path.isfile(gal_path)
    with open(hi_path, "rb") as handle:
        payload = pickle.load(handle)
    nu = np.linspace(900e6, 1000e6, 5)
    assert payload["HImap"].shape == (4, 4, nu.size)
    assert np.allclose(
        payload["HImap"], np.arange(4 * 4 * nu.size).reshape(4, 4, nu.size)
    )
    assert np.allclose(payload["freq"] * 1e6, nu)
    assert payload["wcs"] is not None
    reloaded = MockSimulation(
        nu=nu,
        wproj=payload["wcs"],
        num_pix_x=4,
        num_pix_y=4,
        flat_sky=True,
        seed=0,
        gal_file=gal_path,
    )
    reloaded.read_gal_cat(weight_col="WEIGHT", trim=False)
    assert np.allclose(reloaded.ra_gal, [10.0, 11.5])
    assert np.allclose(reloaded.dec_gal, [-2.0, 1.25])
    assert np.allclose(reloaded.z_gal, [0.42, 0.55])
    assert np.allclose(reloaded.weights_gal, [1.0, 0.5])


def test_save_mock_products_requires_catalogue():
    mock = MockSimulation(
        nu=np.linspace(900e6, 1000e6, 5),
        wproj=create_wcs(0.0, 0.0, [4, 4], [1.0, 1.0]),
        num_pix_x=4,
        num_pix_y=4,
        flat_sky=True,
        seed=0,
    )
    with pytest.raises(ValueError):
        mock.save_mock_products("unused_")


def _save_ready_mock():
    nu = np.linspace(900e6, 1000e6, 5)
    mock = MockSimulation(
        nu=nu,
        wproj=create_wcs(0.0, 0.0, [4, 4], [1.0, 1.0]),
        num_pix_x=4,
        num_pix_y=4,
        flat_sky=True,
        seed=0,
    )
    mock.data = np.ones((4, 4, nu.size))
    return mock


def test_save_mock_products_rejects_bad_inputs(tmp_path):
    mock = _save_ready_mock()
    mock._nu = None
    with pytest.raises(ValueError):
        mock.save_mock_products(str(tmp_path) + "/")

    mock = _save_ready_mock()
    mock.data = np.ones((4, 4))
    with pytest.raises(ValueError):
        mock.save_mock_products(str(tmp_path) + "/")

    mock = _save_ready_mock()
    mock._ra_gal = np.ones(2)
    mock._dec_gal = np.ones(1)
    mock._z_gal = np.ones(2)
    with pytest.raises(ValueError):
        mock.save_mock_products(str(tmp_path) + "/")

    mock = _save_ready_mock()
    mock._ra_gal = np.ones(2)
    mock._dec_gal = np.ones(2)
    mock._z_gal = np.ones(2)
    mock.weights_gal = np.ones(3)
    with pytest.raises(ValueError):
        mock.save_mock_products(str(tmp_path) + "/")


def test_save_mock_products_custom_stems(tmp_path):
    import os

    mock = _save_ready_mock()
    mock._ra_gal = np.array([1.0])
    mock._dec_gal = np.array([2.0])
    mock._z_gal = np.array([0.3])
    prefix = str(tmp_path) + os.sep
    hi_path, gal_path = mock.save_mock_products(
        prefix, hi_stem="cube_", gal_stem="catalogue_"
    )
    assert hi_path == prefix + "cube_0.pkl"
    assert gal_path == prefix + "catalogue_0.fits"
    assert os.path.isfile(hi_path)
    assert os.path.isfile(gal_path)
    assert not os.path.isfile(prefix + "HI_mock_0.pkl")
    assert not os.path.isfile(prefix + "gal_mock_0.fits")


def _small_kaiser_mock(parallel_plane=True):
    mock = MockSimulation(
        nu=np.linspace(789.1e6, 887.8e6, 16),
        hp_nside=8,
        ra_range=(0.0, 20.0),
        dec_range=(-10.0, 10.0),
        density="gaussian",
        kaiser_rsd=True,
        rsd_from_field=True,
        parallel_plane=parallel_plane,
        tracer_bias_1=1.5,
        seed=1,
    )
    mock.get_enclosing_box()
    return mock


def _mu2_times_delta(mock, delta):
    delta_k = np.fft.rfftn(np.asarray(delta), norm="forward")
    slicer = get_nd_slicer()
    kz = np.broadcast_to(np.asarray(mock.k_vec[2][slicer[2]]), delta_k.shape)
    k = np.asarray(mock.kmode)
    mu2 = np.zeros(delta_k.shape, dtype=float)
    nonzero = k != 0
    mu2[nonzero] = (kz[nonzero] / k[nonzero]) ** 2
    return float(mock.f_growth_true) * mu2 * delta_k


def _rms(values):
    return float(np.sqrt(np.mean(np.abs(np.asarray(values)) ** 2)))


def test_kaiser_parallel_plane_is_mu2():
    mock = _small_kaiser_mock(parallel_plane=True)
    rhs = _mu2_times_delta(mock, mock.mock_matter_field_r)
    got = mock.mock_kaiser_field_k_matter
    rms = _rms(rhs)
    assert np.allclose(got, rhs, rtol=1e-6, atol=1e-8 * rms)
    assert np.allclose(got[np.asarray(mock.kmode) == 0], 0.0, atol=1e-8 * rms)


def test_kaiser_tracer_uses_matter_velocity():
    mock = _small_kaiser_mock(parallel_plane=True)
    matter = mock.mock_tracer_field_1_r / mock.tracer_bias_1
    rhs = _mu2_times_delta(mock, matter)
    got = mock.mock_kaiser_field_k_tracer_1
    rms = _rms(rhs)
    assert np.allclose(got, rhs, rtol=1e-6, atol=1e-8 * rms)
    biased = _mu2_times_delta(mock, mock.mock_tracer_field_1_r)
    assert _rms(got - biased) / _rms(biased) > 0.2


def test_kaiser_local_los_is_nij_chi():
    mock = _small_kaiser_mock(parallel_plane=False)
    source = np.asarray(mock.mock_matter_field_r)
    delta_k = np.fft.rfftn(source, norm="forward")
    slicer = get_nd_slicer()
    kcomp = [np.asarray(mock.k_vec[i][slicer[i]]) for i in range(3)]
    k2 = np.asarray(mock.kmode) ** 2
    zero = np.asarray(mock.kmode) == 0
    box = np.array(np.meshgrid(*mock.x_vec, indexing="ij"))
    box = box + np.asarray(mock.box_origin)[:, None, None, None]
    nhat = box / np.sqrt((box**2).sum(axis=0))[None]
    kaiser_x = np.zeros(source.shape, dtype=float)
    for i in range(3):
        for j in range(i, 3):
            kij = (kcomp[i] * kcomp[j]) / k2
            kij = np.array(kij, dtype=float, copy=True)
            kij[zero] = 0.0
            chi = np.fft.irfftn(
                kij * delta_k,
                s=source.shape,
                axes=tuple(range(source.ndim)),
                norm="forward",
            )
            weight = 1.0 if i == j else 2.0
            kaiser_x += weight * nhat[i] * nhat[j] * chi
    expected = np.fft.rfftn(float(mock.f_growth_true) * kaiser_x, norm="forward")
    got = mock.mock_kaiser_field_k_matter
    rms = _rms(expected)
    assert np.allclose(got, expected, rtol=1e-6, atol=1e-8 * rms)

    u_r = np.asarray(mock.mock_velocity_u_matter)
    u_parallel = (u_r * nhat).sum(axis=0)
    y_dot = 0.0
    for i in range(3):
        y_k = np.fft.rfftn(u_parallel * nhat[i], norm="forward")
        y_dot = y_dot + y_k * kcomp[i]
    old = 1j * float(mock.f_growth_true) * y_dot
    assert _rms(got - old) / _rms(got) > 1e-3


def test_tracer_velocity_properties_are_built():
    mock = _small_kaiser_mock()
    mock.tracer_bias_2 = 1.5
    velocity_1 = mock.mock_velocity_u_tracer_1
    velocity_2 = mock.mock_velocity_u_tracer_2
    assert velocity_1.shape[0] == 3
    assert velocity_2.shape == velocity_1.shape


def test_kaiser_source_density_rejects_unknown_field():
    mock = _small_kaiser_mock()
    with pytest.raises(ValueError, match="field must be"):
        mock.get_mock_kaiser_field_k("galaxy")


def test_positive_density_for_poisson_modes_and_edges():
    from meer21cm.mock import positive_density_for_poisson

    with pytest.raises(ValueError, match="mode"):
        positive_density_for_poisson(np.zeros(4), mode="power")
    with pytest.raises(ValueError, match="max_scale"):
        positive_density_for_poisson(np.zeros(4), max_scale=0.5)
    with pytest.raises(ValueError, match="max_scale"):
        positive_density_for_poisson(np.zeros(4), max_scale=np.inf)

    # Empty array
    empty_rate, empty_info = positive_density_for_poisson(np.zeros(0))
    assert empty_rate.size == 0
    assert empty_info == {"frac_negative": 0.0, "scale": 1.0, "clamped": False}

    # Strictly non-negative 1 + delta -> exact no-op fast path
    rng = np.random.default_rng(7)
    delta_pos = np.exp(rng.normal(0.0, 0.5, size=(16, 16, 16))) - 1.0
    delta_pos -= delta_pos.mean()
    rate_noop, info_noop = positive_density_for_poisson(delta_pos, mode="rescale")
    assert info_noop["frac_negative"] == 0.0
    assert info_noop["scale"] == 1.0
    assert not info_noop["clamped"]
    assert np.allclose(rate_noop, 1.0 + delta_pos, rtol=1e-6, atol=1e-6)

    # All non-positive -> all zeros
    rate_zero, info_zero = positive_density_for_poisson(-np.ones((4, 4, 4)))
    assert np.all(rate_zero == 0.0)
    assert info_zero["frac_negative"] == 0.0
    assert info_zero["scale"] == 1.0
    rate_neg, info_neg = positive_density_for_poisson(-2.0 * np.ones((4, 4, 4)))
    assert np.all(rate_neg == 0.0)
    assert info_neg["frac_negative"] == 1.0

    # Constant strided subsample (var_d == 0) skips root-finding cleanly
    d_const_stride = np.array([-2.0, 0.5, -2.0, 0.5, -2.0, 0.5])
    rate_cs, info_cs = positive_density_for_poisson(
        d_const_stride, mode="rescale", max_sample=3
    )
    assert info_cs["scale"] == 1.0
    assert not info_cs["clamped"]
    assert rate_cs.mean() == pytest.approx(1.0)

    # Already cov_ratio >= 1 at a = 1 (f_lo >= 0) keeps scale == 1 without clamping
    d_already = np.array([-1.2, -1.2, -1.2, -0.5])
    rate_al, info_al = positive_density_for_poisson(
        d_already, mode="rescale", max_sample=None
    )
    assert info_al["scale"] == 1.0
    assert not info_al["clamped"]
    assert rate_al.mean() == pytest.approx(1.0)

    # All-negative delta with -1 < dmax < 0: a=max_scale drives mean_y -> 0,
    # triggering the mean_y <= 0 guard and retaining scale=1 so rate stays nonzero
    d_all_neg = np.array([-2.0, -0.5, -0.5, -0.5])
    rate_an, info_an = positive_density_for_poisson(
        d_all_neg, mode="rescale", max_scale=5.0, max_sample=None
    )
    assert info_an["clamped"]
    assert info_an["scale"] == 1.0
    assert rate_an.mean() == pytest.approx(1.0)
    assert np.all(rate_an >= 0.0)

    # Skewed field with significant negative tail (mimicking lognormal + linear Kaiser)
    g = rng.normal(0.0, 1.4, size=200_000)
    d_ln = np.exp(g - 0.5 * g.var()) - 1.0
    d_rsd = d_ln + rng.normal(0.0, 1.2, size=d_ln.size)
    d_rsd -= d_rsd.mean()
    assert np.mean(d_rsd < -1.0) > 0.25

    rate_r, info_r = positive_density_for_poisson(
        d_rsd, mode="rescale", max_sample=50_000
    )
    assert np.all(rate_r >= 0.0)
    assert rate_r.mean() == pytest.approx(1.0, rel=1e-6)
    assert info_r["frac_negative"] > 0.25
    assert info_r["scale"] > 1.0
    assert not info_r["clamped"]
    cov_ratio = np.mean((rate_r - 1.0) * d_rsd) / np.var(d_rsd)
    assert abs(cov_ratio - 1.0) < 0.02
    assert abs(np.std(rate_r - 1.0) / np.std(d_rsd) - 1.0) < 0.15

    # float32 input preserves dtype
    rate_f32, info_f32 = positive_density_for_poisson(
        d_rsd.astype(np.float32), mode="rescale", max_sample=50_000
    )
    assert rate_f32.dtype == np.float32
    assert rate_f32.mean() == pytest.approx(1.0, rel=1e-4)
    assert info_f32["scale"] == pytest.approx(info_r["scale"], rel=1e-3)

    rate_c, info_c = positive_density_for_poisson(d_rsd, mode="clip")
    assert np.all(rate_c >= 0.0)
    assert rate_c.mean() == pytest.approx(1.0, rel=1e-6)
    assert info_c["scale"] == 1.0
    assert np.std(rate_c - 1.0) < np.std(d_rsd)

    # Pathological large-variance Gaussian hits max_scale cleanly without blowup
    d_gauss = rng.normal(0.0, 5.0, size=50_000)
    d_gauss -= d_gauss.mean()
    rate_clamped, info_clamped = positive_density_for_poisson(
        d_gauss, mode="rescale", max_scale=5.0
    )
    assert np.all(rate_clamped >= 0.0)
    assert info_clamped["clamped"]
    assert info_clamped["scale"] == pytest.approx(5.0)
    assert np.isfinite(rate_clamped).all()


def test_rsd_from_field_nonlinear_high_bias_no_amplitude_blowup():
    """Regression test: high-bias nonlinear lognormal + field-level Kaiser
    must not blow up sampled galaxy auto/cross power (formerly 30x-600x)."""
    from meer21cm.util import create_wcs

    nu = 700e6 + np.arange(80) * 0.1328125e6
    wcs = create_wcs(145.0, -1.7, [12, 12], [0.5, 0.5])
    mock = MockSimulation(
        wproj=wcs,
        num_pix_x=12,
        num_pix_y=12,
        nu=nu,
        ra_range=(142.0, 148.0),
        dec_range=(-4.7, 1.3),
        seed=0,
        tracer_bias_1=1.47,
        tracer_bias_2=2.30,
        sigma_v_1=250.0,
        sigma_v_2=0.0,
        mean_amp_1=1.0,
        mean_amp_2=1.0,
        ps_type="nonlinear",
        density="lognormal",
        kaiser_rsd=True,
        rsd_from_field=True,
        parallel_plane=False,
        downres_factor_transverse=1.0 / 3.0,
        downres_factor_radial=1.0 / 3.0,
        num_discrete_source=5e6,
        filter_map_los=False,
        auto_set_radecnu_bounds=False,
        k1dbins=np.array([0.05, 0.15, 0.35, 0.70]),
    )
    mock.W_HI = np.ones((12, 12, nu.size), dtype=bool)
    mock.w_HI = np.ones((12, 12, nu.size), dtype=float)
    mock.get_enclosing_box()

    assert mock.last_negative_density_info is None
    assert mock.negative_density_handling == "rescale"
    with pytest.raises(ValueError, match="negative_density_handling"):
        mock.negative_density_handling = "invalid"

    # Trigger galaxy sampling with default 'rescale'
    pos = mock.mock_tracer_position_in_box
    info = mock.last_negative_density_info
    assert info is not None
    assert info["frac_negative"] > 0.25
    assert 1.05 < info["scale"] < 1.5
    assert not info["clamped"]

    grid_bins = [center_to_edges(mock.x_vec[i]) for i in range(3)]
    count, _ = np.histogramdd(pos, bins=grid_bins)
    mock.field_1 = mock.mock_tracer_field_1
    mock.field_2 = count.astype(np.float64) / count.mean() - 1.0
    shot_noise = float(np.prod(mock.box_len) / count.sum())
    pgg_samp, _, _ = mock.get_1d_power(mock.auto_power_3d_2)
    pxg_samp, _, _ = mock.get_1d_power(mock.cross_power_3d)

    # Compare against the raw Eulerian redshift-space field
    mock.field_2 = mock.mock_tracer_field_2
    pgg_raw, _, _ = mock.get_1d_power(mock.auto_power_3d_2)
    pxg_raw, _, _ = mock.get_1d_power(mock.cross_power_3d)

    assert np.allclose((pgg_samp - shot_noise) / pgg_raw, 1.0, atol=0.15)
    assert np.allclose(pxg_samp / pxg_raw, 1.0, atol=0.10)

    # Switching to 'clip' clears cache and runs cleanly with scale == 1
    mock.negative_density_handling = "clip"
    assert mock.negative_density_handling == "clip"
    assert mock._mock_tracer_position_in_box is None
    _ = mock.mock_tracer_position_in_box
    assert mock.last_negative_density_info["scale"] == 1.0

    # All-zero rate field (density_field == -1) hits the norm == 0 path cleanly
    mock.get_mock_tracer_position_in_box(
        2, density_field=-np.ones(mock.box_ndim, dtype=mock.real_dtype)
    )
    assert mock._mock_tracer_position_in_box.shape == (0, 3)
    assert mock.last_negative_density_info["scale"] == 1.0


def test_sparse_poisson_sampler_exact_equivalence():
    """Sparse nonzero Poisson lookup matches dense meshgrid bit-for-bit."""
    from meer21cm.util import create_wcs, redshift_to_freq

    nu = np.linspace(redshift_to_freq(0.75), redshift_to_freq(0.65), 8)
    mock = MockSimulation(
        wproj=create_wcs(ra_cr=150.0, dec_cr=-2.5, ngrid=[10, 8], resol=0.5),
        num_pix_x=10,
        num_pix_y=8,
        ra_range=[147.0, 153.0],
        dec_range=[-5.0, 0.0],
        nu=nu,
        num_discrete_source=250,
        downres_factor_transverse=2.0,
        downres_factor_radial=2.0,
        seed=42,
    )
    mock.get_enclosing_box()
    z_sel = np.arange(mock.box_ndim[2])
    density = np.full(tuple(mock.box_ndim), 0.25, dtype=np.float64)
    dndz_w = np.ones_like(density)

    rng_ref = np.random.default_rng(123)
    n_ref = rng_ref.poisson(density * dndz_w)
    x_chunk = np.meshgrid(
        mock.x_vec[0], mock.x_vec[1], mock.x_vec[2][z_sel], indexing="ij"
    )
    pos_ref = np.array([x.flatten() for x in x_chunk]).T.repeat(n_ref.flatten(), axis=0)
    pos_ref += (
        rng_ref.uniform(-0.5, 0.5, size=(pos_ref.shape[0], 3)) * mock.box_resol[None, :]
    )

    pos_sparse = mock._sample_tracer_positions_from_density_chunk(
        density, dndz_w, z_sel, np.random.default_rng(123)
    )
    np.testing.assert_array_equal(pos_sparse, pos_ref)
    assert mock._sample_tracer_positions_from_density_chunk(
        np.zeros_like(density), dndz_w, z_sel, np.random.default_rng(7)
    ).shape == (0, 3)


def test_cached_mock_matrices_beam_fft_and_lognormal_kernel():
    """Issue #195 & Option 1 caches: exact parity across seeds and explicit kwargs."""
    from meer21cm.mock import (
        generate_lognormal_field,
        generate_lognormal_field_from_kernel,
        prepare_lognormal_kernel,
    )
    from meer21cm.telescope import dish_beam_sigma, prepare_beam_fft
    from meer21cm.util import create_wcs, redshift_to_freq

    nu = np.linspace(redshift_to_freq(0.75), redshift_to_freq(0.65), 6)
    mock = MockSimulation(
        wproj=create_wcs(ra_cr=150.0, dec_cr=-2.5, ngrid=[10, 8], resol=0.5),
        num_pix_x=10,
        num_pix_y=8,
        ra_range=[147.0, 153.0],
        dec_range=[-5.0, 0.0],
        nu=nu,
        sigma_beam_ch=dish_beam_sigma(13.5, nu),
        tracer_bias_1=1.0,
        tracer_bias_2=1.0,
        num_discrete_source=200,
        downres_factor_transverse=1.5,
        downres_factor_radial=1.5,
        seed=0,
    )
    mock.W_HI = np.ones((10, 8, 6), dtype=bool)
    mock.w_HI = np.ones((10, 8, 6), dtype=float)
    mock.get_enclosing_box()

    # 1. Lognormal kernel cache persists across seeds and matches direct generator
    f0 = mock.mock_tracer_field_1.copy()
    assert len(mock.lognormal_kernel_cache) == 1
    p_ref = mock.auto_power_tracer_1_model_noobs
    dg, sig2 = prepare_lognormal_kernel(mock.box_ndim, mock.box_len, p_ref)
    f0_direct = generate_lognormal_field(mock.box_ndim, mock.box_len, p_ref, 0)
    f0_kern = generate_lognormal_field_from_kernel(
        mock.box_ndim, mock.box_len, dg, sig2, 0
    )
    np.testing.assert_allclose(f0_kern, f0_direct, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(f0, f0_direct * mock.mock_amp_1, rtol=1e-13, atol=1e-14)

    mock.seed = 1
    assert len(mock.lognormal_kernel_cache) == 1
    f1 = mock.mock_tracer_field_1.copy()
    assert not np.allclose(f1, f0)

    # 2. propagate_mock_field_to_data caches box_to_sky_matrix across calls & beam_fft matches
    map_auto = mock.propagate_mock_field_to_data(f1, beam=True)
    pmat = mock._box_to_sky_matrix
    assert pmat is not None
    counts = np.asarray(pmat.sum(axis=1)).reshape((10, 8, 6))
    bfft = prepare_beam_fft(mock.beam_image, (counts > 0).astype(mock.real_dtype))
    map_fast = mock.propagate_mock_field_to_data(
        f1, beam=True, projection_matrix=pmat, beam_fft=bfft
    )
    np.testing.assert_allclose(map_fast, map_auto, rtol=1e-12, atol=1e-13)
    # Second call reuses the exact same cached matrix object
    _ = mock.propagate_mock_field_to_data(f0, beam=False)
    assert mock._box_to_sky_matrix is pmat
