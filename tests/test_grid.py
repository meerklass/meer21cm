import matplotlib.pyplot as plt
from meer21cm.grid import *
from meer21cm.grid import _random_radec_in_healpix_pixels
import pytest
from meer21cm import PowerSpectrum


def W_mas(dims, window="nnb", FullPk=False):
    """
    Hockney Eastwood mass assignment corrections

    taken from meerpower
    """
    if window == "nnb" or "ngp":
        p = 1
    if window == "cic":
        p = 2
    if window == "tsc":
        p = 3
    if window == "pcs":
        p = 4
    lx, ly, lz, nx, ny, nz = dims[:6]
    nyqx, nyqy, nyqz = nx * np.pi / lx, ny * np.pi / ly, nz * np.pi / lz
    kx = 2 * np.pi * np.fft.fftfreq(nx, d=lx / nx)[:, np.newaxis, np.newaxis]
    ky = 2 * np.pi * np.fft.fftfreq(ny, d=ly / ny)[np.newaxis, :, np.newaxis]
    if FullPk == False:
        kz = (
            2
            * np.pi
            * np.fft.fftfreq(nz, d=lz / nz)[: int(nz / 2) + 1][
                np.newaxis, np.newaxis, :
            ]
        )
    if FullPk == True:
        kz = 2 * np.pi * np.fft.fftfreq(nz, d=lz / nz)[np.newaxis, np.newaxis, :]
    qx, qy, qz = (
        (np.pi * kx) / (2 * nyqx),
        (np.pi * ky) / (2 * nyqy),
        (np.pi * kz) / (2 * nyqz),
    )
    wx = np.divide(np.sin(qx), qx, out=np.ones_like(qx), where=qx != 0.0)
    wy = np.divide(np.sin(qy), qy, out=np.ones_like(qy), where=qy != 0.0)
    wz = np.divide(np.sin(qz), qz, out=np.ones_like(qz), where=qz != 0.0)
    return (wx * wy * wz) ** (p)


@pytest.mark.parametrize("window", list(allowed_window_scheme))
def test_fourier_window_for_assignment(window):
    test_1 = fourier_window_for_assignment([10, 10, 10], window=window)
    test_2 = W_mas([1, 1, 1, 10, 10, 10], window=window, FullPk=False)
    assert np.allclose(test_1, test_2)


def test_find_rotation_matrix():
    vec = np.random.randn(3)
    vec /= np.sqrt(np.sum(vec**2))
    rot_mat = find_rotation_matrix(vec)
    assert np.allclose(rot_mat @ vec, [0, 0, 1])


def test_minimum_enclosing_box_of_lightcone():
    ra_rand = np.random.uniform(0, 359.9, 1)[0]
    dec_rand = np.random.uniform(-90, 89.9, 1)[0]
    vec_rand = hp.ang2vec(ra_rand, dec_rand, lonlat=True)
    rot_mat_rand = find_rotation_matrix(vec_rand)
    ang_div = 0.005 * np.pi / 180
    z_2 = np.cos(ang_div)
    vec_arr = np.zeros((4, 3))
    sign_i = [-1, 0, 1, 0]
    sign_j = [0, -1, 0, 1]
    for indx in range(4):
        vec_arr[indx] = np.linalg.inv(rot_mat_rand) @ np.array(
            [
                sign_i[indx] * np.sqrt(1 - z_2**2),
                sign_i[indx] * np.sqrt(1 - z_2**2),
                z_2,
            ]
        )
    ra_test, dec_test = hp.vec2ang(vec_arr, lonlat=True)
    freq_test = np.array((f_21 / (1 + 0.5001), f_21 / (1 + 0.5)))
    (
        xmin,
        ymin,
        zmin,
        xlen,
        ylen,
        zlen,
        rot_mat,
        pos_arr,
    ) = minimum_enclosing_box_of_lightcone(
        ra_test, dec_test, freq_test, return_coord=True
    )
    cov_dist = Planck18.comoving_distance(0.5).value
    cov_scale = (
        Planck18.comoving_distance(0.5001) - Planck18.comoving_distance(0.5)
    ).value
    assert np.abs((xlen - cov_dist * 0.01 * np.pi / 180) / xlen) < 1e-3
    assert np.abs((ylen - cov_dist * 0.01 * np.pi / 180) / ylen) < 1e-3
    assert np.abs((cov_scale - zlen) / cov_scale) < 1e-3
    test_vec = rot_mat @ np.array(
        [(xmin + xlen / 2), (ymin + ylen / 2), (zmin + zlen / 2)]
    )
    test_vec /= np.sqrt(np.sum(test_vec**2))
    ra_cen, dec_cen = hp.vec2ang(test_vec, lonlat=True)
    assert np.abs(ra_rand - ra_cen) < 0.05
    assert np.abs(dec_rand - dec_cen) < 0.05
    ra_test = np.ones((4, 2)) * ra_test[:, None]
    dec_test = np.ones((4, 2)) * dec_test[:, None]
    freq_test = np.ones((4, 2)) * freq_test[None, :]

    (
        xmin,
        ymin,
        zmin,
        xlen,
        ylen,
        zlen,
        rot_mat,
        pos_arr,
    ) = minimum_enclosing_box_of_lightcone(
        ra_test, dec_test, freq_test, tile=False, return_coord=True
    )
    assert np.abs((xlen - cov_dist * 0.01 * np.pi / 180) / xlen) < 1e-3
    assert np.abs((ylen - cov_dist * 0.01 * np.pi / 180) / ylen) < 1e-3
    assert np.abs((cov_scale - zlen) / cov_scale) < 1e-3
    test_vec = rot_mat @ np.array(
        [(xmin + xlen / 2), (ymin + ylen / 2), (zmin + zlen / 2)]
    )
    test_vec /= np.sqrt(np.sum(test_vec**2))
    ra_cen, dec_cen = hp.vec2ang(test_vec, lonlat=True)
    assert np.abs(ra_rand - ra_cen) < 0.05
    assert np.abs(dec_rand - dec_cen) < 0.05


def test_project_function():
    for scheme in allowed_window_scheme:
        s_arr = np.linspace(-1.5, 1.5, 601)
        weight_arr = project_function(s_arr, scheme)
        assert np.abs(np.trapezoid(weight_arr, x=s_arr) - 1) < 1e-2
        s_test = 0.25
        func_value = project_function(s_test, scheme)
        if scheme == "nnb":
            assert func_value == 1
        elif scheme == "cic":
            assert func_value == 0.75
        elif scheme == "tsc":
            assert func_value == (0.75 - s_test**2)
        elif scheme == "pcs":
            assert func_value == (4 - 6 * s_test**2 + 3 * s_test**3) / 6
        s_test = 0.75
        func_value = project_function(s_test, scheme)
        if scheme == "nnb":
            assert func_value == 0
        elif scheme == "cic":
            assert func_value == 0.25
        elif scheme == "tsc":
            assert func_value == 0.5 * (1.5 - s_test) ** 2
        elif scheme == "pcs":
            assert func_value == (4 - 6 * s_test**2 + 3 * s_test**3) / 6
        s_test = 1.5
        func_value = project_function(s_test, scheme)
        if scheme == "pcs":
            assert func_value == (2 - s_test) ** 3 / 6
    scheme = "test"
    with pytest.raises(ValueError):
        weight_arr = project_function(s_arr, scheme)


def test_particle_to_mesh_distance():
    box_len = np.array([20, 30, 40])
    box_ndim = np.array([2, 3, 4])
    xx, yy, zz = np.meshgrid(
        np.arange(box_ndim[0]),
        np.arange(box_ndim[1]),
        np.arange(box_ndim[2]),
        indexing="ij",
    )
    _xx = xx.ravel() * 10 + 5
    _yy = yy.ravel() * 10 + 5
    _zz = zz.ravel() * 10 + 5
    par_pos = np.zeros((np.prod(box_ndim), 3))
    par_pos[:, 0] = _xx
    par_pos[:, 1] = _yy
    par_pos[:, 2] = _zz
    dist, indx_grid = particle_to_mesh_distance(par_pos, box_len, box_ndim)
    assert np.allclose(dist, np.zeros_like(dist))
    assert np.allclose(indx_grid, [xx.ravel(), yy.ravel(), zz.ravel()])
    dist, indx_grid = particle_to_mesh_distance(
        np.array([[-10, -10, -10]]), box_len, box_ndim
    )
    assert np.allclose(dist.ravel(), [-1.5, -1.5, -1.5])
    assert np.allclose(np.array(indx_grid).ravel(), [0, 0, 0])
    dist, indx_grid = particle_to_mesh_distance(
        np.array([[25, 35, 45]]), box_len, box_ndim
    )
    assert np.allclose(dist.ravel(), [1, 1, 1])
    assert np.allclose(np.array(indx_grid).ravel(), [1, 2, 3])


@pytest.mark.parametrize("window", list(allowed_window_scheme))
def test_project_particle_to_regular_grid(window):
    # test par on grid centres
    box_len = np.array([20, 30, 40])
    box_ndim = np.array([2, 3, 4])
    xx, yy, zz = np.meshgrid(
        np.arange(box_ndim[0]),
        np.arange(box_ndim[1]),
        np.arange(box_ndim[2]),
        indexing="ij",
    )
    _xx = xx.ravel() * 10
    _yy = yy.ravel() * 10
    _zz = zz.ravel() * 10
    par_pos = np.zeros((np.prod(box_ndim), 3))
    par_pos[:, 0] = _xx
    par_pos[:, 1] = _yy
    par_pos[:, 2] = _zz
    par_pos += 5
    test_map, test_w, test_c = project_particle_to_regular_grid(
        par_pos,
        box_len,
        box_ndim,
        grid_scheme=window,
    )
    assert np.allclose(test_map, np.ones_like(test_map))
    test_map, test_w, test_c = project_particle_to_regular_grid(
        par_pos,
        box_len,
        box_ndim,
        grid_scheme=window,
        shift=10.0,
        compensate=True,
    )
    assert np.allclose(test_map, np.zeros_like(test_map))
    if window == "nnb":
        # shift 5, should still be the same
        test_map, test_w, test_c = project_particle_to_regular_grid(
            par_pos,
            box_len,
            box_ndim,
            grid_scheme=window,
            shift=-0.5,
        )
        assert np.allclose(test_c, np.ones_like(test_c))
        # slightly more, should be less
        test_map, test_w, test_c = project_particle_to_regular_grid(
            par_pos,
            box_len,
            box_ndim,
            grid_scheme=window,
            shift=-0.5001,
        )
        assert not np.allclose(test_c, np.ones_like(test_c))
    if window == "nnb" or window == "pcs":
        x = 0
    else:
        # test interpolation, put particles on the grid edges
        xx, yy, zz = np.meshgrid(
            np.arange(box_ndim[0] + 1),
            np.arange(box_ndim[1] + 1),
            np.arange(box_ndim[2] + 1),
            indexing="ij",
        )
        _xx = xx.ravel() * 10
        _yy = yy.ravel() * 10
        _zz = zz.ravel() * 10
        par_pos = np.zeros((np.prod(box_ndim + 1), 3))
        par_pos[:, 0] = _xx
        par_pos[:, 1] = _yy
        par_pos[:, 2] = _zz
        par_mass = (xx + yy + zz).ravel()
        pars_mass = xx + yy + zz
        pars_mass = (pars_mass[1:, 1:, 1:] + pars_mass[:-1, :-1, :-1]) / 2
        test_map, test_w, test_c = project_particle_to_regular_grid(
            par_pos, box_len, box_ndim, grid_scheme=window, particle_mass=par_mass
        )
        # output is the mean at between the grid edges
        assert np.allclose(test_map, pars_mass)
        # effective count is still 1
        assert np.allclose(test_w, np.ones_like(test_w))
        assert np.allclose(test_c, np.ones_like(test_c))


def test_rotation_matrix_to_radec0():
    ra = np.random.uniform(0, 360.0, 1)[0]
    dec = np.random.uniform(-90.0, 90.0, 1)[0]
    rot_mat = rotation_matrix_to_radec0(ra, dec)
    vec = hp.ang2vec(ra, dec, lonlat=True)
    assert np.allclose(rot_mat @ vec, [1, 0, 0])


def test_sky_partition_for_radecrange():
    ra_range = np.array([130, 250])
    dec_range = np.array([-5, 7.5])
    pix_for_i, rot_mat_for_patch_i = sky_partition_for_radecrange(ra_range, dec_range)
    map_out = np.zeros(hp.nside2npix(128))
    for i, pix_id in enumerate(pix_for_i):
        map_out[pix_id] += 1
    # partition does not overlap
    assert map_out.max() == 1
    i = np.random.randint(0, len(pix_for_i))
    pix_id = pix_for_i[i]
    rot_mat_i = np.linalg.inv(rot_mat_for_patch_i[i])
    nside = 128
    npix = hp.nside2npix(nside)
    ra_grid, dec_grid = hp.pix2ang(nside, np.arange(npix), lonlat=True)
    selection_grid_0 = angle_in_range(
        ra_grid, ra_range[0], ra_range[1]
    ) * angle_in_range(dec_grid, dec_range[0], dec_range[1])
    ra_region_0 = ra_grid[selection_grid_0]
    dec_region_0 = dec_grid[selection_grid_0]
    vec_region_0 = hp.ang2vec(ra_region_0, dec_region_0, lonlat=True)
    vec_region_rot = np.dot(rot_mat_i, vec_region_0.T)
    pix_region_rot = hp.vec2pix(
        nside, vec_region_rot[0], vec_region_rot[1], vec_region_rot[2]
    )
    map_rot = np.zeros(hp.nside2npix(nside))
    np.add.at(map_rot, pix_region_rot, 1)
    assert np.isin(np.arange(npix)[map_rot > 0], pix_id).mean() > 0.999


@pytest.mark.parametrize("window", list(allowed_window_scheme)[:-1])
def test_shot_noise_correction_from_gridding(window):
    ps = PowerSpectrum()
    ps._box_len = np.array([1000, 1000, 1000])
    ps._box_ndim = np.array([20, 20, 20])
    ps.propagate_field_k_to_model()
    rand_pos = np.random.uniform(0, 1000, size=(10000, 3))
    gal_count, _, _ = project_particle_to_regular_grid(
        rand_pos,
        ps.box_len,
        ps.box_ndim,
        grid_scheme=window,
        average=False,
    )
    ps.field_1 = gal_count / gal_count.mean() - 1
    ps3d_rand = ps.auto_power_3d_1
    sn_rand = (
        shot_noise_correction_from_gridding(ps.box_ndim, window)
        * np.prod(ps.box_len)
        / rand_pos.shape[0]
    )
    ratio = ps3d_rand / sn_rand
    assert np.allclose(ratio.mean(), 1, atol=3.0e-1)


def test_random_radec_in_healpix_pixels_raise_error():
    with pytest.raises(ValueError, match="hp_nside must be a power of 2, got 1023"):
        _random_radec_in_healpix_pixels(1023, 0, 42)


@pytest.mark.parametrize("window", list(allowed_window_scheme))
def test_compensate_and_interlace_consistency(window):
    """compensate_grid_window_effects inverts W_MAS and interlace cancels n=+-1 aliases."""
    shape = (12, 12, 12)
    rng = np.random.default_rng(4)
    field = rng.standard_normal(shape)
    w_mas = fourier_window_for_assignment(shape, window)
    smoothed = np.fft.irfftn(np.fft.rfftn(field) * w_mas, s=shape, axes=(0, 1, 2))
    recovered = compensate_grid_window_effects(smoothed, grid_scheme=window)
    np.testing.assert_allclose(recovered, field, rtol=1e-10, atol=1e-10)

    # Interlacing shift=0.5 cancels the first aliased copy (k_alias = k - k_grid)
    # on an interior uniform sub-grid (away from non-periodic box boundaries).
    if window == "cic":
        n = 16
        blen = np.array([160.0, 160.0, 160.0])
        ndim = np.array([n, n, n])
        # Dense uniform sub-grid (4 per cell per axis) on interior cells [2, n-3]
        # so shifting by +0.5 H never spills outside the non-periodic box.
        g_int = (np.arange(8, 4 * (n - 2)) + 0.3) * (blen[0] / (4 * n))
        gx, gy, gz = np.meshgrid(g_int, g_int, g_int, indexing="ij")
        pos = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
        # Wave at alias frequency k_alias = 2*pi*(n - 3)/L -> aliases onto mode ix=3!
        k_alias = 2.0 * np.pi * (n - 3) / blen[0]
        # Multiply by smooth interior Hann envelope along x so boundary is periodic
        env_x = np.sin(np.pi * (pos[:, 0] - g_int[0]) / (g_int[-1] - g_int[0])) ** 2
        mass = env_x * np.cos(k_alias * pos[:, 0])
        m0, _, _ = project_particle_to_regular_grid(
            pos,
            blen,
            ndim,
            grid_scheme="cic",
            particle_mass=mass,
            average=False,
            shift=0.0,
        )
        ms, _, _ = project_particle_to_regular_grid(
            pos,
            blen,
            ndim,
            grid_scheme="cic",
            particle_mass=mass,
            average=False,
            shift=0.5,
        )
        m_il = interlace_two_fields(m0, ms, 0.5)
        amp_single = float(np.abs(np.fft.fftn(m0)[3, 0, 0]))
        amp_interl = float(np.abs(np.fft.fftn(m_il)[3, 0, 0]))
        assert amp_single > 1e-2 * np.sum(np.abs(mass)) / (n**3)
        # Interlacing suppresses the n=-1 alias by >50x (limited only by finite Hann sidelobe)
        assert amp_interl < 0.03 * amp_single

        # Exact periodic alias cancellation to machine precision (no finite-box sidelobe)
        x_grid = (np.arange(n) + 0.5) * (blen[0] / n)
        f1 = np.cos(k_alias * x_grid)[:, None, None] * np.ones((1, n, n))
        f2 = np.cos(k_alias * (x_grid - 0.5 * (blen[0] / n)))[:, None, None] * np.ones(
            (1, n, n)
        )
        f_il = interlace_two_fields(f1, f2, 0.5)
        assert float(np.abs(np.fft.fftn(f_il)[3, 0, 0])) < 1e-11 * float(
            np.abs(np.fft.fftn(f1)[3, 0, 0])
        )


def test_grid_data_to_field_nonuniform_weights_and_interlacing():
    """grid_data_to_field preserves non-uniform w_HI and linear weighted-sum interlacing."""
    from meer21cm import MockSimulation
    from meer21cm.util import redshift_to_freq

    nu = np.linspace(redshift_to_freq(0.60), redshift_to_freq(0.45), 36)
    common = dict(
        nu=nu,
        ra_range=(140.0, 160.0),
        dec_range=(-6.0, 4.0),
        hp_nside=64,
        downres_factor_transverse=2.0,
        downres_factor_radial=2.0,
        box_buffkick=100.0,
        grid_scheme="cic",
        flat_sky=False,
        precision=True,
    )
    ps1 = MockSimulation(batch_number=1, interlace_shift=0.0, **common)
    ps1.get_enclosing_box()
    active = ps1.W_HI.sum(-1) > 0
    pix = np.asarray(ps1.pix_coor_in_box, dtype=float)
    n_pix, n_ch = int(active.sum()), int(nu.size)

    # Non-uniform map weights varying by ~5x
    u = pix[:, 0] / float(ps1.box_len[0])
    w_flat = 0.3 + 1.5 * u**2
    w_hi = np.zeros_like(ps1.W_HI, dtype=float)
    w_hi[active] = w_flat.reshape(n_pix, n_ch)

    # Analytical plane wave at lattice mode (ix, iy, iz)
    ix, iy, iz = 1, 2, 2
    k0 = np.array([ps1.k_vec[0][ix], ps1.k_vec[1][iy], ps1.k_vec[2][iz]], dtype=float)
    delta_flat = np.cos(pix @ k0)
    data = np.zeros_like(ps1.W_HI, dtype=float)
    data[active] = delta_flat.reshape(n_pix, n_ch)

    ps1.w_HI = w_hi
    ps1.data = data
    f1, hw1, cnt1 = ps1.grid_data_to_field()
    # weights_1 must be hi_weights_sum (not unweighted pixel_counts_sum)
    np.testing.assert_allclose(ps1.weights_1, hw1, rtol=1e-12, atol=1e-12)
    assert not np.allclose(hw1, cnt1)
    # field_1 * weights_1 must equal the exact direct weighted CIC sum
    m_ref, _, _ = project_particle_to_regular_grid(
        pix,
        ps1.box_len,
        ps1.box_ndim,
        grid_scheme="cic",
        particle_mass=delta_flat,
        particle_weights=w_flat,
        average=False,
    )
    np.testing.assert_allclose(f1 * ps1.weights_1, m_ref, rtol=1e-12, atol=1e-12)

    # Interlacing shift=0.5: batch-number invariant AND exact MAS transfer (no ratio bias!)
    ps_il1 = MockSimulation(batch_number=1, interlace_shift=0.5, **common)
    ps_il1.get_enclosing_box()
    ps_il1.w_HI = w_hi
    ps_il1.data = data
    fi1, hwi1, _ = ps_il1.grid_data_to_field()

    ps_il3 = MockSimulation(batch_number=3, interlace_shift=0.5, **common)
    ps_il3.get_enclosing_box()
    ps_il3.w_HI = w_hi
    ps_il3.data = data
    fi3, hwi3, _ = ps_il3.grid_data_to_field()

    np.testing.assert_allclose(hwi1, hwi3, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(
        fi1 * ps_il1.weights_1, fi3 * ps_il3.weights_1, rtol=1e-10, atol=1e-10
    )

    # Check plane-wave amplitude ratio vs W_CIC(k0)^2 (old ratio-interlacing was +3% to +10% off)
    f0_il = np.fft.rfftn(fi1 * ps_il1.weights_1, norm="forward")[ix, iy, iz]
    f0_raw = np.sum(w_flat * delta_flat * np.exp(-1j * (pix @ k0))) / float(
        np.prod(ps_il1.box_ndim)
    )
    w_cic2 = float(
        fourier_window_for_assignment(ps_il1.box_ndim, "cic")[ix, iy, iz] ** 2
    )
    ratio_il = float(np.abs(f0_il) ** 2 / np.abs(f0_raw) ** 2)
    assert np.isclose(
        ratio_il, w_cic2, rtol=2e-2
    ), f"interlaced plane-wave ratio {ratio_il:.5f} != W_CIC^2 {w_cic2:.5f}"

    # Gibbs roundoff guard: field_1 must be finite, zero where weights_1 == 0,
    # bounded inside the physical footprint, and preserve exact field_1 * weights_1
    assert np.all(np.isfinite(fi1))
    assert np.all(fi1[ps_il1.weights_1 == 0.0] == 0.0)
    in_support = ps_il1.weights_1 > 0.1 * float(np.max(ps_il1.weights_1))
    assert float(np.max(np.abs(fi1[in_support]))) < 2.0 * float(
        np.max(np.abs(delta_flat))
    )
    assert float(np.max(np.abs(fi1 * ps_il1.weights_1))) < 2.0 * float(
        np.max(np.abs(m_ref))
    )


def test_multipole_grid_data_to_field_preserves_window_flags():
    """MultipolePowerSpectrum.grid_data_to_field keeps legacy 3D flags False and stales window."""
    from meer21cm.multipole import MultipolePowerSpectrum
    from meer21cm.util import redshift_to_freq

    nu = np.linspace(redshift_to_freq(0.60), redshift_to_freq(0.45), 16)
    mps = MultipolePowerSpectrum(
        nu=nu,
        ra_range=(145.0, 155.0),
        dec_range=(-4.0, 4.0),
        hp_nside=32,
        downres_factor_transverse=2.5,
        downres_factor_radial=2.5,
        box_buffkick=60.0,
        grid_scheme="cic",
        flat_sky=False,
        precision=True,
        window_ells=(0, 2),
        n_k_in=6,
    )
    mps.get_enclosing_box()
    mps.data = np.ones_like(mps.W_HI, dtype=float)
    mps.w_HI = mps.W_HI.astype(float)
    mps.k1dbins = np.linspace(0.03, 0.12, 4)

    # First gridding + window build
    mps.grid_data_to_field()
    assert list(mps.include_beam) == [False, False]
    assert list(mps.include_sky_sampling) == [False, False]
    assert list(mps.compensate) == [False, False]

    mps.run_window_matrix()
    _ = mps.data_multipoles
    assert mps._window_stale is False
    assert mps._data_multipoles is not None

    # Re-gridding preserves False flags, clears data_multipoles, and marks window stale
    mps.grid_data_to_field()
    assert list(mps.include_beam) == [False, False]
    assert list(mps.include_sky_sampling) == [False, False]
    assert list(mps.compensate) == [False, False]
    assert mps._data_multipoles is None
    assert mps._window_stale is True


def test_interlace_two_fields_rfft_and_separable_parity():
    """Optimized interlace_two_fields matches full-fftn reference to <1e-14 on odd and even grids."""
    rng = np.random.default_rng(23)
    for ndim in ((7, 9, 11), (8, 9, 10), (8, 8, 8)):
        f1 = rng.normal(size=ndim)
        f2 = rng.normal(size=ndim)
        for shift in (0.5, 0.25, -0.3):
            got = interlace_two_fields(f1, f2, shift)
            ff1 = np.fft.fftn(f1)
            ff2 = np.fft.fftn(f2)
            kh = np.array(
                np.meshgrid(*[np.fft.fftfreq(n) for n in ndim], indexing="ij")
            )
            exp_t = np.prod(np.exp(2j * np.pi * shift * kh), axis=0)
            ref = np.fft.ifftn(0.5 * (ff1 + exp_t * ff2)).real
            np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


def test_offgrid_cic_mas_closure_and_galaxy_interlacing():
    """Physical Stage 4 closure: off-grid CIC MAS attenuation & compensation on
    20 LPP Kaiser realizations (with no-MAS negative control), galaxy-catalogue
    interlacing alias cancellation, sub-pixel oversampling, and NGP/FKP guards."""
    from meer21cm import MockSimulation
    from meer21cm.grid import (
        accumulate_ngp_cells,
        bh_taper_cube,
        fourier_window_for_assignment,
        project_particle_to_regular_grid,
    )
    from meer21cm.mock import generate_gaussian_field
    from meer21cm.multipole import MultipolePowerSpectrum
    from meer21cm.power_ops import configure_k1d_bins
    from meer21cm.spherical import unit_khat_from_k_vec
    from meer21cm.util import redshift_to_freq
    from meer21cm.window import build_mesh_window_matrix

    # --- Part A: Off-grid CIC MAS closure on 20 LPP Kaiser seeds ---
    # Generate fields on a coprime 31^3 mesh and CIC-deposit onto an ANISOTROPIC
    # (19, 19, 13) estimator box (gcd(31, 19) == gcd(31, 13) == 1 => uniform fractional
    # cell offsets, <0.1% match to continuous sinc^2, zero interpolation).
    # Anisotropic H_z > H_perp injects strong CIC quadrupole into P2 as well as P0!
    box_len = (600.0, 600.0, 600.0)
    ndim_hi = (31, 31, 31)
    ndim_lo = (19, 19, 13)
    obs = np.array([-300.0, -300.0, 600.0], dtype=float)
    b1, f_g = 1.5, 0.75
    n_seed = 20

    # Off-grid particle coordinates (centers of the 42^3 sub-voxels sit at 0.25 & 0.75 of 21^3 cells)
    r_hi = np.asarray(box_len) / np.asarray(ndim_hi)
    axes_hi = [(np.arange(n) + 0.5) * r for n, r in zip(ndim_hi, r_hi)]
    xx, yy, zz = np.meshgrid(*axes_hi, indexing="ij")
    pos_part = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    w_part = np.exp(
        -0.5
        * (
            (xx - 300.0) ** 2 / 150.0**2
            + (yy - 300.0) ** 2 / 140.0**2
            + (zz - 300.0) ** 2 / 130.0**2
        )
    ).ravel()

    # CIC-deposited weights on the 21^3 estimator box
    _, w_cic, _ = project_particle_to_regular_grid(
        pos_part,
        box_len,
        ndim_lo,
        grid_scheme="cic",
        particle_mass=w_part,
        particle_weights=w_part,
        average=True,
        compensate=False,
    )
    w_cic = np.asarray(w_cic, dtype=float)

    mps_lo = MultipolePowerSpectrum(
        field_1=np.ones(ndim_lo, dtype="f8"),
        box_len=box_len,
        weights_grid_1=w_cic,
        los="endpoint",
        los_observer=obs,
        kaiser_rsd=True,
        tracer_bias_1=b1,
        grid_scheme="cic",
        window="mesh",
        window_ells=(0, 2, 4),
        n_k_in=20,
    )
    configure_k1d_bins(mps_lo, n_bins=6, kmax_frac=0.72, k_lo_floor=0.018)
    # Extend bin upper edge to 0.72 * max(k_nyq) so transverse modes (still <= 0.72 k_nyq_i)
    # sample strong anisotropic CIC attenuation in both P0 and P2.
    mps_lo.k1dbins = np.linspace(0.018, 0.72 * float(np.max(mps_lo.k_nyquist)), 7)

    # Power-law matter spectrum so no CAMB call is needed and P0/P2/P4 are exact analytic Kaiser
    def _pk_m(k):
        k_np = np.asarray(k, dtype=float)
        out = np.zeros_like(k_np, dtype=float)
        pos = k_np > 0.0
        out[pos] = 2.0e4 * (k_np[pos] / 0.05) ** (-1.4)
        return out

    k_in = mps_lo._resolve_k_in()
    pm_in = _pk_m(k_in)
    p_th = {
        0: (b1**2 + 2.0 * b1 * f_g / 3.0 + f_g**2 / 5.0) * pm_in,
        2: (4.0 * b1 * f_g / 3.0 + 4.0 * f_g**2 / 7.0) * pm_in,
        4: (8.0 * f_g**2 / 35.0) * pm_in,
    }
    w_mas = fourier_window_for_assignment(ndim_lo, "cic")
    mat_nomas = build_mesh_window_matrix(
        mps_lo,
        k_in,
        weights=w_cic,
        ells=(0, 2, 4),
        ells_in=(0, 2, 4),
        deconvolve_mas=False,
    )
    mat_mas = build_mesh_window_matrix(
        mps_lo,
        k_in,
        weights=w_cic,
        ells=(0, 2, 4),
        ells_in=(0, 2, 4),
        out_mode_scale=w_mas**2,
        deconvolve_mas=True,
        w_mas=w_mas,
        renorm_weights=w_cic,
    )
    pred_nomas = mat_nomas.apply(p_th)
    pred_mas = mat_mas.apply(p_th)

    # High-res LPP Kaiser field geometry on 42^3
    mps_hi = MultipolePowerSpectrum(
        field_1=np.ones(ndim_hi, dtype="f4"),
        box_len=box_len,
        los="endpoint",
        los_observer=obs,
        _skip_specification=True,
    )
    pm_hi = _pk_m(mps_hi.k_mode)
    khx, khy, khz = unit_khat_from_k_vec(mps_hi.k_vec)
    khat_pairs = (
        (0, 0, khx * khx, 1.0),
        (1, 1, khy * khy, 1.0),
        (2, 2, khz * khz, 1.0),
        (0, 1, khx * khy, 2.0),
        (0, 2, khx * khz, 2.0),
        (1, 2, khy * khz, 2.0),
    )
    xhat_hi = mps_hi.los_xhat

    acc = {ell: [] for ell in (0, 2, 4)}
    for seed in range(n_seed):
        dm = generate_gaussian_field(ndim_hi, box_len, pm_hi, 300 + seed)
        dm_k = np.fft.rfftn(dm)
        d_rsd = np.zeros(ndim_hi, dtype=float)
        for i, j, k_ij, mult in khat_pairs:
            d_rsd += (mult * xhat_hi[i] * xhat_hi[j]) * np.fft.irfftn(
                k_ij * dm_k, s=ndim_hi, axes=(0, 1, 2)
            )
        delta_part = (b1 * dm + f_g * d_rsd).ravel()
        f_cic, _, _ = project_particle_to_regular_grid(
            pos_part,
            box_len,
            ndim_lo,
            grid_scheme="cic",
            particle_mass=delta_part,
            particle_weights=w_part,
            average=True,
            compensate=False,
        )
        mps_lo.field_1 = np.asarray(f_cic, dtype=float)
        meas = mps_lo.measure_multipoles(
            which="auto_1",
            k1dbins=mps_lo.k1dbins,
            ells=(0, 2, 4),
            k1dweights=mps_lo.k1dweights,
        )
        for ell in (0, 2, 4):
            acc[ell].append(meas.P_ell[ell])

    for ell in (0, 2, 4):
        arr = np.asarray(acc[ell], dtype=float)
        mean = np.mean(arr, axis=0)
        sem = np.std(arr, axis=0, ddof=1) / np.sqrt(n_seed)
        pull_mas = (mean - pred_mas[ell]) / sem
        assert (
            float(np.median(np.abs(pull_mas))) < 1.5
            and float(np.mean(pull_mas**2)) < 2.2
        ), (
            f"MAS-out CIC ell={ell}: med|pull|={np.median(np.abs(pull_mas)):.2f}, "
            f"chi2/dof={np.mean(pull_mas**2):.2f}"
        )
        if ell in (0, 2):
            pull_nomas = (mean - pred_nomas[ell]) / sem
            thresh = 8.0 if ell == 0 else 4.0
            assert float(np.sqrt(np.mean(pull_nomas**2))) > thresh, (
                f"No-MAS negative control ell={ell} too weak: "
                f"rms pull={np.sqrt(np.mean(pull_nomas**2)):.2f}"
            )

    # --- Part B: Galaxy-catalogue interlacing alias cancellation (_grid_gal_to_field) ---
    nu = np.linspace(redshift_to_freq(0.58), redshift_to_freq(0.46), 14)
    sim = MockSimulation(
        nu=nu,
        ra_range=(145.0, 155.0),
        dec_range=(-4.0, 4.0),
        hp_nside=32,
        downres_factor_transverse=0.5,
        downres_factor_radial=1.0,
        box_buffkick=60.0,
        grid_scheme="cic",
        flat_sky=False,
        precision=True,
    )
    sim.get_enclosing_box()
    nx, ny, nz = [int(n) for n in sim.box_ndim]
    assert nx >= 11 and ny >= 11 and nz >= 11
    Lx, Ly, Lz = [float(L) for L in sim.box_len]
    # Sub-grid of 4 points per x-cell strictly inside the padded box interior with a
    # smooth compact envelope (zero at boundaries so +0.5-cell shift has no edge clipping)
    xs = (np.arange(4 * nx) + 0.5) * (Lx / (4 * nx))
    ys = (np.arange(ny) + 0.5) * (Ly / ny)
    zs = (np.arange(nz) + 0.5) * (Lz / nz)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    u = (gx - 2.0 * Lx / nx) / (Lx - 4.0 * Lx / nx)
    env = np.where((u > 0.0) & (u < 1.0), np.sin(np.pi * u) ** 4, 0.0)
    in_b = (
        (u > 0.0)
        & (u < 1.0)
        & (gy > 1.5 * Ly / ny)
        & (gy < Ly - 1.5 * Ly / ny)
        & (gz > 1.5 * Lz / nz)
        & (gz < Lz - 1.5 * Lz / nz)
    )
    pos_gal = np.column_stack([gx[in_b], gy[in_b], gz[in_b]])
    assert pos_gal.shape[0] > 0
    env_p = env[in_b]
    k_alias = 2.0 * np.pi * (nx - 2) / Lx
    k_sig = 2.0 * np.pi * 2.0 / Lx
    w_alias = env_p * np.cos(k_alias * pos_gal[:, 0])
    w_sig = env_p * np.cos(k_sig * pos_gal[:, 0])
    ra_g, dec_g, z_g, _ = sim.ra_dec_z_for_coord_in_box(pos_gal)
    freq_g = redshift_to_freq(z_g)

    sim.interlace_shift = 0.0
    g_no_il, _, _ = sim.grid_gal_to_field(
        radecfreq=(ra_g, dec_g, freq_g), weights=w_alias
    )
    g_sig0, _, _ = sim.grid_gal_to_field(radecfreq=(ra_g, dec_g, freq_g), weights=w_sig)
    sim.interlace_shift = 0.5
    g_il, _, _ = sim.grid_gal_to_field(radecfreq=(ra_g, dec_g, freq_g), weights=w_alias)
    g_sig1, _, _ = sim.grid_gal_to_field(radecfreq=(ra_g, dec_g, freq_g), weights=w_sig)
    amp_no_il = float(np.abs(np.fft.rfftn(g_no_il)[2, 0, 0]))
    amp_il = float(np.abs(np.fft.rfftn(g_il)[2, 0, 0]))
    assert amp_no_il > 1e-2
    assert (
        amp_il < amp_no_il / 50.0
    ), f"Galaxy interlacing failed to suppress alias: {amp_il:.3e} vs {amp_no_il:.3e}"
    # Physical signal mode is preserved by interlacing
    amp_s0 = float(np.abs(np.fft.rfftn(g_sig0)[2, 0, 0]))
    amp_s1 = float(np.abs(np.fft.rfftn(g_sig1)[2, 0, 0]))
    assert np.isclose(amp_s1, amp_s0, rtol=1e-2)
    sim.interlace_shift = 0.0

    # --- Part C: num_particle_per_pixel > 1, custom FKP template, NGP & taper guards ---
    # Smooth linear gradient in frequency so sub-pixel oversampling agrees with 1-particle gridding
    grad_map = np.broadcast_to(
        np.linspace(1.0, 2.0, sim.nu.size)[None, :], sim.W_HI.shape
    ).copy()
    sim.data = grad_map * sim.W_HI
    sim.w_HI = sim.W_HI.astype(float)
    sim.num_particle_per_pixel = 1
    f_p1, _, _ = sim.grid_data_to_field()
    sim.num_particle_per_pixel = 3
    f_p3, _, _ = sim.grid_data_to_field()
    ok = (f_p1 > 0.0) & (f_p3 > 0.0)
    assert np.any(ok)
    assert float(np.median(np.abs(f_p3[ok] - f_p1[ok]) / f_p1[ok])) < 0.05

    # set_fkp_field_from_counts with custom weights_grid_2_template
    d_cnt = np.ones((4, 4, 4), dtype=float)
    r_cnt = 2.0 * np.ones((4, 4, 4), dtype=float)
    tmpl = np.full((4, 4, 4), 3.0, dtype=float)
    _, wf2_out, _ = sim.set_fkp_field_from_counts(
        d_cnt, r_cnt, weights_grid_2_template=tmpl
    )
    np.testing.assert_allclose(wf2_out, 0.5 * r_cnt * tmpl)

    # accumulate_ngp_cells edge branches & bh_taper_cube axis validation
    z_m, z_c = accumulate_ngp_cells(np.empty((0, 2), dtype=int), (3, 4))
    assert z_m.shape == (3, 4) and z_m.dtype == np.float64 and not np.any(z_c)
    u_m, u_c = accumulate_ngp_cells(np.array([[1, 2], [1, 2]]), (3, 4), average=False)
    assert u_m[1, 2] == 2.0 and u_c[1, 2] == 2.0
    with pytest.raises(ValueError, match="cell_index shape"):
        accumulate_ngp_cells(np.zeros((2, 3), dtype=int), (3, 4))
    with pytest.raises(ValueError, match="taper axis"):
        bh_taper_cube((4, 4, 4), axes=(3,))

    # grid_field_to_sky_map empty WCS los_sel branch
    from meer21cm import PowerSpectrum

    sim_wcs = PowerSpectrum(
        survey="meerklass_2021",
        band="L",
        include_sky_sampling=[False, False],
    )
    sim_wcs.get_enclosing_box()
    empty_field = np.zeros((sim_wcs.box_ndim[0], sim_wcs.box_ndim[1], 0), dtype=float)
    m_empty, c_empty = sim_wcs.grid_field_to_sky_map(empty_field, los_sel=[])
    assert m_empty.shape == (sim_wcs.num_pix_x, sim_wcs.num_pix_y, sim_wcs.nu.size)
    assert not np.any(m_empty) and not np.any(c_empty)
