from meer21cm.telescope import *
import numpy as np
from astropy import constants, units
from astropy.cosmology import Planck18
from meer21cm.util import f_21
from meer21cm import Specification
from astropy.wcs.utils import proj_plane_pixel_area
import pytest


def test_cos_beam():
    # input fhmw/2 should give 0.5
    sigma = 0.5
    fwhm = 2 * np.sqrt(2 * np.log(2)) * sigma

    assert np.abs(cos_beam(sigma)(fwhm / 2) - 0.5) < 1e-3


def test_beam(test_wproj):
    sp = Specification(
        survey="meerklass_2021",
        band="L",
    )
    beam_image = kat_beam(
        sp.nu,
        sp.wproj,
        sp.num_pix_x,
        sp.num_pix_y,
    )
    sigma_beam_ch = np.sqrt(beam_image.sum(axis=(0, 1)) / 2 / np.pi) * 0.3
    pars = np.polyfit(sp.nu / 1e6, sigma_beam_ch, 2)
    assert np.abs(pars[0] / pars[1]) < 1e-3
    assert np.abs(pars[0] / pars[2]) < 1e-3
    assert pars[1] < 0


def test_weighted_convolution(test_wproj, test_W):
    xdim, ydim, _ = test_W.shape
    test_image = np.random.normal(size=test_W.shape)
    test_image *= test_W
    beam_func = gaussian_beam(0.00000000001)
    beam_image = isotropic_beam_profile(xdim, ydim, test_wproj, beam_func)
    beam_cube = np.zeros_like(test_W)
    beam_cube += beam_image[:, :, None]
    conv_map, conv_mask = weighted_convolution(test_image, beam_cube, test_W)
    conv_map *= test_W
    conv_mask *= test_W
    assert np.allclose(conv_map, test_image)
    assert np.allclose(test_W, conv_mask)


def test_gaussian_beam():
    gaussian_func = gaussian_beam(1)
    x = np.linspace(-100, 100, 1001)
    assert np.allclose(gaussian_func(x), np.exp(-(x**2) / 2))


def test_isotropic_beam_profile(test_wproj, test_W):
    xdim, ydim, _ = test_W.shape
    beam_func = gaussian_beam(0.5)
    beam_image = isotropic_beam_profile(xdim, ydim, test_wproj, beam_func)
    assert np.max(beam_image) == 1.0
    pix_resol = np.sqrt(proj_plane_pixel_area(test_wproj))
    beam_pix = np.exp(-(pix_resol**2) / 2 / 0.5**2)
    assert np.abs(beam_image[xdim // 2, ydim // 2 - 1] - beam_pix) < 0.01
    assert np.abs(beam_image[xdim // 2, ydim // 2 + 1] - beam_pix) < 0.01
    assert np.abs(beam_image[xdim // 2 - 1, ydim // 2] - beam_pix) < 0.01
    assert np.abs(beam_image[xdim // 2 + 1, ydim // 2] - beam_pix) < 0.01


def test_dish_beam_sigma():
    nu = 1e9  # Hz
    dish_size = 10  # m
    beam_sigma = dish_beam_sigma(dish_size, nu)
    fwhm = (
        (constants.c / (nu * units.Hz * dish_size * units.m)).to("").value * 180 / np.pi
    )
    assert np.allclose(beam_sigma * 2 * np.sqrt(2 * np.log(2)), fwhm)


def test_cmb_temperature():
    zarr = np.linspace(0, 2, 101)
    nuarr = f_21 / (1 + zarr)
    temp1 = Planck18.Tcmb(zarr).value
    temp2 = cmb_temperature(nuarr)
    assert np.allclose(temp1, temp2)


def test_receiver_temperature_meerkat():
    nu = 0.75 * 1e9
    assert receiver_temperature_meerkat(nu) == 7.5
    nu = 0.85 * 1e9
    assert receiver_temperature_meerkat(nu) == 7.6


def test_galaxy_temperature():
    nu = np.linspace(0.5, 1, 11) * 1e9
    tgal = galaxy_temperature(nu, tgal_408MHz=0)
    assert np.allclose(tgal, np.zeros_like(tgal))
    tgal = galaxy_temperature(nu, sp_indx=-1)
    assert np.allclose(tgal, 25 * (408 * 1e6 / nu))


def test_healpix_beam_window():
    with pytest.raises(ValueError, match="theta_grid must start at 0."):
        isotropic_beam_window(
            gaussian_beam(1), 1, 100, theta_grid=np.linspace(1, 100, 100)
        )
    with pytest.raises(ValueError, match="nside_out must be no greater than hp_nside."):
        weighted_smoothing_healpix(None, None, None, 128, None, nside_out=256)
    with pytest.raises(
        ValueError,
        match=r"hp_nside=.* must be divisible by nside_out=.* \(standard HEALPix downgrade\).",
    ):
        weighted_smoothing_healpix(None, None, None, 128, None, nside_out=60)
    with pytest.raises(
        ValueError,
        match=r"data_pix and weights_pix must be 2D arrays of shape \(n_pix, n_ch\); got .* and .*.",
    ):
        weighted_smoothing_healpix(
            [0, 1],
            [0, 1],
            None,
            128,
            [0, 1],
        )
    with pytest.raises(ValueError, match=r"data/weights shape mismatch: .* vs .*."):
        weighted_smoothing_healpix(
            [[0, 1]],
            [[0, 1, 2]],
            None,
            128,
            [0, 1],
        )
    with pytest.raises(
        ValueError, match=r"pixel_id length .* does not match n_pix=.*."
    ):
        weighted_smoothing_healpix(
            [[0, 1]],
            [[0, 1]],
            None,
            128,
            [0, 1, 2],
        )
    with pytest.raises(
        ValueError,
        match="pixel_id_out is required when nside_out is less than hp_nside.",
    ):
        weighted_smoothing_healpix(
            [[0], [1]], [[0], [1]], None, 128, [0, 1], nside_out=64
        )
    with pytest.raises(ValueError, match="beam_window_ch must be 1D or 2D."):
        weighted_smoothing_healpix(
            [[0], [1]],
            [[0], [1]],
            np.ones((1, 1, 1)),
            128,
            [0, 1],
            nside_out=64,
            pixel_id_out=[0, 1],
        )
    with pytest.raises(
        ValueError, match=r"beam_window_ch first axis must equal n_ch=.*; got .*."
    ):
        weighted_smoothing_healpix(
            [[0], [1]],
            [[0], [1]],
            np.ones((2, 100)),
            128,
            [0, 1],
            nside_out=64,
            pixel_id_out=[0, 1],
        )


def test_even_grid_wcs_beam_centering_and_weighted_convolution():
    """Issue #213: even WCS grids preserve point-source peak with zero 1-pixel shift."""
    from meer21cm.util import create_wcs

    for nx, ny in [(12, 10), (11, 9)]:
        wproj = create_wcs(150.0, -2.5, [nx, ny], 0.5)
        beam = isotropic_beam_profile(nx, ny, wproj, gaussian_beam(0.8))
        peak = np.unravel_index(np.argmax(beam), beam.shape)
        assert peak == ((nx - 1) // 2, (ny - 1) // 2)

        sig = np.zeros((nx, ny, 2))
        sig[nx // 2, ny // 2, :] = 1.0
        kern = np.repeat(beam[:, :, None], 2, axis=2)
        kern_orig = kern.copy()
        w = np.ones_like(sig)
        out, out_w = weighted_convolution(sig, kern, w)
        assert np.unravel_index(np.argmax(out[:, :, 0]), (nx, ny)) == (
            nx // 2,
            ny // 2,
        )
        np.testing.assert_array_equal(kern, kern_orig)
        assert out_w is not None

        out_nw, none_w = weighted_convolution(sig, kern, w, return_weights=False)
        assert none_w is None
        np.testing.assert_allclose(out_nw, out, rtol=1e-13, atol=1e-15)

        # Non-default los_axis preserves shape and values
        out_ax0, w_ax0 = weighted_convolution(
            np.moveaxis(sig, -1, 0),
            np.moveaxis(kern, -1, 0),
            np.moveaxis(w, -1, 0),
            los_axis=0,
        )
        np.testing.assert_allclose(
            np.moveaxis(out_ax0, 0, -1), out, rtol=1e-13, atol=1e-15
        )
        np.testing.assert_allclose(
            np.moveaxis(w_ax0, 0, -1), out_w, rtol=1e-13, atol=1e-15
        )


def test_prepare_beam_fft_matches_weighted_convolution():
    """Precomputed beam_fft dict reproduces weighted_convolution to machine precision."""
    from meer21cm.telescope import prepare_beam_fft
    from meer21cm.util import create_wcs

    rng = np.random.default_rng(11)
    nx, ny, nch = 12, 10, 4
    wproj = create_wcs(150.0, -2.5, [nx, ny], 0.5)
    beam = np.stack(
        [
            isotropic_beam_profile(nx, ny, wproj, gaussian_beam(0.6 + 0.1 * i))
            for i in range(nch)
        ],
        axis=-1,
    )
    sig = rng.normal(size=(nx, ny, nch))
    w = (rng.uniform(size=(nx, ny, nch)) > 0.15).astype(float)

    ref_s, ref_w = weighted_convolution(sig, beam, w)
    bfft = prepare_beam_fft(beam, w)
    fft_s, fft_w = weighted_convolution(sig, None, None, beam_fft=bfft)
    np.testing.assert_allclose(fft_s, ref_s, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(fft_w, ref_w, rtol=1e-12, atol=1e-13)

    fft_s2, none_w = weighted_convolution(
        sig, None, None, return_weights=False, beam_fft=bfft
    )
    assert none_w is None
    np.testing.assert_allclose(fft_s2, ref_s, rtol=1e-12, atol=1e-13)
