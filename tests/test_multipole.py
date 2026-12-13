"""Unit tests for MultipolePowerSpectrum and mesh k_in / column APIs."""

import logging
from unittest.mock import patch

import numpy as np
import pytest

from meer21cm.estimator import FieldPowerSpectrum
from meer21cm.grid import fourier_window_for_assignment
from meer21cm.multipole import MultipolePowerSpectrum
from meer21cm.window import (
    accumulate_mesh_window_matrices,
    build_mesh_window_mas_out,
    build_mesh_window_matrix,
    propose_mesh_k_in,
    tapered_theory_beam_kernels,
)


ELLS = (0, 2, 4)
BOX_LEN = (80.0, 80.0, 80.0)
BOX_NDIM = (16, 16, 16)
_FAR_OBS = np.array([0.0, 0.0, 1.0e5], dtype=float)


def _configure_bins(obj, k_hi=0.22):
    k_nyq = np.asarray(obj.k_nyquist, dtype=float)
    from meer21cm.util import get_nd_slicer

    slicer = get_nd_slicer()
    w = np.ones_like(obj.k_mode, dtype=float)
    for i in range(3):
        w = w * (np.abs(obj.k_vec[i])[slicer[i]] <= 0.5 * k_nyq[i])
    w[0, 0, 0] = 0.0
    obj.k1dweights = w
    obj.k1dbins = np.linspace(0.08, k_hi, 6)
    return obj


def _make_mps(**kwargs):
    defaults = dict(
        field_1=np.ones(BOX_NDIM, dtype="f8"),
        box_len=BOX_LEN,
        los="endpoint",
        los_observer=_FAR_OBS,
        kaiser_rsd=False,
        tracer_bias_1=1.0,
        window="mesh",
        include_beam=[False, False],
        n_k_in=24,
    )
    defaults.update(kwargs)
    mps = MultipolePowerSpectrum(**defaults)
    return _configure_bins(mps)


def test_constructor_defaults():
    mps = MultipolePowerSpectrum(
        field_1=np.ones((8, 8, 8)),
        box_len=(40.0, 40.0, 40.0),
    )
    assert mps.los == "endpoint"
    assert list(mps.include_beam) == [False, False]
    assert list(mps.include_sky_sampling) == [False, False]
    assert list(mps.compensate) == [False, False]
    assert mps.window_kind == "mesh"


def test_window_matrix_warns_before_run(caplog):
    mps = _make_mps()
    with caplog.at_level(logging.WARNING, logger="meer21cm.multipole"):
        got = mps.window_matrix
    assert got is None
    assert "run_window_matrix" in caplog.text
    assert mps._window_matrix_obj is None


def test_bias_update_does_not_rebuild_window():
    mps = _make_mps()
    mps.run_window_matrix()
    w0 = mps._window_matrix_obj
    assert w0 is not None
    p0 = mps.model_multipoles["P_ell"][0].copy()
    checksum = float(np.sum(w0.matrix))
    mps.tracer_bias_1 = 1.7
    p1 = mps.model_multipoles["P_ell"][0]
    assert mps._window_matrix_obj is w0
    assert float(np.sum(w0.matrix)) == pytest.approx(checksum)
    assert not np.allclose(p0, p1)
    # P0 scales as b^2 for no-RSD isotropic theory
    assert np.nanmedian(p1 / np.where(p0 == 0, np.nan, p0)) == pytest.approx(
        1.7**2, rel=0.15
    )


def test_beam_setting_marks_window_stale(caplog):
    mps = _make_mps()
    mps.run_window_matrix()
    assert mps._window_stale is False
    mps.beam_n_mu = 8
    assert mps._window_stale is True
    with caplog.at_level(logging.WARNING, logger="meer21cm.multipole"):
        _ = mps.model_multipoles
    assert "stale" in caplog.text.lower()
    assert mps._window_matrix_obj is not None


def test_column_accumulate_matches_serial():
    mps = _make_mps()
    serial = mps._fill_window_columns()
    n = serial.matrix.shape[1]
    mid = n // 2
    a = mps._fill_window_columns(columns=list(range(0, mid)))
    b = mps._fill_window_columns(columns=list(range(mid, n)))
    got = accumulate_mesh_window_matrices([a, b])
    assert np.allclose(got.matrix, serial.matrix, rtol=1e-10, atol=1e-12)


def test_propose_mesh_k_in_spans_grid():
    mps = _make_mps()
    k_in = propose_mesh_k_in(mps, n=24)
    k_max = float(np.max(mps.k_mode))
    assert k_in[-1] >= k_max


def test_truncated_k_in_warns():
    weights = np.ones(BOX_NDIM, dtype=float)
    fps = FieldPowerSpectrum(
        np.ones(BOX_NDIM),
        BOX_LEN,
        weights_1=weights,
        los="endpoint",
        los_observer=_FAR_OBS,
        _skip_specification=True,
    )
    fps.k1dbins = np.linspace(0.08, 0.2, 5)
    fps.k1dweights = np.ones_like(fps.k_mode)
    k_in = np.geomspace(0.05, 0.12, 10)
    with pytest.warns(UserWarning, match="does not span"):
        build_mesh_window_matrix(fps, k_in, weights=weights, ells=(0, 2))


def test_from_power_spectrum_copies_lightcone_state():
    mps = _make_mps()
    mps._pix_coor_in_cartesian = np.ones((12, 3), dtype=float)
    mps.has_resol = True
    mps.sigma_beam_ch = 0.4
    got = MultipolePowerSpectrum.from_power_spectrum(
        mps, window="mesh", kaiser_rsd=False
    )
    assert np.allclose(got._pix_coor_in_cartesian, mps._pix_coor_in_cartesian)
    assert got.has_resol is True
    assert float(np.mean(got.sigma_beam_ch)) == pytest.approx(0.4)
    assert got.kaiser_rsd is False


def test_from_power_spectrum_forwards_cosmology_and_model_params():
    """from_power_spectrum preserves omega_hi, cosmologies, FoG, cross_coeff, sigma_z."""
    from meer21cm.cosmology import get_cosmo_dict

    custom_cosmo = get_cosmo_dict("Planck18")
    custom_cosmo["As"] = 2.35e-9
    custom_cosmo["omega_cold"] = 0.28
    mps = _make_mps(
        omega_hi=8.5e-4,
        mean_amp_1="average_hi_temp",
        true_cosmology=custom_cosmo,
        fog_profile="gaussian",
        sigma_v_1=250.0,
        sigma_z_1=0.01,
        cross_coeff=0.85,
        nu=np.linspace(700e6, 780e6, 8),
    )
    got = MultipolePowerSpectrum.from_power_spectrum(mps, window="mesh")
    assert float(got.omega_hi_z_mean) == pytest.approx(8.5e-4)
    assert got.mean_amp_value(1) == pytest.approx(mps.mean_amp_value(1))
    assert got.true_cosmology["As"] == pytest.approx(2.35e-9)
    assert got.true_cosmology["omega_cold"] == pytest.approx(0.28)
    assert got.fog_profile == "gaussian"
    assert float(got.sigma_v_1) == pytest.approx(250.0)
    assert float(got.sigma_z_1) == pytest.approx(0.01)
    assert float(got.cross_coeff) == pytest.approx(0.85)
    # Copy must not alias the source cosmology dict
    got.true_cosmology["As"] = 1.9e-9
    assert mps.true_cosmology["As"] == pytest.approx(2.35e-9)


def test_far_observer_mesh_monopole_matches_get_1d_power():
    mps = _make_mps(kaiser_rsd=False, tracer_bias_1=1.2)
    mps.run_window_matrix()
    model = mps.model_multipoles
    p3d = mps.power_kmu("auto_1", include_mean_amp=True)
    p0_1d, _, _ = mps.get_1d_power(
        p3d, k1dbins=mps.k1dbins, multipole_ell=0, k1dweights=mps.k1dweights
    )
    p0_w = np.asarray(model["P_ell"][0], dtype=float)
    rel = np.abs(p0_w / np.where(np.abs(p0_1d) > 0, p0_1d, np.nan) - 1.0)
    assert np.nanmedian(rel) < 0.15


def _cic_blob(shape):
    """Compact CIC-like mass (linear tent around the box centre)."""
    nx, ny, nz = (int(s) for s in shape)
    x = np.arange(nx) - (nx - 1) / 2.0
    y = np.arange(ny) - (ny - 1) / 2.0
    z = np.arange(nz) - (nz - 1) / 2.0
    wx = np.clip(1.0 - np.abs(x) / max(nx / 4.0, 1.0), 0.0, 1.0)
    wy = np.clip(1.0 - np.abs(y) / max(ny / 3.0, 1.0), 0.0, 1.0)
    wz = np.clip(1.0 - np.abs(z) / max(nz / 3.0, 1.0), 0.0, 1.0)
    return (wx[:, None, None] * wy[None, :, None] * wz[None, None, :]).astype(float)


def _paint_ngp_cic(shape, positions):
    """NGP and periodic CIC of the same off-grid particle positions (grid units)."""
    nx, ny, nz = (int(s) for s in shape)
    ngp = np.zeros((nx, ny, nz), dtype=float)
    cic = np.zeros((nx, ny, nz), dtype=float)
    dims = np.array([nx, ny, nz], dtype=int)
    for p in positions:
        p = np.asarray(p, dtype=float)
        nijk = np.mod(np.rint(p).astype(int), dims)
        ngp[nijk[0], nijk[1], nijk[2]] += 1.0
        i0 = np.floor(p).astype(int)
        f = p - np.floor(p)
        for dx in (0, 1):
            wx = (1.0 - f[0]) if dx == 0 else f[0]
            ix = (i0[0] + dx) % nx
            for dy in (0, 1):
                wy = (1.0 - f[1]) if dy == 0 else f[1]
                iy = (i0[1] + dy) % ny
                for dz in (0, 1):
                    wz = (1.0 - f[2]) if dz == 0 else f[2]
                    iz = (i0[2] + dz) % nz
                    cic[ix, iy, iz] += wx * wy * wz
    return ngp, cic


def _half_cell_positions(shape, axis):
    """Off-grid particles filling the central half of the box (CIC ≠ NGP)."""
    nx, ny, nz = (int(s) for s in shape)
    pos = []
    ranges = []
    for n in (nx, ny, nz):
        lo = max(1, n // 4)
        hi = max(lo + 1, (3 * n) // 4)
        ranges.append(range(lo, hi))
    for i in ranges[0]:
        for j in ranges[1]:
            for k in ranges[2]:
                pos.append((i + 0.5, j + 0.5, k + 0.5))
    return pos


def _bh_cube(shape, axis):
    from scipy.signal.windows import blackmanharris

    t = np.ones(shape, dtype=float)
    w = np.asarray(blackmanharris(int(shape[axis])), dtype=float)
    slicer = [None, None, None]
    slicer[int(axis)] = slice(None)
    return t * w[tuple(slicer)]


def _falling_p0(k_in):
    k = np.asarray(k_in, dtype=float)
    return 1.0 / (1.0 + (k / 0.08) ** 2)


def _taper_operator_p0(box_ndim, box_len, axis, *, apply_taper=True):
    """Inner-mode (T×CIC, MAS in mode_scale) vs MAS-out × (T×NGP)."""
    ngp, cic = _paint_ngp_cic(box_ndim, _half_cell_positions(box_ndim, axis))
    if apply_taper:
        taper = _bh_cube(box_ndim, axis)
        w_cic = cic * taper
        w_ngp = ngp * taper
    else:
        w_cic = cic
        w_ngp = ngp
    fps = FieldPowerSpectrum(
        np.ones(box_ndim, dtype="f8"),
        box_len,
        weights_1=w_cic,
        los="endpoint",
        los_observer=_FAR_OBS,
        _skip_specification=True,
    )
    fps.grid_scheme = "cic"
    fps = _configure_bins(fps, k_hi=0.22)
    k_in = propose_mesh_k_in(fps, n=16)
    w_mas2 = fourier_window_for_assignment(fps.box_ndim, "cic") ** 2
    inner = build_mesh_window_matrix(
        fps, k_in, weights=w_cic, ells=(0,), mode_scale=w_mas2, renorm_weights=w_cic
    )
    wrong = build_mesh_window_mas_out(
        fps,
        k_in,
        renorm_weights=w_cic,
        ells=(0,),
        raw_comb=w_ngp,
        beam_at_theory_mode=False,
    )
    p0 = _falling_p0(inner.k_in)
    p_in = np.asarray(inner.apply({0: p0})[0], dtype=float)
    p_w = np.asarray(wrong.apply({0: p0})[0], dtype=float)
    k = np.asarray(inner.k_out, dtype=float)
    return k, p_in, p_w


def _p0_median_rel(p_a, p_b):
    ratio = np.asarray(p_a, float) / np.where(
        np.abs(p_b) > 0, np.asarray(p_b, float), np.nan
    )
    return float(np.nanmedian(np.abs(ratio - 1.0)))


def test_post_deposit_taper_operators_disagree_on_short_axis():
    """BH on Nx=8 varies on the CIC scale: inner-mode ≠ MAS-out × (T×NGP)."""
    k, p_in, p_w = _taper_operator_p0((8, 16, 16), (40.0, 80.0, 80.0), axis=0)
    med = _p0_median_rel(p_in, p_w)
    k_peak_in = float(k[int(np.nanargmax(k * p_in))])
    k_peak_w = float(k[int(np.nanargmax(k * p_w))])
    assert med >= 0.20 or not np.isclose(k_peak_in, k_peak_w, rtol=0.05, atol=0.005), (
        f"operators agree on short axis (median |ratio−1|={med:.3f}, "
        f"kP0 peak {k_peak_in:.4f} vs {k_peak_w:.4f})"
    )


def test_inner_mode_taper_matches_estimator_weights():
    """MPS inner-mode P0 matches build_mesh_window_matrix on the same T×CIC."""
    box_ndim = (8, 16, 16)
    box_len = (40.0, 80.0, 80.0)
    blob = _cic_blob(box_ndim)
    for axes in ((0,), (0, 1, 2)):
        mps = MultipolePowerSpectrum(
            field_1=np.ones(box_ndim, dtype="f8"),
            box_len=box_len,
            weights_grid_1=blob.copy(),
            los="endpoint",
            los_observer=_FAR_OBS,
            kaiser_rsd=False,
            tracer_bias_1=1.0,
            window="mesh",
            window_ells=(0,),
            window_taper_axes=axes,
            grid_scheme="cic",
            include_beam=[False, False],
            n_k_in=16,
        )
        mps.weights_1 = blob.copy()
        mps.apply_taper_to_field(1, axis=list(axes))
        mps = _configure_bins(mps, k_hi=0.22)
        mps.run_window_matrix()
        p_mps = np.asarray(mps.model_multipoles["P_ell"][0], dtype=float)
        w = np.asarray(mps.weights_1, dtype=float)
        w_mas2 = fourier_window_for_assignment(mps.box_ndim, "cic") ** 2
        k_in = mps._resolve_k_in()
        mat = build_mesh_window_matrix(
            mps, k_in, weights=w, ells=(0,), mode_scale=w_mas2, renorm_weights=w
        )
        theory0 = mps.get_theory_multipoles_kmu(mat.k_in, ells=(0,), nmu=16)["P_ell"][0]
        p_ref = np.asarray(mat.apply({0: theory0})[0], dtype=float)
        nmodes = np.asarray(mat.nmodes, dtype=float)
        good = nmodes > 4
        rel = np.abs(p_mps / np.where(np.abs(p_ref) > 0, p_ref, np.nan) - 1.0)
        assert (
            np.nanmedian(rel[good]) < 0.05
        ), f"axes={axes} median rel={np.nanmedian(rel[good]):.4f}"


def test_post_deposit_taper_operators_closer_on_long_axis():
    """Slow T (Nz=64 BH on z): extra MAS-out×T error vs inner-mode is small.

    Untilted NGP vs CIC already differs; the *additional* error from
    multiplying T is the commutation term.  On Nx=8 that extra is large;
    on Nz=64 T is slow vs CIC and the extra is much smaller.  Documents
    the slow-T limit (why z-taper looked fine); not a pass/fail on 07.
    """
    _, sT_in, sT_w = _taper_operator_p0((8, 16, 16), (40.0, 80.0, 80.0), 0)
    _, s0_in, s0_w = _taper_operator_p0(
        (8, 16, 16), (40.0, 80.0, 80.0), 0, apply_taper=False
    )
    _, lT_in, lT_w = _taper_operator_p0((16, 16, 64), (80.0, 80.0, 320.0), 2)
    _, l0_in, l0_w = _taper_operator_p0(
        (16, 16, 64), (80.0, 80.0, 320.0), 2, apply_taper=False
    )
    extra_short = _p0_median_rel(sT_in, sT_w) - _p0_median_rel(s0_in, s0_w)
    extra_long = _p0_median_rel(lT_in, lT_w) - _p0_median_rel(l0_in, l0_w)
    assert extra_long < 0.5 * extra_short, (
        f"long-axis extra |ratio−1| from T={extra_long:.3f} not << "
        f"short-axis {extra_short:.3f} (slow-T limit)"
    )


def test_model_power_3d_bins_match_window_apply():
    """Bin of ``accumulate_mesh_window_cubes`` matches ``W @ P0`` (same weights)."""
    mps = _make_mps(n_k_in=16)
    mat = mps.run_window_matrix()
    p_w = mps.model_multipoles
    mps.run_model_power_3d()
    p_c = mps._bin_model_power_3d()
    nmodes = np.asarray(mat.nmodes, dtype=float)
    good = nmodes > 4
    scale = float(np.nanmax(np.abs(p_w["P_ell"][0])))
    for ell in ELLS:
        a = np.asarray(p_w["P_ell"][ell], dtype=float)
        b = np.asarray(p_c["P_ell"][ell], dtype=float)
        assert np.allclose(
            a[good], b[good], rtol=1e-10, atol=1e-10 * max(scale, 1.0)
        ), f"ell={ell}"


def test_taper_plus_beam_uses_cic_then_t_kernels():
    """Taper + ``sigma_beam_ch``: CIC-then-T (oms=1, ``W_MAS^2`` on theory), not T×NGP."""
    box_ndim = (8, 8, 8)
    box_len = (40.0, 40.0, 40.0)
    rng = np.random.default_rng(1)
    pix = rng.uniform(0.0, 40.0, size=(24, 3))
    mps = MultipolePowerSpectrum(
        field_1=np.ones(box_ndim, dtype="f8"),
        box_len=box_len,
        los="endpoint",
        los_observer=_FAR_OBS,
        kaiser_rsd=False,
        tracer_bias_1=1.0,
        window="mesh",
        window_ells=(0, 2),
        window_taper_axes=(2,),
        grid_scheme="cic",
        include_beam=[False, False],
        n_k_in=8,
        beam_at_theory_mode=True,
        beam_n_mu=4,
        beam_diag_as_ratio=False,
        nu=np.linspace(900.0e6, 1050.0e6, 8),
        sigma_beam_ch=0.4,
    )
    mps._pix_coor_in_cartesian = np.asarray(pix, dtype=float)
    mps.box_origin = np.zeros(3, dtype=float)
    mps.weights_1 = np.ones(box_ndim, dtype=float)
    mps.apply_taper_to_field(1, axis=[2])
    mps = _configure_bins(mps, k_hi=0.22)
    assert mps._use_tapered_beam()
    assert not mps._use_mas_out()
    n_cell = int(pix.shape[0])
    with patch(
        "meer21cm.multipole_ops.beam_edge_cell_mass",
        return_value=np.ones(n_cell),
    ):
        kw = mps._mesh_operator_kwargs()
        kw_ngp = tapered_theory_beam_kernels(
            mps,
            mps._resolve_k_in(),
            renorm_weights=mps.weights_1,
            mas="ngp",
            taper_axes=(2,),
            ells=(0, 2),
            n_mu=4,
            n_phi=1,
            beam_diag_as_ratio=False,
        )
    oms = np.asarray(kw["out_mode_scale"], dtype=float)
    assert np.allclose(oms, 1.0)
    w_mas2 = fourier_window_for_assignment(mps.box_ndim, "cic") ** 2
    ms = np.asarray(kw["mode_scale"], dtype=float)
    ms_ngp = np.asarray(kw_ngp["mode_scale"], dtype=float)
    assert np.allclose(ms, ms_ngp * w_mas2)
    oms_ngp = np.asarray(kw_ngp["out_mode_scale"], dtype=float)
    assert np.allclose(oms_ngp, w_mas2)
    assert not np.allclose(oms_ngp, 1.0)


def test_multipole_smooth_window_wires_k1dweights_and_w_zero():
    """MultipolePowerSpectrum(window='smooth') matches predict_windowed_multipoles."""
    from meer21cm.multipole import SmoothWindowEstimator, predict_windowed_multipoles
    from meer21cm.util import get_nd_slicer

    ndim = (16, 16, 16)
    blen = (200.0, 200.0, 200.0)
    xs = [np.linspace(-1.0, 1.0, n) for n in ndim]
    xx, yy, zz = np.meshgrid(*xs, indexing="ij")
    w_sel = np.exp(-1.2 * (xx**2 + 0.6 * yy**2 + 0.4 * zz**2))

    mps = MultipolePowerSpectrum(
        field_1=np.ones(ndim, dtype="f8"),
        box_len=blen,
        weights_grid_1=w_sel,
        los="endpoint",
        los_observer=_FAR_OBS,
        kaiser_rsd=True,
        tracer_bias_1=1.5,
        window="smooth",
        window_ells=ELLS,
        n_k_in=40,
    )
    mps.k1dbins = np.linspace(0.05, 0.18, 6)
    slicer = get_nd_slicer()
    kw = (
        (np.abs(mps.k_vec[0]) <= 0.35 * mps.k_nyquist[0])[slicer[0]]
        * (np.abs(mps.k_vec[1]) <= 0.35 * mps.k_nyquist[1])[slicer[1]]
        * (np.abs(mps.k_vec[2]) <= 0.50 * mps.k_nyquist[2])[slicer[2]]
    ).astype(float)
    kw[0, :, :] = 0.0
    kw[:, 0, :] = 0.0
    kw[:, :, 0] = 0.0
    mps.k1dweights = kw

    # Survey-free from_power_spectrum must not crash on counts_in_box or square weights_grid_1
    swe = SmoothWindowEstimator.from_power_spectrum(mps, tracer="hi", ells=ELLS)
    assert np.allclose(swe.weights_hi, w_sel)
    assert swe.weights_grid_1 is None

    mps.run_window_matrix()
    pred_mps = mps.model_multipoles["P_ell"]

    ref = predict_windowed_multipoles(
        mps,
        continuous="smooth",
        k_in=mps.k_in_window,
        ells=ELLS,
        los="endpoint",
        los_observer=_FAR_OBS,
        k1dbins=mps.k1dbins,
        k1dweights=kw,
        weights_hi=w_sel,
        W_zero="excess",
        nmu=mps.theory_nmu,
    )
    for ell in ELLS:
        assert np.allclose(pred_mps[ell], ref["P_ell"][ell], rtol=1e-10, atol=1e-10)

    # Changing k1dweights must change the rebuilt smooth matrix
    mps.k1dweights = np.ones_like(kw)
    mps.k1dweights[0, 0, 0] = 0.0
    mps.run_window_matrix()
    pred_nocut = mps.model_multipoles["P_ell"]
    assert not np.allclose(pred_mps[2], pred_nocut[2])


def test_multipole_mesh_kaiser_uses_w_ell_without_rebuild():
    """MultipolePowerSpectrum(window='mesh', kaiser_rsd=True) uses W_{ell,ell'} @ P_{ell'}."""
    from meer21cm.multipole import run_window_column

    ndim = (16, 16, 16)
    blen = (240.0, 260.0, 240.0)
    xs = [np.linspace(-1.0, 1.0, n) for n in ndim]
    xx, yy, zz = np.meshgrid(*xs, indexing="ij")
    w = np.exp(-1.5 * ((xx - 0.1) ** 2 + (yy + 0.05) ** 2 + zz**2))
    obs = np.array([120.0, -90.0, 450.0], dtype=float)

    for wa in (False, True):
        mps = MultipolePowerSpectrum(
            field_1=np.ones(ndim, dtype="f8"),
            box_len=blen,
            weights_grid_1=w,
            los="endpoint",
            los_observer=obs,
            kaiser_rsd=True,
            tracer_bias_1=1.5,
            sigma_v_1=0.0,
            window="mesh",
            window_ells=(0, 1, 2, 3, 4) if wa else ELLS,
            wide_angle=wa,
            n_k_in=16,
        )
        mps.weights_1 = w
        mps.k1dbins = np.linspace(0.04, 0.16, 5)
        kw = np.ones_like(mps.k_mode, dtype=float)
        kw[0, 0, 0] = 0.0
        mps.k1dweights = kw

        assert mps.window_ells_in == (0, 2, 4)
        mat = mps.run_window_matrix()
        assert mat.ells_in == (0, 2, 4)

        p_base = mps.model_multipoles["P_ell"]
        # Updating bias / FoG must update model_multipoles without rebuilding W
        mps.tracer_bias_1 = 2.0
        mps.sigma_v_1 = 150.0
        p_upd = mps.model_multipoles["P_ell"]
        assert mps._window_matrix_obj is mat
        assert not np.allclose(p_upd[0], p_base[0])
        assert not np.allclose(p_upd[2], p_base[2])

        # Binned run_model_power_3d (local-LOS theory_ells) matches W @ P_ell
        mps.run_model_power_3d()
        p_cubes = mps._bin_model_power_3d()["P_ell"]
        scale = max(float(np.nanmax(np.abs(p_upd[0]))), 1.0)
        for ell in mps.window_ells:
            np.testing.assert_allclose(
                p_cubes[ell], p_upd[ell], rtol=1e-10, atol=1e-10 * scale
            )

        # Column-parallel chunk workflow matches serial run_window_matrix
        args_list = mps.get_arg_list_for_window_columns(n_chunks=3)
        partials = [run_window_column(kw_c, cols) for kw_c, cols in args_list]
        mat_par = mps.accumulate_window_columns(partials)
        assert mat_par.ells_in == (0, 2, 4)
        np.testing.assert_allclose(
            mat_par.matrix,
            mat.matrix,
            rtol=1e-12,
            atol=1e-12 * max(float(np.max(np.abs(mat.matrix))), 1.0),
        )


def test_multipole_nnb_uses_mas_out_deconvolve_and_from_ps_overrides():
    """Curved-sky lightcones use MAS-out (incl. nnb) with deconvolve_mas default."""
    box_ndim = (12, 12, 12)
    box_len = (120.0, 120.0, 120.0)
    rng = np.random.default_rng(7)
    pix = rng.uniform(10.0, 110.0, size=(64, 3))
    w = _cic_blob(box_ndim)

    for scheme in ("nnb", "cic", "tsc"):
        mps = MultipolePowerSpectrum(
            field_1=np.ones(box_ndim, dtype="f8"),
            box_len=box_len,
            weights_grid_1=w,
            los="endpoint",
            los_observer=_FAR_OBS,
            kaiser_rsd=False,
            window="mesh",
            window_ells=(0, 2),
            grid_scheme=scheme,
            n_k_in=8,
        )
        mps._pix_coor_in_cartesian = pix.copy()
        mps.box_origin = np.zeros(3, dtype=float)
        mps.weights_1 = w
        mps = _configure_bins(mps, k_hi=0.20)

        assert mps._use_mas_out() is True
        kw = mps._mesh_operator_kwargs()
        w_mas = fourier_window_for_assignment(box_ndim, scheme)
        assert kw["deconvolve_mas"] is True
        assert np.allclose(kw["w_mas"], w_mas)
        assert np.allclose(kw["out_mode_scale"], w_mas**2)

        # Switching window_deconvolve_mas=False falls back to NGP raw comb and marks stale
        mps.run_window_matrix()
        assert mps._window_stale is False
        mps.window_deconvolve_mas = False
        assert mps._window_stale is True
        kw_ngp = mps._mesh_operator_kwargs()
        assert kw_ngp["deconvolve_mas"] is False
        assert kw_ngp["w_mas"] is None
        assert np.allclose(kw_ngp["out_mode_scale"], w_mas**2)

        # flat_sky=True disables MAS-out
        mps.flat_sky = True
        assert mps._use_mas_out() is False

    # from_power_spectrum accepts explicit k1dbins / k1dweights / interlace_shift overrides
    src = _make_mps(grid_scheme="cic", interlace_shift=0.5)
    new_bins = np.linspace(0.05, 0.20, 5)
    new_kw = np.ones_like(src.k_mode, dtype=float)
    new_kw[0, 0, 0] = 0.0
    got = MultipolePowerSpectrum.from_power_spectrum(
        src,
        k1dbins=new_bins,
        k1dweights=new_kw,
        flat_sky=True,
        window_deconvolve_mas=False,
    )
    assert np.allclose(got.k1dbins, new_bins)
    assert np.allclose(got.k1dweights, new_kw)
    assert got.interlace_shift == pytest.approx(0.5)
    assert got.flat_sky is True
    assert got.window_deconvolve_mas is False


def test_multipole_mas_runtime_warnings(caplog):
    """Runtime warnings fire for short-axis taper, mean_center_1, nnb, and coarse Nyquist."""
    box_ndim = (12, 16, 16)
    # Large box_len along x gives k_nyq_x = pi / (600/12) ~ 0.0628; use 700 -> 0.0538 < 0.06
    box_len = (700.0, 200.0, 200.0)
    rng = np.random.default_rng(3)
    pix = rng.uniform(20.0, 180.0, size=(32, 3))
    w = _cic_blob(box_ndim)

    # 1. Short-axis post-deposit taper + mean_center_1=True
    mps_tap = MultipolePowerSpectrum(
        field_1=np.ones(box_ndim, dtype="f8"),
        box_len=(60.0, 80.0, 80.0),
        weights_grid_1=w,
        mean_center_1=True,
        los="endpoint",
        los_observer=_FAR_OBS,
        kaiser_rsd=False,
        window="mesh",
        window_ells=(0,),
        window_taper_axes=(0,),
        grid_scheme="cic",
        n_k_in=8,
    )
    mps_tap = _configure_bins(mps_tap, k_hi=0.22)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="meer21cm.multipole"):
        mps_tap._mesh_operator_kwargs()
    assert "mean_center_1=True" in caplog.text
    assert "short axis" in caplog.text

    # 2. Curved-sky lightcone with nnb + coarse unbeamed Nyquist (< 0.06 Mpc^-1)
    mps_lc = MultipolePowerSpectrum(
        field_1=np.ones(box_ndim, dtype="f8"),
        box_len=box_len,
        weights_grid_1=w,
        los="endpoint",
        los_observer=_FAR_OBS,
        kaiser_rsd=False,
        window="mesh",
        window_ells=(0,),
        grid_scheme="nnb",
        n_k_in=8,
    )
    mps_lc._pix_coor_in_cartesian = pix
    mps_lc.box_origin = np.zeros(3, dtype=float)
    mps_lc = _configure_bins(mps_lc, k_hi=0.10)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="meer21cm.multipole"):
        mps_lc._mesh_operator_kwargs()
    assert "grid_scheme='nnb'" in caplog.text
    assert "Coarse unbeamed PS grid" in caplog.text


def test_multipole_dual_field_and_grid_weights():
    """weights_field_i * weights_grid_i drives both mesh and smooth windows & FKP copy."""
    box_ndim = (10, 10, 10)
    box_len = (200.0, 200.0, 200.0)
    rng = np.random.default_rng(19)
    w_field = 0.3 + 0.7 * _cic_blob(box_ndim)
    w_grid = rng.uniform(0.4, 1.6, size=box_ndim)
    w_tot = w_field * w_grid
    delta = rng.normal(size=box_ndim)

    # Dual-weight MPS (field_1 carries w_field, weights_grid_1 carries w_grid)
    mps_dual = MultipolePowerSpectrum(
        field_1=delta * w_field,
        box_len=box_len,
        weights_field_1=w_field,
        weights_grid_1=w_grid,
        los="endpoint",
        los_observer=_FAR_OBS,
        kaiser_rsd=True,
        window="mesh",
        window_ells=(0, 2, 4),
        n_k_in=10,
    )
    mps_dual = _configure_bins(mps_dual, k_hi=0.14)

    # Equivalent single-weight MPS (weights_field_1=None, weights_grid_1=w_tot)
    mps_tot = MultipolePowerSpectrum(
        field_1=delta,
        box_len=box_len,
        weights_field_1=None,
        weights_grid_1=w_tot,
        los="endpoint",
        los_observer=_FAR_OBS,
        kaiser_rsd=True,
        window="mesh",
        window_ells=(0, 2, 4),
        n_k_in=10,
    )
    mps_tot = _configure_bins(mps_tot, k_hi=0.14)

    assert np.allclose(mps_dual._renorm_weights(1), w_tot)
    assert np.allclose(mps_dual._selection_weights(1), w_tot)
    assert np.isclose(mps_dual.renorm_ps_1, mps_tot.renorm_ps_1, rtol=1e-12)

    mat_dual = mps_dual.run_window_matrix()
    mat_tot = mps_tot.run_window_matrix()
    np.testing.assert_allclose(mat_dual.matrix, mat_tot.matrix, rtol=1e-12, atol=1e-12)

    # Smooth window helper must not double-multiply weights_field_1
    swe_dual = mps_dual._make_smooth_window_estimator()
    swe_tot = mps_tot._make_smooth_window_estimator()
    np.testing.assert_allclose(swe_dual.weights_hi, w_tot, rtol=1e-12)
    np.testing.assert_allclose(swe_dual.weights_hi, swe_tot.weights_hi, rtol=1e-12)

    # Estimator data multipoles also agree identically between dual and combined weights
    d_dual = mps_dual.data_multipoles
    d_tot = mps_tot.data_multipoles
    for ell in (0, 2, 4):
        np.testing.assert_allclose(
            d_dual.P_ell[ell], d_tot.P_ell[ell], rtol=1e-11, atol=1e-11
        )

    # from_power_spectrum preserves FKP random fields and allows weights_field/grid overrides
    mps_dual.field_2_D = np.abs(rng.normal(size=box_ndim)) + 1.0
    mps_dual.field_2_R = np.abs(rng.normal(size=box_ndim)) + 2.0
    mps_dual.field_2_alpha = 0.25
    mps_dual.field_2_has_random = True
    mps_dual.weights_field_2 = 0.25 * mps_dual.field_2_R
    mps_dual.weights_grid_2 = w_grid

    copied = MultipolePowerSpectrum.from_power_spectrum(
        mps_dual, window_which="cross", weights_grid_1=2.0 * w_grid
    )
    assert copied.window_which == "cross"
    assert copied.field_2_has_random is True
    np.testing.assert_allclose(
        copied.field_2, mps_dual.field_2_D - 0.25 * mps_dual.field_2_R, rtol=1e-12
    )
    np.testing.assert_allclose(copied.weights_field_1, w_field)
    np.testing.assert_allclose(copied.weights_1, 2.0 * w_grid)
    np.testing.assert_allclose(
        copied._renorm_weights(2), 0.25 * mps_dual.field_2_R * w_grid
    )


def test_multipole_window_which_auto2_and_cross():
    """window_which supports auto_2 and cross (including asymmetric W1 != W2 and MAS-out)."""
    from meer21cm.grid import fourier_window_for_assignment
    from meer21cm.window import build_mesh_window_matrix

    box_ndim = (10, 10, 10)
    box_len = (220.0, 220.0, 220.0)
    rng = np.random.default_rng(29)
    # Asymmetric footprints: tracer 1 centered, tracer 2 shifted along +x/+z
    g = [np.linspace(-1.0, 1.0, n) for n in box_ndim]
    X, Y, Z = np.meshgrid(*g, indexing="ij")
    w_f1 = np.exp(-1.5 * (X**2 + Y**2 + Z**2))
    w_g1 = 0.7 + 0.3 * (X + 1.0)
    w_f2 = np.exp(-1.8 * ((X - 0.35) ** 2 + (Y + 0.15) ** 2 + (Z - 0.25) ** 2))
    w_g2 = 0.5 + 0.5 * (1.0 - Z**2)
    w_tot_1 = w_f1 * w_g1
    w_tot_2 = w_f2 * w_g2

    pix = rng.uniform(20.0, 200.0, size=(36, 3))
    f1 = rng.normal(size=box_ndim)
    f2 = rng.normal(size=box_ndim)

    for which in ("auto_2", "cross"):
        for los in ("endpoint", "firstpoint"):
            mps = MultipolePowerSpectrum(
                field_1=f1,
                field_2=f2,
                box_len=box_len,
                weights_field_1=w_f1,
                weights_grid_1=w_g1,
                weights_field_2=w_f2,
                weights_grid_2=w_g2,
                tracer_bias_1=1.5,
                tracer_bias_2=2.1,
                los=los,
                los_observer=np.array([0.0, 0.0, 600.0]),
                kaiser_rsd=True,
                window="mesh",
                window_which=which,
                window_ells=(0, 1, 2, 4),
                window_ells_in=(0, 2, 4),
                grid_scheme="cic",
                window_deconvolve_mas=True,
                n_k_in=10,
            )
            mps._pix_coor_in_cartesian = pix
            mps.box_origin = np.zeros(3, dtype=float)
            mps = _configure_bins(mps, k_hi=0.12)

            # Tracer 2 auto disables map sampling and dish beam
            if which == "auto_2":
                assert mps._window_mode_scale() is None
                mps.sigma_beam_ch = np.full(4, 0.01)
                assert mps._use_beam() is False
                mps.sigma_beam_ch = None

            mat = mps.run_window_matrix()
            w_mas = fourier_window_for_assignment(box_ndim, "cic")
            ref = build_mesh_window_matrix(
                mps,
                mat.k_in,
                weights=w_tot_2 if which == "auto_2" else w_tot_1,
                weights_2=None if which == "auto_2" else w_tot_2,
                renorm_weights=w_tot_2 if which == "auto_2" else w_tot_1,
                renorm_weights_2=None if which == "auto_2" else w_tot_2,
                ells=(0, 1, 2, 4),
                ells_in=(0, 2, 4),
                los=los,
                out_mode_scale=w_mas**2,
                deconvolve_mas=True,
                w_mas=w_mas,
            )
            np.testing.assert_allclose(mat.matrix, ref.matrix, rtol=1e-12, atol=1e-12)
            # Model multipoles evaluate with matching tracer combination
            mod = mps.model_multipoles
            assert mod is not None
            p_th = mps.get_theory_multipoles_kmu(mat.k_in, ells=(0, 2, 4), which=which)[
                "P_ell"
            ]
            expected = ref.apply(p_th)
            for ell in (0, 1, 2, 4):
                np.testing.assert_allclose(
                    mod["P_ell"][ell], expected[ell], rtol=1e-12, atol=1e-12
                )
            # Data multipoles match measure_multipoles(which=which)
            d_prop = mps.data_multipoles
            d_dir = mps.measure_multipoles(
                which=which,
                k1dbins=mps.k1dbins,
                ells=(0, 1, 2, 4),
                k1dweights=mps.k1dweights,
            )
            for ell in (0, 1, 2, 4):
                np.testing.assert_allclose(
                    d_prop.P_ell[ell], d_dir.P_ell[ell], rtol=1e-12
                )

    with pytest.raises(ValueError, match="window_which"):
        MultipolePowerSpectrum(field_1=f1, box_len=box_len, window_which="invalid")


def test_from_power_spectrum_default_global_and_lightcone_attrs():
    """from_power_spectrum works on default global PowerSpectrum and preserves W_HI/w_HI/sampling_resol."""
    from meer21cm.multipole import SmoothWindowEstimator
    from meer21cm.power import PowerSpectrum

    box_ndim = (8, 8, 8)
    box_len = np.array([160.0, 160.0, 160.0])
    rng = np.random.default_rng(5)
    ps = PowerSpectrum(
        field_1=rng.normal(size=box_ndim),
        box_len=box_len,
        weights_grid_1=_cic_blob(box_ndim),
        k1dbins=np.linspace(0.04, 0.14, 4),
        sampling_resol=[4.0, 4.0, 5.0],
        include_beam=[False, False],
        include_sky_sampling=[False, False],
    )
    ps._box_origin = np.array([0.0, 0.0, 500.0])
    ps.W_HI = np.ones((4, 4, 2), dtype=bool)
    ps.w_HI = np.full((4, 4, 2), 2.5, dtype=float)
    assert ps.los == "global"

    # Default conversion switches 'global' -> 'endpoint', copies W_HI/w_HI/sampling_resol,
    # keeps dynamic los_observer linked to box_origin, and runs run_window_matrix() cleanly
    mps = MultipolePowerSpectrum.from_power_spectrum(ps, window_ells=(0, 2), n_k_in=6)
    assert mps.los == "endpoint"
    assert mps._los_observer is None
    np.testing.assert_allclose(mps.los_observer, ps._box_origin)
    mps.box_origin = np.array([0.0, 0.0, 800.0])
    np.testing.assert_allclose(mps.los_observer, np.array([0.0, 0.0, 800.0]))
    np.testing.assert_allclose(mps.W_HI, ps.W_HI)
    np.testing.assert_allclose(mps.w_HI, ps.w_HI)
    np.testing.assert_allclose(mps.sampling_resol, [4.0, 4.0, 5.0])
    assert mps.has_resol is True
    assert mps._window_stale is False
    mat = mps.run_window_matrix()
    assert mat.ells_out == (0, 2)
    assert mat.ells_in == (0, 2, 4)
    assert mat.matrix.shape == (2 * 3, 3 * mat.k_in.size)

    # SmoothWindowEstimator.from_power_spectrum also upgrades default global los -> endpoint
    swe = SmoothWindowEstimator.from_power_spectrum(ps, ells=(0, 2))
    assert swe.los == "endpoint"

    # field_1 / field_2 / box_len overrides work without TypeError
    f1_new = np.ones((6, 6, 6))
    f2_new = np.full((6, 6, 6), 2.0)
    mps_ov = MultipolePowerSpectrum.from_power_spectrum(
        ps,
        field_1=f1_new,
        field_2=f2_new,
        box_len=[120.0, 120.0, 120.0],
        weights_grid_1=np.ones((6, 6, 6)),
    )
    assert tuple(mps_ov.box_ndim) == (6, 6, 6)
    np.testing.assert_allclose(mps_ov.box_len, [120.0, 120.0, 120.0])
    np.testing.assert_allclose(mps_ov.field_2, f2_new)


def test_model_multipoles_live_amplitude_and_mcmc_no_window_stale(caplog):
    """MCMC parameter changes refresh model_multipoles WITHOUT staling window_matrix."""
    box_ndim = (8, 8, 8)
    box_len = (160.0, 160.0, 160.0)
    rng = np.random.default_rng(13)
    w1 = _cic_blob(box_ndim)
    w2 = 0.5 + 0.5 * w1
    mps = MultipolePowerSpectrum(
        field_1=rng.normal(size=box_ndim),
        field_2=rng.normal(size=box_ndim),
        box_len=box_len,
        weights_grid_1=w1,
        weights_grid_2=w2,
        tracer_bias_1=1.2,
        tracer_bias_2=1.8,
        mean_amp_1=2.0,
        mean_amp_2=3.0,
        cross_coeff=0.9,
        los="endpoint",
        los_observer=_FAR_OBS,
        kaiser_rsd=True,
        window="mesh",
        window_which="cross",
        window_ells=(0, 2),
        n_k_in=6,
    )
    mps = _configure_bins(mps, k_hi=0.14)
    mps.run_window_matrix()
    mps.run_model_power_3d()
    assert mps._window_stale is False
    assert mps._model_power_3d_stale is False

    # Base model
    m0 = mps.model_multipoles
    unscaled_id = id(mps._model_multipoles_unscaled)

    # 1. Live mean_amp_1 & mean_amp_2 scaling: instant (same unscaled cache), no window stale
    mps.mean_amp_1 = 4.0
    m1 = mps.model_multipoles
    assert mps._window_stale is False
    assert id(mps._model_multipoles_unscaled) == unscaled_id
    np.testing.assert_allclose(m1["P_ell"][0], 2.0 * m0["P_ell"][0], rtol=1e-12)
    np.testing.assert_allclose(m1["P_ell"][2], 2.0 * m0["P_ell"][2], rtol=1e-12)

    mps.mean_amp_2 = 6.0
    m2 = mps.model_multipoles
    assert mps._window_stale is False
    assert id(mps._model_multipoles_unscaled) == unscaled_id
    np.testing.assert_allclose(m2["P_ell"][0], 4.0 * m0["P_ell"][0], rtol=1e-12)
    assert mps._model_power_3d_stale is True

    # 3D cube reader emits stale warning after theory change
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="meer21cm.multipole"):
        _ = mps.model_multipole_power_3d(0)
    assert "stale" in caplog.text.lower()

    # 2. Live omega_hi via string mean_amp_1='average_hi_temp'
    mps.mean_amp_1 = "average_hi_temp"
    t1 = float(mps.average_hi_temp)
    m_hi_1 = mps.model_multipoles
    mps.omega_hi = 2.0 * np.asarray(mps.omega_hi, dtype=float)
    t2 = float(mps.average_hi_temp)
    m_hi_2 = mps.model_multipoles
    assert mps._window_stale is False
    np.testing.assert_allclose(
        m_hi_2["P_ell"][0], (t2 / t1) * m_hi_1["P_ell"][0], rtol=1e-12
    )

    # 3. tracer_bias_2, cross_coeff, sigma_v_2, theory_nmu update model WITHOUT staling W
    mps.mean_amp_1 = 1.0
    mps.mean_amp_2 = 1.0
    base_cross = mps.model_multipoles["P_ell"][0].copy()
    mps.tracer_bias_2 = 3.5
    assert mps._window_stale is False
    assert not np.allclose(mps.model_multipoles["P_ell"][0], base_cross)

    c1 = mps.model_multipoles["P_ell"][0].copy()
    mps.cross_coeff = 0.5
    assert mps._window_stale is False
    assert not np.allclose(mps.model_multipoles["P_ell"][0], c1)

    c2 = mps.model_multipoles["P_ell"][0].copy()
    mps.sigma_v_2 = 300.0
    assert mps._window_stale is False
    assert not np.allclose(mps.model_multipoles["P_ell"][0], c2)

    mps.theory_nmu = 32
    assert mps._window_stale is False
    assert mps._model_multipoles_unscaled is None
    _ = mps.model_multipoles


def test_multipole_full_window_invalidation_matrix():
    """Every window-affecting attribute flags _window_stale; n_k_in/k1dbins clear _window_k_in."""
    box_ndim = (8, 8, 8)
    box_len = (160.0, 160.0, 160.0)
    w = _cic_blob(box_ndim)
    mps = MultipolePowerSpectrum(
        field_1=np.ones(box_ndim),
        field_2=np.ones(box_ndim),
        box_len=box_len,
        weights_grid_1=w,
        weights_grid_2=w,
        los="endpoint",
        los_observer=_FAR_OBS,
        kaiser_rsd=True,
        window="mesh",
        window_ells=(0, 2),
        n_k_in=6,
    )
    mps = _configure_bins(mps, k_hi=0.14)
    mps.W_HI = np.ones((4, 4, 2), dtype=bool)
    mps.w_HI = np.ones((4, 4, 2), dtype=float)
    mat = mps.run_window_matrix()

    mutations = [
        ("weights_1", 1.1 * w),
        ("weights_2", 1.2 * w),
        ("weights_field_1", 0.9 * np.ones(box_ndim)),
        ("weights_field_2", 0.8 * np.ones(box_ndim)),
        ("k1dbins", np.linspace(0.04, 0.14, 4)),
        ("k1dweights", np.ones_like(mps.k_mode)),
        ("los", "firstpoint"),
        ("los_observer", np.array([0.0, 0.0, 500.0])),
        ("box_origin", np.array([0.0, 0.0, 400.0])),
        ("grid_scheme", "cic"),
        ("flat_sky", True),
        ("kaiser_rsd", False),
        ("has_resol", True),
        ("wide_angle", True),
        ("n_k_in", 8),
        ("window_ells", (0, 2, 4)),
        ("window_kind", "smooth"),
        ("window_which", "auto_2"),
        ("window_taper_axes", (2,)),
        ("window_deconvolve_mas", False),
        ("beam_n_mu", 6),
        ("beam_n_phi", 2),
        ("beam_at_theory_mode", False),
        ("beam_diag_correction", False),
        ("beam_diag_as_ratio", True),
        ("beam_at_output_mode", True),
        ("beam_ylm", True),
        ("beam_ylm_lmax", 4),
        ("w_HI", np.full((4, 4, 2), 2.0)),
        ("W_HI", np.ones((4, 4, 2), dtype=bool)),
    ]
    for attr, val in mutations:
        mps.set_window_matrix(mat)
        assert mps._window_stale is False
        setattr(mps, attr, val)
        assert (
            mps._window_stale is True
        ), f"Mutating {attr!r} failed to flag _window_stale"

    # Changing n_k_in clears _window_k_in and rebuild produces new k_in size
    mps_rebuild = _make_mps(window_ells=(0,), kaiser_rsd=False, n_k_in=4)
    mps_rebuild.run_window_matrix()
    k_in_before = mps_rebuild.k_in.size
    mps_rebuild.n_k_in = 16
    assert mps_rebuild._window_k_in is None
    mps_rebuild.run_window_matrix()
    assert mps_rebuild.k_in.size > k_in_before


def test_cross_auto2_no_deconv_and_smooth_window_which():
    """No-deconv cross/auto_2 preserve tracer-2 weights and smooth window respects window_which."""
    box_ndim = (8, 8, 8)
    box_len = (160.0, 160.0, 160.0)
    rng = np.random.default_rng(31)
    g = [np.linspace(-1.0, 1.0, n) for n in box_ndim]
    X, Y, Z = np.meshgrid(*g, indexing="ij")
    w1 = np.exp(-1.5 * (X**2 + Y**2 + Z**2))
    w2 = np.exp(-2.0 * ((X - 0.3) ** 2 + (Y + 0.2) ** 2 + Z**2))
    pix = rng.uniform(20.0, 140.0, size=(24, 3))

    # 1. MAS-out with window_deconvolve_mas=False: cross preserves weights_2, auto_2 uses w2
    mps_c = MultipolePowerSpectrum(
        field_1=np.ones(box_ndim),
        field_2=np.ones(box_ndim),
        box_len=box_len,
        weights_grid_1=w1,
        weights_grid_2=w2,
        los="endpoint",
        los_observer=_FAR_OBS,
        kaiser_rsd=False,
        window="mesh",
        window_which="cross",
        window_ells=(0, 2),
        grid_scheme="cic",
        window_deconvolve_mas=False,
        n_k_in=6,
    )
    mps_c._pix_coor_in_cartesian = pix
    mps_c.box_origin = np.zeros(3)
    mps_c = _configure_bins(mps_c, k_hi=0.14)
    kw_c = mps_c._mesh_operator_kwargs()
    assert kw_c["weights_2"] is not None
    np.testing.assert_allclose(kw_c["weights_2"], w2)

    mps_c.window_which = "auto_2"
    kw_2 = mps_c._mesh_operator_kwargs()
    np.testing.assert_allclose(kw_2["weights"], w2)
    assert kw_2["weights_2"] is None

    # 2. Smooth window respects auto_1, auto_2, and cross
    mps_s = MultipolePowerSpectrum(
        field_1=np.ones(box_ndim),
        field_2=np.ones(box_ndim),
        box_len=box_len,
        weights_grid_1=w1,
        weights_grid_2=w2,
        tracer_bias_1=1.2,
        tracer_bias_2=2.0,
        los="endpoint",
        los_observer=_FAR_OBS,
        kaiser_rsd=True,
        window="smooth",
        window_which="auto_1",
        window_ells=(0, 2),
        n_k_in=12,
    )
    mps_s = _configure_bins(mps_s, k_hi=0.14)
    m_a1 = mps_s.run_window_matrix().matrix.copy()
    mps_s.window_which = "auto_2"
    m_a2 = mps_s.run_window_matrix().matrix.copy()
    mps_s.window_which = "cross"
    m_cr = mps_s.run_window_matrix().matrix.copy()
    assert not np.allclose(m_a1, m_a2)
    assert not np.allclose(m_a1, m_cr)
    assert mps_s.model_multipoles is not None


def test_map_sampling_mode_scale_z_resolved_exact_parity():
    """1D-first map_sampling_mode_scale(z_resolved=True) matches explicit per-channel 3D sum to <1e-14."""
    from meer21cm import MockSimulation
    from meer21cm.multipole_ops import map_sampling_mode_scale
    from meer21cm.power_ops import step_window_attenuation
    from meer21cm.util import freq_to_redshift, get_nd_slicer, redshift_to_freq

    nu = np.linspace(redshift_to_freq(0.60), redshift_to_freq(0.45), 24)
    mock = MockSimulation(
        nu=nu,
        ra_range=(145.0, 155.0),
        dec_range=(-4.0, 4.0),
        hp_nside=32,
        downres_factor_transverse=2.5,
        downres_factor_radial=2.5,
        box_buffkick=60.0,
        flat_sky=False,
        precision=True,
    )
    mock.get_enclosing_box()
    got = map_sampling_mode_scale(mock, z_resolved=True)

    # Explicit per-channel 3D sum reference
    slicer = get_nd_slicer()
    kx = np.asarray(mock.k_vec[0][slicer[0]], dtype=float)
    ky = np.asarray(mock.k_vec[1][slicer[1]], dtype=float)
    kz = np.asarray(mock.k_vec[2][slicer[2]], dtype=float)
    cosmo = mock.astropy_cosmo_fiducial
    theta_pix = float(np.radians(mock.pix_resol))
    dnu = float(mock.freq_resol)
    chi_lo = cosmo.comoving_distance(freq_to_redshift(mock.nu + 0.5 * dnu)).value
    chi_hi = cosmo.comoving_distance(freq_to_redshift(mock.nu - 0.5 * dnu)).value
    dpar_ch = np.abs(chi_hi - chi_lo)
    dperp_ch = theta_pix * 0.5 * (chi_lo + chi_hi)
    pos = np.asarray(mock.pix_coor_in_cartesian, dtype=float).reshape(-1, 3)
    nrm = np.linalg.norm(pos, axis=1)
    ok = nrm > 0
    cos2 = float(np.mean((pos[ok, 2] / nrm[ok]) ** 2))
    sin2 = 1.0 - cos2
    dperp_mean = float(mock.pix_resol_in_mpc)
    b_t = step_window_attenuation(kx, dperp_mean, p=2) * step_window_attenuation(
        ky, dperp_mean, p=2
    )
    ref = np.zeros((kx.shape[0], ky.shape[1], kz.shape[2]))
    for c in range(len(dpar_ch)):
        dpar_eff = float(np.sqrt(dpar_ch[c] ** 2 * cos2 + dperp_ch[c] ** 2 * sin2))
        ref += b_t * step_window_attenuation(kz, dpar_eff, p=2)
    ref /= len(dpar_ch)
    np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-14)


def test_get_arg_list_calls_mesh_operator_kwargs_once(monkeypatch):
    """get_arg_list_for_window_columns / model_cubes compute _mesh_operator_kwargs only once."""
    mps = _make_mps(window_ells=(0, 2), kaiser_rsd=True, n_k_in=6)
    calls = {"n": 0}
    orig = mps._mesh_operator_kwargs

    def counted(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    monkeypatch.setattr(mps, "_mesh_operator_kwargs", counted)
    args_w = mps.get_arg_list_for_window_columns(n_chunks=2)
    assert calls["n"] == 1
    assert len(args_w) == 2

    calls["n"] = 0
    args_c = mps.get_arg_list_for_model_cubes(n_chunks=2)
    assert calls["n"] == 1
    assert len(args_c) == 2
