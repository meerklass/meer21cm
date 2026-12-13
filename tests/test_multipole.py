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


_DEFAULT_PK_FNC = None
_COSMO_KWARGS = frozenset(
    {
        "true_cosmology",
        "fiducial_cosmology",
        "z",
        "nu",
        "camb_kmax",
        "camb_k_per_logint",
    }
)


def _make_mps(**kwargs):
    global _DEFAULT_PK_FNC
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
    if _COSMO_KWARGS.isdisjoint(kwargs):
        if _DEFAULT_PK_FNC is None:
            _DEFAULT_PK_FNC = mps.matter_power_spectrum_fnc
        else:
            mps._matter_power_spectrum_fnc = _DEFAULT_PK_FNC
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


def test_curved_sky_lpp_kaiser_auto_cross_and_parameter_recovery():
    """Physical Stage 1-4D closure: 24 LPP Kaiser realizations with curved-sky
    local LOS (R/L=1.5), asymmetric field+grid weights, auto_1/auto_2/cross
    (P0/P1/P2/P4), negative controls (global-PP and W_{ell,0}-only), (T_HI, b_1)
    degeneracy breaking via P0+P2 without rebuilding W, and cubes/helper parity."""
    from scipy.optimize import minimize

    from meer21cm.mock import generate_gaussian_field
    from meer21cm.power_ops import bin_3d_to_1d, configure_k1d_bins
    from meer21cm.multipole import run_model_cube_column
    from meer21cm.spherical import unit_khat_from_k_vec
    from meer21cm.window import (
        accumulate_mesh_window_mas_out_cubes,
        predict_mesh_windowed_multipoles,
    )

    box_ndim = (21, 21, 21)
    box_len = (600.0, 600.0, 600.0)
    # Box center is (300, 300, 300); observer offset puts center at (0, 0, 540) => R/L = 0.9
    # Wide footprint (sigma_perp=210 Mpc) gives ~22 deg RMS opening angle: pure sky curvature
    # makes global-PP biased on P2 while mean LOS is still +z!
    obs = np.array([-300.0, -300.0, 240.0], dtype=float)
    b1_true, b2_true, t_hi_true = 1.4, 2.1, 0.25
    n_seed = 32

    # Asymmetric field-level footprints and grid-level (FKP-like) weights for tracers 1 & 2
    resol = np.asarray(box_len) / np.asarray(box_ndim)
    coords = [
        (np.arange(n) + 0.5) * r - 0.5 * L for n, r, L in zip(box_ndim, resol, box_len)
    ]
    xx, yy, zz = np.meshgrid(*coords, indexing="ij")
    wf1 = np.exp(
        -0.5
        * (
            (xx + 25.0) ** 2 / 210.0**2
            + (yy - 15.0) ** 2 / 200.0**2
            + zz**2 / 145.0**2
        )
    )
    wg1 = 0.6 + 0.4 * np.exp(-0.5 * (zz / 200.0) ** 2)
    wf2 = np.exp(
        -0.5
        * (
            (xx - 30.0) ** 2 / 195.0**2
            + (yy + 20.0) ** 2 / 210.0**2
            + (zz - 15.0) ** 2 / 150.0**2
        )
    )
    wg2 = 0.5 + 0.5 * np.exp(-0.5 * (xx / 190.0) ** 2)

    mps = _make_mps(
        field_1=np.ones(box_ndim, dtype="f8"),
        field_2=np.ones(box_ndim, dtype="f8"),
        box_len=box_len,
        weights_field_1=wf1,
        weights_grid_1=wg1,
        weights_field_2=wf2,
        weights_grid_2=wg2,
        los="endpoint",
        los_observer=obs,
        kaiser_rsd=True,
        tracer_bias_1=b1_true,
        tracer_bias_2=b2_true,
        mean_amp_1=t_hi_true,
        mean_amp_2=1.0,
        cross_coeff=1.0,
        window="mesh",
        window_which="auto_1",
        window_ells=(0, 2, 4),
        n_k_in=16,
    )
    configure_k1d_bins(mps, n_bins=6, kmax_frac=0.65, k_lo_floor=0.018)

    f_true = float(mps.f_growth_true)
    k_mode = np.asarray(mps.k_mode, dtype=float)
    pm_3d = np.where(
        k_mode > 0.0,
        np.asarray(mps.matter_power_spectrum_fnc(k_mode), dtype=float),
        0.0,
    )
    khx, khy, khz = unit_khat_from_k_vec(mps.k_vec)
    khat_pairs = (
        (0, 0, khx * khx, 1.0),
        (1, 1, khy * khy, 1.0),
        (2, 2, khz * khz, 1.0),
        (0, 1, khx * khy, 2.0),
        (0, 2, khx * khz, 2.0),
        (1, 2, khy * khz, 2.0),
    )
    xhat = mps.los_xhat

    # Build mesh window models for auto_1, auto_2, cross (even + odd dipole), and W_{ell,0} negative control
    mps.window_which = "auto_1"
    w_auto1 = mps.run_window_matrix()
    mod_auto1 = {ell: v.copy() for ell, v in mps.model_multipoles["P_ell"].items()}

    # Same-object API closure: run_model_power_3d, column cube workers, and MAS-out helpers
    cubes_ser = mps.run_model_power_3d()
    for ell in (0, 2, 4):
        p1_cube, _, _ = bin_3d_to_1d(
            cubes_ser[ell], mps.k_mode, mps.k1dbins, weights=mps.k1dweights
        )
        np.testing.assert_allclose(
            p1_cube,
            mod_auto1[ell],
            rtol=1e-11,
            atol=1e-11 * np.max(np.abs(mod_auto1[0])),
        )
    cube_args = mps.get_arg_list_for_model_cubes(n_chunks=3)
    cube_parts = [run_model_cube_column(kw, cols) for kw, cols in cube_args]
    cubes_par = mps.accumulate_model_cubes(cube_parts)
    for ell in (0, 2, 4):
        np.testing.assert_allclose(
            cubes_par[ell], cubes_ser[ell], rtol=1e-11, atol=1e-12
        )

    # predict_mesh_windowed_multipoles & accumulate_mesh_window_mas_out_cubes parity
    w_eff_1 = wf1 * wg1
    pred_mas = predict_mesh_windowed_multipoles(
        mps,
        k_in=w_auto1.k_in,
        renorm_weights=w_eff_1,
        ells=(0, 2, 4),
        ells_in=(0, 2, 4),
        raw_comb=w_eff_1,
        which="auto_1",
    )
    p_in_a1 = mps.get_theory_multipoles_kmu(
        w_auto1.k_in, ells=(0, 2, 4), nmu=mps.theory_nmu, which="auto_1"
    )["P_ell"]
    cubes_mas = accumulate_mesh_window_mas_out_cubes(
        mps,
        w_auto1.k_in,
        renorm_weights=w_eff_1,
        theory_ells=p_in_a1,
        ells=(0, 2, 4),
        ells_in=(0, 2, 4),
        raw_comb=w_eff_1,
    )
    for ell in (0, 2, 4):
        p1_mas, _, _ = bin_3d_to_1d(
            cubes_mas[ell], mps.k_mode, mps.k1dbins, weights=mps.k1dweights
        )
        np.testing.assert_allclose(
            p1_mas, pred_mas[ell], rtol=1e-11, atol=1e-11 * np.max(np.abs(pred_mas[0]))
        )

    # Negative control: monopole-only W_{ell,0} (old broken approximation)
    mps.window_ells_in = (0,)
    mps.run_window_matrix()
    mod_w_ell0 = {ell: v.copy() for ell, v in mps.model_multipoles["P_ell"].items()}
    mps.window_ells_in = None

    # auto_2 model
    mps.window_which = "auto_2"
    mps.run_window_matrix()
    mod_auto2 = {ell: v.copy() for ell, v in mps.model_multipoles["P_ell"].items()}

    # cross models: wide_angle=False vs wide_angle=True (endpoint & firstpoint)
    mps.window_which = "cross"
    mps.window_ells = (0, 1, 2, 4)
    mps.wide_angle = False
    mps.run_window_matrix()
    mod_cross_nowa = {ell: v.copy() for ell, v in mps.model_multipoles["P_ell"].items()}
    mps.wide_angle = True
    mps.run_window_matrix()
    mod_cross_wa_ep = {
        ell: v.copy() for ell, v in mps.model_multipoles["P_ell"].items()
    }
    mps.los = "firstpoint"
    mps.run_window_matrix()
    mod_cross_wa_fp = {
        ell: v.copy() for ell, v in mps.model_multipoles["P_ell"].items()
    }
    mps.los = "endpoint"

    # Measure 24 local-LOS LPP Kaiser realizations (same seeds for positive & negative controls)
    acc_a1 = {ell: [] for ell in (0, 2, 4)}
    acc_a1_global = {ell: [] for ell in (0, 2, 4)}
    acc_a2 = {ell: [] for ell in (0, 2, 4)}
    acc_cr_ep = {ell: [] for ell in (0, 1, 2, 4)}
    acc_cr_fp = {ell: [] for ell in (0, 1, 2, 4)}

    for seed in range(n_seed):
        dm = generate_gaussian_field(box_ndim, box_len, pm_3d, 700 + seed)
        dm_k = np.fft.rfftn(dm)
        d_rsd = np.zeros(box_ndim, dtype=float)
        for i, j, k_ij, mult in khat_pairs:
            d_rsd += (mult * xhat[i] * xhat[j]) * np.fft.irfftn(
                k_ij * dm_k, s=box_ndim, axes=(0, 1, 2)
            )
        f1 = t_hi_true * wf1 * (b1_true * dm + f_true * d_rsd)
        f2 = wf2 * (b2_true * dm + f_true * d_rsd)

        mps.field_1 = f1
        mps.field_2 = f2
        mps.los = "endpoint"
        m_a1 = mps.measure_multipoles(
            which="auto_1",
            k1dbins=mps.k1dbins,
            ells=(0, 2, 4),
            k1dweights=mps.k1dweights,
        )
        m_a2 = mps.measure_multipoles(
            which="auto_2",
            k1dbins=mps.k1dbins,
            ells=(0, 2, 4),
            k1dweights=mps.k1dweights,
        )
        m_ce = mps.measure_multipoles(
            which="cross",
            k1dbins=mps.k1dbins,
            ells=(0, 1, 2, 4),
            k1dweights=mps.k1dweights,
        )
        mps.los = "firstpoint"
        m_cf = mps.measure_multipoles(
            which="cross",
            k1dbins=mps.k1dbins,
            ells=(0, 1, 2, 4),
            k1dweights=mps.k1dweights,
        )
        mps.los = "global"
        m_gl = mps.measure_multipoles(
            which="auto_1",
            k1dbins=mps.k1dbins,
            ells=(0, 2, 4),
            k1dweights=mps.k1dweights,
        )
        for ell in (0, 2, 4):
            acc_a1[ell].append(m_a1.P_ell[ell])
            acc_a1_global[ell].append(m_gl.P_ell[ell])
            acc_a2[ell].append(m_a2.P_ell[ell])
        for ell in (0, 1, 2, 4):
            acc_cr_ep[ell].append(m_ce.P_ell[ell])
            acc_cr_fp[ell].append(m_cf.P_ell[ell])

    def _cv_stats(samples, model):
        arr = np.asarray(samples, dtype=float)
        mean = np.mean(arr, axis=0)
        sem = np.std(arr, axis=0, ddof=1) / np.sqrt(arr.shape[0])
        pull = (mean - model) / sem
        return (
            mean,
            sem,
            pull,
            float(np.median(np.abs(pull))),
            float(np.mean(pull**2)),
        )

    # 1. Positive controls: auto_1, auto_2, cross (P0, P2, P4) close within cosmic variance
    a1_mean, a1_sem = {}, {}
    for ell in (0, 2, 4):
        m1, s1, _, med1, rchi1 = _cv_stats(acc_a1[ell], mod_auto1[ell])
        a1_mean[ell], a1_sem[ell] = m1, s1
        assert (
            med1 < 1.5 and rchi1 < 2.2
        ), f"auto_1 ell={ell}: med|pull|={med1:.2f}, chi2/dof={rchi1:.2f}"
        _, _, _, med2, rchi2 = _cv_stats(acc_a2[ell], mod_auto2[ell])
        assert (
            med2 < 1.5 and rchi2 < 2.2
        ), f"auto_2 ell={ell}: med|pull|={med2:.2f}, chi2/dof={rchi2:.2f}"
        _, _, _, medc, rchic = _cv_stats(acc_cr_ep[ell], mod_cross_wa_ep[ell])
        assert (
            medc < 1.5 and rchic < 2.2
        ), f"cross ell={ell}: med|pull|={medc:.2f}, chi2/dof={rchic:.2f}"

    # 2. Negative controls on the exact same 32 seeds must fail decisively!
    _, _, pull_w0_p2, _, _ = _cv_stats(acc_a1[2], mod_w_ell0[2])
    assert (
        float(np.sqrt(np.mean(pull_w0_p2**2))) > 6.0
    ), f"W_{{ell,0}} negative control did not fail P2 strongly: rms pull={np.sqrt(np.mean(pull_w0_p2**2)):.2f}"
    # Global-PP estimator vs Yamamoto on the exact same seeds (paired difference cancels
    # cosmic variance, isolating pure sky-curvature suppression of P2 even with mean LOS along +z)
    gl_diff = np.asarray(acc_a1_global[2]) - np.asarray(acc_a1[2])
    gl_diff_sem = np.std(gl_diff, axis=0, ddof=1) / np.sqrt(n_seed)
    paired_pull_gl = np.mean(gl_diff, axis=0) / gl_diff_sem
    assert float(np.sqrt(np.sum(paired_pull_gl**2))) > 9.0, (
        f"Global-PP curvature negative control too weak: combined paired SNR="
        f"{np.sqrt(np.sum(paired_pull_gl**2)):.2f}"
    )

    # 3. Asymmetric cross odd dipole P1: detected and opposite sign/profile between endpoint & firstpoint
    cr_ep_p1 = np.mean(acc_cr_ep[1], axis=0)
    cr_ep_p1_sem = np.std(acc_cr_ep[1], axis=0, ddof=1) / np.sqrt(n_seed)
    cr_fp_p1 = np.mean(acc_cr_fp[1], axis=0)
    assert float(np.sqrt(np.sum((cr_ep_p1 / cr_ep_p1_sem) ** 2))) > 3.0
    assert not np.allclose(mod_cross_wa_ep[1], mod_cross_wa_fp[1], rtol=0.1)
    chi2_p1_nowa = float(np.sum(((cr_ep_p1 - mod_cross_nowa[1]) / cr_ep_p1_sem) ** 2))
    chi2_p1_wa = float(np.sum(((cr_ep_p1 - mod_cross_wa_ep[1]) / cr_ep_p1_sem) ** 2))
    assert chi2_p1_wa < chi2_p1_nowa + 1e-6 or chi2_p1_wa / len(cr_ep_p1) < 2.2

    # 4. Physical parameter recovery: break (T_HI, b_1) degeneracy using P0 + P2 without rebuilding W
    mps.los = "endpoint"
    mps.window_which = "auto_1"
    mps.window_ells = (0, 2, 4)
    mps.wide_angle = False
    mps.set_window_matrix(w_auto1)
    mps._window_stale = False
    w_obj_id = id(mps._window_matrix_obj)

    def _chi2(theta):
        t_val, b_val = float(theta[0]), float(theta[1])
        if t_val <= 0.01 or b_val <= 0.05:
            return 1e12
        mps.mean_amp_1 = t_val
        mps.tracer_bias_1 = b_val
        pred = mps.model_multipoles["P_ell"]
        return float(
            np.sum(((a1_mean[0] - pred[0]) / a1_sem[0]) ** 2)
            + np.sum(((a1_mean[2] - pred[2]) / a1_sem[2]) ** 2)
        )

    res = minimize(_chi2, x0=np.array([0.18, 1.0]), method="Nelder-Mead")
    assert res.success
    assert id(mps._window_matrix_obj) == w_obj_id  # W never rebuilt!
    # Fisher 1-sigma uncertainties from finite differences around truth
    eps = 1e-3
    J = np.zeros((2 * len(a1_mean[0]), 2), dtype=float)
    for col, (dt, db) in enumerate(((eps, 0.0), (0.0, eps))):
        mps.mean_amp_1 = t_hi_true + dt
        mps.tracer_bias_1 = b1_true + db
        pp = mps.model_multipoles["P_ell"]
        mps.mean_amp_1 = t_hi_true - dt
        mps.tracer_bias_1 = b1_true - db
        pm = mps.model_multipoles["P_ell"]
        J[:, col] = np.concatenate(
            [
                (pp[0] - pm[0]) / (2 * eps * a1_sem[0]),
                (pp[2] - pm[2]) / (2 * eps * a1_sem[2]),
            ]
        )
    cov_theta = np.linalg.inv(J.T @ J)
    sig_t, sig_b = np.sqrt(np.diag(cov_theta))
    assert (
        abs(res.x[0] - t_hi_true) < 2.5 * sig_t
    ), f"T_HI fit {res.x[0]:.4f} vs {t_hi_true} (1sig={sig_t:.4f})"
    assert (
        abs(res.x[1] - b1_true) < 2.5 * sig_b
    ), f"b_1 fit {res.x[1]:.4f} vs {b1_true} (1sig={sig_b:.4f})"


def test_worker_protocol_cubes_fallback_and_property_contracts(caplog):
    """Covers column-parallel workers (use_worker_object=False/True, mesh/cubes/smooth),
    3D-cubes-only model_multipoles fallback & stale warnings, raw window matrix,
    property getters/setters, _mas_particle_mass, _inner_mode_scale, and guards."""
    import meer21cm.multipole as mp_mod
    from meer21cm.multipole import (
        init_window_column_worker,
        run_model_cube_column,
        run_window_column,
    )
    from meer21cm.util import redshift_to_freq

    ndim = (10, 10, 10)
    blen = (120.0, 120.0, 120.0)
    wf1 = np.ones(ndim, dtype=float)
    wf1[0, :, :] = 0.4
    mps = _make_mps(
        field_1=np.ones(ndim, dtype="f8"),
        field_2=np.ones(ndim, dtype="f8"),
        box_len=blen,
        weights_field_1=wf1,
        weights_grid_1=None,
        tracer_bias_1=1.3,
        tracer_bias_2=1.8,
        kaiser_rsd=True,
        window="mesh",
        window_ells=(0, 2),
        n_k_in=10,
        wide_angle=True,
        los="endpoint",
        los_observer=np.array([-60.0, -60.0, 250.0]),
    )
    mps.k1dbins = np.linspace(0.05, 0.22, 4)
    mps.k1dweights = np.ones_like(mps.k_mode, dtype=float)
    mps.k1dweights[0, 0, 0] = 0.0

    # weights_field_1-only branch (weights_grid_1=None)
    np.testing.assert_allclose(mps._effective_weights_for_tracer(1), wf1)
    with pytest.raises(ValueError, match="tracer must be"):
        mps._effective_weights_for_tracer(3)
    with pytest.raises(ValueError, match="which must be"):
        mps._window_weight_pair("bogus")
    with pytest.raises(ValueError, match="which must be"):
        mps._model_amp_scale("bogus")

    # model_multipole_power_3d before build logs warning & returns None
    with caplog.at_level(logging.WARNING, logger="meer21cm.multipole"):
        assert mps.model_multipole_power_3d(0) is None
    assert "3D model cubes have not been built" in caplog.text

    # 3D-cubes-only fallback in model_multipoles (no window_matrix built) + stale warnings
    cubes_ref = mps.run_model_power_3d()
    res_cubes = mps.model_multipoles
    assert res_cubes["from_cubes"] is True
    assert set(res_cubes["P_ell"].keys()) == {0, 2}
    mps.tracer_bias_1 = 1.6  # marks 3D cubes stale
    assert mps._model_power_3d_stale is True
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="meer21cm.multipole"):
        _ = mps.model_multipole_power_3d(0)
        _ = mps.model_multipoles
    assert "stale" in caplog.text.lower()
    mps.tracer_bias_1 = 1.3

    # Serial vs column-parallel worker protocol (use_worker_object=False AND True, with wide_angle=True)
    mat_ser = mps.run_window_matrix()
    w_args = mps.get_arg_list_for_window_columns(n_chunks=3)
    parts_ser = [run_window_column(kw, cols) for kw, cols in w_args]
    mat_par = mps.accumulate_window_columns(parts_ser)
    np.testing.assert_allclose(mat_par.matrix, mat_ser.matrix, rtol=1e-12, atol=1e-12)

    # use_worker_object=True for both mesh & cubes (plus uninitialized worker error & bad kind error)
    saved_worker = mp_mod._WINDOW_WORKER
    try:
        mp_mod._WINDOW_WORKER = None
        with pytest.raises(RuntimeError, match="init_window_column_worker"):
            run_window_column({"use_worker_object": True, "kind": "mesh"}, [0])
        init_window_column_worker(mps)
        wo_parts = [
            run_window_column({"use_worker_object": True, "kind": "mesh"}, cols)
            for _, cols in w_args
        ]
        mat_wo = mps.accumulate_window_columns(wo_parts)
        np.testing.assert_allclose(
            mat_wo.matrix, mat_ser.matrix, rtol=1e-12, atol=1e-12
        )

        c_args = mps.get_arg_list_for_model_cubes(n_chunks=2)
        c_wo_parts = [
            run_model_cube_column({"use_worker_object": True, "kind": "cubes"}, cols)
            for _, cols in c_args
        ]
        cubes_wo = mps.accumulate_model_cubes(c_wo_parts)
        for ell in (0, 2):
            np.testing.assert_allclose(
                cubes_wo[ell], cubes_ref[ell], rtol=1e-12, atol=1e-12
            )
        with pytest.raises(ValueError, match="unsupported window kind"):
            run_window_column({"kind": "invalid"}, [0])
    finally:
        mp_mod._WINDOW_WORKER = saved_worker

    # set_window_matrix(raw_ndarray) branch
    raw_w = np.eye(2 * (len(mps.k1dbins) - 1), 2 * len(mat_ser.k_in))
    mps.set_window_matrix(raw_w)
    assert mps._window_matrix_obj is None
    np.testing.assert_array_equal(mps.window_matrix, raw_w)

    # mean_center_2=True warning on auto_2/cross
    mps.window_which = "auto_2"
    mps.mean_center_2 = True
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="meer21cm.multipole"):
        mps._mesh_operator_kwargs(k_in=mat_ser.k_in)
    assert "mean_center_2=True" in caplog.text
    mps.mean_center_2 = False

    # Smooth-window arg list & error guards
    mps.window_kind = "smooth"
    s_args = mps.get_arg_list_for_window_columns()
    assert len(s_args) == 1 and s_args[0][1] == 0
    with pytest.raises(ValueError, match="smooth window has no mesh columns"):
        mps._fill_window_columns(columns=[0])
    with pytest.raises(ValueError, match="mesh-window 3D bake"):
        mps.run_model_power_3d()
    with pytest.raises(ValueError, match="mesh-window bake"):
        mps.get_arg_list_for_model_cubes()
    mps.window_kind = "mesh"

    # Constructor & setter validation + all property getters
    with pytest.raises(ValueError, match="window must be"):
        MultipolePowerSpectrum(
            field_1=np.ones((4, 4, 4)), box_len=(40, 40, 40), window="bad"
        )
    with pytest.raises(ValueError, match="window_which must be"):
        MultipolePowerSpectrum(
            field_1=np.ones((4, 4, 4)), box_len=(40, 40, 40), window_which="bad"
        )
    with pytest.raises(ValueError, match="window must be"):
        mps.window_kind = "bad"
    with pytest.raises(ValueError, match="window_which must be"):
        mps.window_which = "bad"

    mps.window_ells_in = (0, 2)
    assert mps.window_ells_in == (0, 2)
    mps.window_ells_in = None
    assert mps.beam_n_mu == 4
    assert mps.beam_n_phi == 1
    assert mps.beam_at_theory_mode is True
    assert mps.beam_diag_correction is True
    assert mps.beam_diag_as_ratio is False
    assert mps.beam_at_output_mode is False
    assert mps.beam_ylm is False
    assert mps.beam_ylm_lmax == 2
    assert mps.window_taper_axes == ()
    assert mps.n_k_in == 10
    assert mps.theory_nmu == 64
    mps.theory_nmu = 32
    assert mps.theory_nmu == 32
    mps.n_k_in = 8
    assert mps.n_k_in == 8

    # Lightcone MultipolePowerSpectrum(init_box_from_map_data=True):
    # exercises _window_mode_scale(cross), _inner_mode_scale(has_resol=True), and _mas_particle_mass
    nu = np.linspace(redshift_to_freq(0.58), redshift_to_freq(0.46), 10)
    mps_lc = MultipolePowerSpectrum(
        nu=nu,
        ra_range=(145.0, 155.0),
        dec_range=(-4.0, 4.0),
        hp_nside=32,
        downres_factor_transverse=2.5,
        downres_factor_radial=2.5,
        box_buffkick=60.0,
        flat_sky=False,
        precision=True,
        init_box_from_map_data=True,
    )
    assert mps_lc.box_ndim is not None and len(mps_lc.box_ndim) == 3
    mps_lc.has_resol = True
    s_a1 = mps_lc._window_mode_scale("auto_1")
    s_cr = mps_lc._window_mode_scale("cross")
    assert s_a1 is not None and s_cr is not None
    np.testing.assert_allclose(s_cr, np.sqrt(np.clip(s_a1, 0.0, None)), rtol=1e-14)
    w_mas2 = fourier_window_for_assignment(mps_lc.box_ndim, mps_lc.grid_scheme) ** 2
    np.testing.assert_allclose(mps_lc._inner_mode_scale(), w_mas2 * s_a1, rtol=1e-14)

    # _mas_particle_mass: uniform w_HI -> None; non-uniform w_HI -> 1D array of n_cell
    mps_lc.w_HI = mps_lc.W_HI.astype(float)
    assert mps_lc._mas_particle_mass() is None
    w_nonunif = (
        mps_lc.W_HI.astype(float) * np.linspace(0.5, 1.5, mps_lc.nu.size)[None, :]
    )
    mps_lc.w_HI = w_nonunif
    pmass = mps_lc._mas_particle_mass()
    assert pmass is not None and pmass.shape == (mps_lc.pix_coor_in_box.shape[0],)
    # Missing k1dbins guard
    with pytest.raises(ValueError, match="k1dbins is required"):
        mps_lc._resolve_k_in()

    # field_1=None + box_ndim init, unbuilt model_multipoles -> None,
    # and from_power_spectrum explicit los + field_mean_1 forwarding
    mps_empty = MultipolePowerSpectrum(box_ndim=(4, 4, 4), box_len=(40.0, 40.0, 40.0))
    assert mps_empty.field_1.shape == (4, 4, 4)
    assert mps_empty.model_multipoles is None
    mps_empty.field_mean_1 = 2.5
    mps_copy = MultipolePowerSpectrum.from_power_spectrum(mps_empty, los="firstpoint")
    assert mps_copy.los == "firstpoint"
    assert mps_copy.field_mean_1 == pytest.approx(2.5)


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
