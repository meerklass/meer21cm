"""
Unit tests for the exact mesh-level (FFT) window.

``build_mesh_window_matrix`` replaces the smooth (Hankel/Wigner) continuous
layer of the window formalism with the estimator's own mesh response, so the
windowed multipoles are exact for **any** LOS — including the varying
``n̂(x)`` of a true lightcone observer, where the discrete-μ projector is
out of validity (the 1/d expansion diverges).

Checks:

1. the matrix equals the direct full-grid convolution model
   (piecewise theory on the k_in shells) — implementation accuracy;
2. a far observer reduces the mesh matrix to the discrete-μ model
   ``(2ℓ+1)L_ℓ(k̂·n̂_ref)|w̃|²`` (the Y_ℓm machinery vs an independent
   Legendre binning), and the monopole is n̂-independent while P2/P4 are not;
3. end-to-end: the **true-observer** Yamamoto estimator of a windowed
   Gaussian field agrees with the mesh model within the seed scatter
   (median |Δ/σ| ≤ 2 for P0, P2 and P4) — the accuracy the mesh window is
   built for.
"""

import numpy as np
import pytest

from meer21cm.estimator import FieldPowerSpectrum
from meer21cm.mock import generate_gaussian_field
from meer21cm.power_ops import bin_3d_to_1d, power_weights_renorm
from meer21cm.window import (
    build_mesh_window_matrix,
    _bin_lag_phases,
    _extend_hermitian_z,
    _map_cell_stencils,
    _mode_index_grids,
    _pair_lag_scalars,
    map_sampling_shot_diagonal,
)
from meer21cm.spherical import get_real_Ylm, unit_khat_from_k_vec
from meer21cm.util import get_nd_slicer

ELLS = (0, 2, 4)
BOX_LEN = (200.0, 200.0, 200.0)
BOX_NDIM = (48, 48, 48)
N_K_IN = 40
N_SEED = 16


def _theory_grid(k_mode, k0=0.05, amp=1.0e4, index=1.5):
    """Isotropic power-law theory on the rFFT grid."""
    k = np.asarray(k_mode, dtype=float)
    p = np.zeros_like(k)
    p[k > 0] = amp * (k[k > 0] / k0) ** (-index)
    return p


def _mask(box_ndim, box_len, sigma_perp=60.0, sigma_para=40.0):
    """Anisotropic ellipsoidal Gaussian selection (deterministic)."""
    ndim = np.asarray(box_ndim, int)
    resol = np.asarray(box_len, float) / ndim
    x = (np.arange(ndim[0]) + 0.5) * resol[0] - box_len[0] / 2
    y = (np.arange(ndim[1]) + 0.5) * resol[1] - box_len[1] / 2
    z = (np.arange(ndim[2]) + 0.5) * resol[2] - box_len[2] / 2
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    return np.exp(
        -0.5
        * (
            xx**2 / sigma_perp**2
            + yy**2 / sigma_perp**2
            + zz**2 / sigma_para**2
        )
    )


def _configure_bins(fps, k_hi=0.18):
    k_nyq = np.asarray(fps.k_nyquist, dtype=float)
    slicer = get_nd_slicer()
    w = np.ones_like(fps.k_mode, dtype=float)
    for i in range(3):
        w = w * (np.abs(fps.k_vec[i])[slicer[i]] <= 0.5 * k_nyq[i])
    w[0, 0, 0] = 0.0
    fps.k1dweights = w
    # start above the box fundamental (2π/L = 0.0314) so every bin has modes
    fps.k1dbins = np.linspace(0.035, k_hi, 10)
    return fps


_CACHED_BOX_K_MODE = None


def _box_k_mode():
    global _CACHED_BOX_K_MODE
    if _CACHED_BOX_K_MODE is None:
        _CACHED_BOX_K_MODE = np.asarray(
            FieldPowerSpectrum(
                np.zeros(BOX_NDIM, dtype="f4"),
                BOX_LEN,
                _skip_specification=True,
            ).k_mode,
            dtype=float,
        )
    return _CACHED_BOX_K_MODE


def _make_fps(seed, weights, los_observer, n_seed=None):
    """A windowed Gaussian realisation with the given observer."""
    k_mode = _box_k_mode()
    if n_seed is None:
        n_seed = seed
    field = generate_gaussian_field(
        BOX_NDIM, BOX_LEN, _theory_grid(k_mode), int(n_seed)
    )
    fps = FieldPowerSpectrum(
        field,
        BOX_LEN,
        weights_1=weights,
        los="endpoint",
        los_observer=los_observer,
        _skip_specification=True,
    )
    return _configure_bins(fps)


@pytest.fixture(scope="module")
def mesh_plain_true_obs():
    """Shared read-only (fps, weights, k_in, mat) for the 48^3 true-observer box."""
    weights = _mask(BOX_NDIM, BOX_LEN)
    fps = _make_fps(0, weights, _true_observer())
    k_in = np.geomspace(0.012, 0.16, N_K_IN)
    mat = build_mesh_window_matrix(
        fps, k_in, ells=ELLS, weights=weights, mode_scale=None
    )
    return fps, weights, k_in, mat


@pytest.fixture(scope="module")
def mesh_plain_far_obs():
    """Shared read-only (fps, weights, k_in, mat) for the 48^3 far-observer box."""
    weights = _mask(BOX_NDIM, BOX_LEN)
    fps = _make_fps(0, weights, _far_observer())
    k_in = np.geomspace(0.012, 0.16, N_K_IN)
    mat = build_mesh_window_matrix(
        fps, k_in, ells=ELLS, weights=weights, mode_scale=None
    )
    return fps, weights, k_in, mat


def _bin(fps, p3d):
    """Estimator-style |k|-shell binning with the fps k1dweights."""
    p1d, _, _ = bin_3d_to_1d(
        p3d[None],
        np.asarray(fps.k_mode),
        fps.k1dbins,
        vectorize=True,
        weights=fps.k1dweights,
    )
    return np.asarray(p1d, float)[0]


def _direct_mesh_model(fps, weights, k_in, theory_nodes, out_mode_scale=None):
    """Reference: bin[4πR Re Σ_m Y_ℓm(k̂) (FFT[wY_ℓm(n̂)]FFT[w]* ⊛ t·P_pw)].

    ``P_pw`` is the piecewise-constant theory on the k_in Voronoi shells, so
    the matrix apply (columns = unit-shell responses) must equal this
    exactly.  Uses full ``np.fft.fftn`` (not an rFFT Hermitian extension) so
    the reference is independent of ``_extend_hermitian_z``.
    """
    R = float(power_weights_renorm(weights, weights))
    n_grid = int(np.prod(np.asarray(weights).shape))
    w = np.asarray(weights, dtype=float)
    shape = w.shape
    w_full = np.fft.fftn(w, norm="forward")
    k_mode = np.asarray(fps.k_mode, dtype=float).ravel()
    edges = np.concatenate(([0.0], 0.5 * (k_in[:-1] + k_in[1:]), [np.inf]))
    # piecewise theory on the rFFT grid, then Hermitian-extend via full FFT
    # of an even real array built on the full grid
    nz = shape[2] // 2 + 1
    p_pw = np.zeros((shape[0], shape[1], nz), dtype=float)
    for j in range(len(k_in)):
        sel = (k_mode >= edges[j]) & (k_mode < edges[j + 1])
        p_pw.ravel()[sel] = theory_nodes[j]
    p_full = np.zeros(shape)
    p_full[..., :nz] = p_pw
    # isotropic |k|-shell: even under k -> -k, so z-flip alone is exact
    p_full[..., nz:] = np.flip(p_pw[..., 1 : shape[2] - nz + 1], axis=-1)
    xi_p = np.fft.ifftn(p_full)
    khat = unit_khat_from_k_vec(fps.k_vec)
    xhat = fps.los_xhat
    out = {}
    for ell in ELLS:
        cube = np.zeros((shape[0], shape[1], nz), dtype=complex)
        for m in range(-ell, ell + 1):
            ylm = get_real_Ylm(ell, m)
            c_full = np.fft.fftn(w * ylm(*xhat), norm="forward") * np.conj(w_full)
            conv = np.fft.fftn(np.fft.ifftn(c_full) * xi_p) * n_grid
            cube = cube + ylm(*khat) * conv[..., :nz]
        p3d = 4.0 * np.pi * R * np.real(cube)
        if out_mode_scale is not None:
            p3d = p3d * np.asarray(out_mode_scale, dtype=float)
        out[int(ell)] = _bin(fps, p3d)
    return out


def _far_observer():
    return np.array([-BOX_LEN[0] / 2, -BOX_LEN[1] / 2, 1.0e7], dtype=float)


def _true_observer():
    return np.array([-BOX_LEN[0] / 2, -BOX_LEN[1] / 2, 150.0], dtype=float)


def _asymmetric_mask(box_ndim, box_len):
    """Selection that is NOT centro-symmetric under (x,y) -> (-x,-y)."""
    base = _mask(box_ndim, box_len, sigma_perp=50.0, sigma_para=35.0)
    ndim = np.asarray(box_ndim, int)
    resol = np.asarray(box_len, float) / ndim
    x = (np.arange(ndim[0]) + 0.5) * resol[0] - box_len[0] / 2
    y = (np.arange(ndim[1]) + 0.5) * resol[1] - box_len[1] / 2
    z = (np.arange(ndim[2]) + 0.5) * resol[2] - box_len[2] / 2
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    # offset Gaussian blob + an x-wedge
    blob = np.exp(
        -0.5
        * (
            (xx - 40.0) ** 2 / 25.0**2
            + (yy + 30.0) ** 2 / 20.0**2
            + zz**2 / 30.0**2
        )
    )
    wedge = np.clip(0.5 + 0.5 * np.tanh(xx / 15.0), 0.05, 1.0)
    return base * (0.4 + 0.6 * blob) * wedge


# ---------------------------------------------------------------------------
# 0. Hermitian extension correctness
# ---------------------------------------------------------------------------


def test_extend_hermitian_z_matches_fftn():
    """_extend_hermitian_z(rfftn(a), a.shape) must equal fftn(a)."""
    rng = np.random.default_rng(0)
    for shape in [(16, 16, 16), (15, 17, 18), (32, 24, 20)]:
        a = rng.standard_normal(shape)
        a[:3, 5:8, :] *= 3.0
        a[:, :2, :4] += 1.0
        ref = np.fft.fftn(a)
        got = _extend_hermitian_z(np.fft.rfftn(a), shape)
        assert np.allclose(got, ref, rtol=1e-12, atol=1e-12 * np.max(np.abs(ref))), (
            f"shape={shape}: max rel err "
            f"{np.max(np.abs(got - ref) / np.maximum(np.abs(ref), 1e-30)):.3e}"
        )


# ---------------------------------------------------------------------------
# 1. Implementation accuracy: matrix == direct convolution
# ---------------------------------------------------------------------------


def test_mesh_window_matrix_matches_direct_convolution(mesh_plain_true_obs):
    fps, weights, k_in, mat = mesh_plain_true_obs
    theory_nodes = _theory_grid(k_in)
    model = mat.apply({0: theory_nodes})
    direct = _direct_mesh_model(fps, weights, k_in, theory_nodes)
    for ell in ELLS:
        assert np.allclose(
            model[ell], direct[ell], rtol=1e-8, atol=1e-8 * np.max(np.abs(direct[ell]))
        ), f"ell={ell}: matrix != direct convolution"
    assert mat.ells_in == (0,)


def test_mesh_window_matrix_matches_direct_convolution_asymmetric_window():
    """Same as above, but with a non-centro-symmetric window and an off-z
    observer — exercises the (x,y)->(-x,-y) part of the Hermitian extension.
    """
    weights = _asymmetric_mask(BOX_NDIM, BOX_LEN)
    observer = np.array([-80.0, 60.0, 120.0], dtype=float)
    fps = _make_fps(0, weights, observer)
    k_in = np.geomspace(0.012, 0.16, N_K_IN)
    theory_nodes = _theory_grid(k_in)
    mat = build_mesh_window_matrix(
        fps, k_in, ells=ELLS, weights=weights, mode_scale=None
    )
    model = mat.apply({0: theory_nodes})
    direct = _direct_mesh_model(fps, weights, k_in, theory_nodes)
    for ell in ELLS:
        assert np.allclose(
            model[ell], direct[ell], rtol=1e-8, atol=1e-8 * np.max(np.abs(direct[ell]))
        ), f"ell={ell}: asymmetric matrix != direct convolution"


def test_mesh_window_out_mode_scale_identity_matches_default():
    """out_mode_scale=1 and deconvolve_mas=False must match the default API."""
    weights = _mask(BOX_NDIM, BOX_LEN)
    fps = _make_fps(0, weights, _true_observer())
    k_in = np.geomspace(0.012, 0.16, N_K_IN)
    theory_nodes = _theory_grid(k_in)
    rng = np.random.default_rng(1)
    ms = 0.6 + 0.4 * rng.random(fps.k_mode.shape)
    ref = build_mesh_window_matrix(fps, k_in, ells=ELLS, weights=weights, mode_scale=ms)
    got = build_mesh_window_matrix(
        fps,
        k_in,
        ells=ELLS,
        weights=weights,
        mode_scale=ms,
        out_mode_scale=np.ones_like(ms),
        deconvolve_mas=False,
    )
    assert np.allclose(
        got.matrix, ref.matrix, rtol=1e-12, atol=1e-12 * np.max(np.abs(ref.matrix))
    )


# ---------------------------------------------------------------------------
# 2. Far-observer limit: reduces to the discrete-μ model; n̂-independence
# ---------------------------------------------------------------------------


def test_mesh_window_far_observer_matches_discrete_mu(mesh_plain_far_obs):
    """Far observer: the mesh cube is (2ℓ+1)L_ℓ(k̂·n̂_ref)|w̃|², so the
    binned result must equal the discrete-μ binning of the scalar window."""
    from scipy.special import eval_legendre

    fps, weights, k_in, mat = mesh_plain_far_obs
    theory_nodes = _theory_grid(k_in)
    model = mat.apply({0: theory_nodes})

    # discrete-μ reference: R bin[(2ℓ+1)L_ℓ(μ_n) (|w̃|² ⊛ P_pw)]
    # |w̃|² from full FFT so the reference does not use _extend_hermitian_z
    R = float(power_weights_renorm(weights, weights))
    n_grid = int(np.prod(np.asarray(weights).shape))
    w = np.asarray(weights, dtype=float)
    shape = w.shape
    w_full = np.fft.fftn(w, norm="forward")
    a_full = np.abs(w_full) ** 2
    nz = shape[2] // 2 + 1
    k_mode = np.asarray(fps.k_mode, dtype=float).ravel()
    edges = np.concatenate(([0.0], 0.5 * (k_in[:-1] + k_in[1:]), [np.inf]))
    p_pw = np.zeros((shape[0], shape[1], nz), dtype=float)
    for j in range(len(k_in)):
        sel = (k_mode >= edges[j]) & (k_mode < edges[j + 1])
        p_pw.ravel()[sel] = theory_nodes[j]
    p_full = np.zeros(shape)
    p_full[..., :nz] = p_pw
    p_full[..., nz:] = np.flip(p_pw[..., 1 : shape[2] - nz + 1], axis=-1)
    conv = np.fft.fftn(np.fft.ifftn(a_full) * np.fft.ifftn(p_full)) * n_grid
    conv = R * np.real(conv)[..., :nz]
    mu = np.asarray(fps.mu_mode, dtype=float)
    ref = {}
    for ell in ELLS:
        f = (2 * ell + 1) * eval_legendre(ell, mu)
        ref[int(ell)] = _bin(fps, conv * f)
    for ell in ELLS:
        assert np.allclose(
            model[ell], ref[ell], rtol=1e-6, atol=1e-6 * np.max(np.abs(ref[ell]))
        ), f"ell={ell}: far-observer mesh != discrete-μ"


def test_mesh_window_monopole_is_los_independent(
    mesh_plain_true_obs, mesh_plain_far_obs
):
    _, _, k_in, mat_true = mesh_plain_true_obs
    _, _, _, mat_far = mesh_plain_far_obs
    theory_nodes = _theory_grid(k_in)

    m_true = mat_true.apply({0: theory_nodes})
    m_far = mat_far.apply({0: theory_nodes})

    # the monopole is n̂-independent (|F0|² does not involve n̂) ...
    assert np.allclose(
        m_true[0], m_far[0], rtol=1e-10, atol=1e-10 * np.max(np.abs(m_far[0]))
    )
    # ... while the quadrupole/hexadecapole carry the wide-angle structure
    assert not np.allclose(m_true[2], m_far[2], rtol=1e-3)
    assert not np.allclose(m_true[4], m_far[4], rtol=1e-3)


# ---------------------------------------------------------------------------
# 3. End-to-end: true-observer Yamamoto vs the mesh model, within the noise
# ---------------------------------------------------------------------------


def test_mesh_window_true_observer_p2p4_within_noise(mesh_plain_true_obs):
    """The mesh window must predict the true-observer Yamamoto multipoles of
    a windowed isotropic field within the seed scatter (median |Δ/σ| ≤ 2)."""
    _, weights, k_in, mat = mesh_plain_true_obs
    theory_nodes = _theory_grid(k_in)
    model = mat.apply({0: theory_nodes})

    data = {ell: [] for ell in ELLS}
    for seed in range(N_SEED):
        fps = _make_fps(seed, weights, _true_observer(), n_seed=seed)
        meas = fps.measure_multipoles(
            which="auto_1",
            k1dbins=fps.k1dbins,
            ells=ELLS,
            k1dweights=fps.k1dweights,
        )
        for ell in ELLS:
            data[ell].append(np.asarray(meas.P_ell[ell], dtype=float))

    for ell in ELLS:
        stack = np.stack(data[ell], axis=0)
        mean = np.nanmean(stack, axis=0)
        sem = np.nanstd(stack, axis=0, ddof=1) / np.sqrt(N_SEED)
        dsig = (mean - model[ell]) / np.where(sem > 0, sem, np.nan)
        finite = np.isfinite(dsig)
        assert finite.any()
        median = float(np.nanmedian(np.abs(dsig[finite])))
        assert median <= 2.0, (
            f"ell={ell}: median |data-model|/sigma = {median:.2f} > 2 "
            f"(model under-predicts the true-observer multipoles)"
        )
        # signal sanity: the quadrupole/hexadecapole are non-trivial here
        assert np.median(np.abs(mean[2])) > 0.05 * np.median(np.abs(mean[0]))


# ---------------------------------------------------------------------------
# 4. Map-sampling shot diagonal (exact per-cell b=b' term)
# ---------------------------------------------------------------------------


def _shot_fps(seed=0):
    """A FieldPowerSpectrum with the map-cell geometry attached (what the
    lightcone chain provides: pix_coor_in_box + grid_scheme)."""
    fps = _make_fps(seed, _mask(BOX_NDIM, BOX_LEN), _true_observer())
    rng = np.random.default_rng(11)
    n_cell = 600
    fps.grid_scheme = "cic"
    fps.pix_coor_in_box = rng.uniform([0.0, 0.0, 0.0], list(BOX_LEN), size=(n_cell, 3))
    return fps


def test_shot_diagonal_matches_direct_per_cell():
    """The per-lag stencil reconstruction of the b=b' diagonal equals the
    direct per-cell sum Σ_b m_b² |W_b(k)|² (machine precision)."""
    fps = _shot_fps()
    rng = np.random.default_rng(5)
    n_cell = fps.pix_coor_in_box.shape[0]
    m2 = rng.uniform(0.0, 2.0, n_cell)

    w, idx3 = _map_cell_stencils(fps)
    lags, B = _pair_lag_scalars(w, idx3, m2)
    valid = np.all(idx3 >= 0, axis=2)
    box_ndim = np.asarray(BOX_NDIM, dtype=int)
    Nx, Ny, Nz = box_ndim
    modes = [(3, 5, 2), (10, 7, 6), (23, 3, 9), (11, 11, 10)]

    for i, j, k in modes:
        # direct: |Σ_j w_j e^{-2πi idx.n/N}|² per cell, summed with m²
        ph = np.exp(
            -2.0j
            * np.pi
            * (idx3[:, :, 0] * i / Nx + idx3[:, :, 1] * j / Ny + idx3[:, :, 2] * k / Nz)
        )
        Wb = np.where(valid, w * ph, 0.0).sum(axis=1)
        direct = float(np.sum(m2 * np.abs(Wb) ** 2))
        # lag reconstruction: Σ_d B_d e^{-2πi d.n/N}
        ph_lag = np.exp(
            -2.0j
            * np.pi
            * (lags[:, 0] * i / Nx + lags[:, 1] * j / Ny + lags[:, 2] * k / Nz)
        )
        lag = float(np.sum(B * ph_lag).real)
        assert np.isclose(
            lag, direct, rtol=1e-12, atol=1e-12 * direct
        ), f"mode {(i, j, k)}: lag {lag:.6g} != direct {direct:.6g}"


def test_shot_offset_matches_helper(mesh_plain_true_obs):
    """The mesh matrix with map_m2: the P0 rows subtract the model's own
    diagonal per column and apply() adds the data's diagonal as an offset."""
    _, weights, k_in, mat_plain = mesh_plain_true_obs
    fps = _shot_fps()
    rng = np.random.default_rng(7)
    n_cell = fps.pix_coor_in_box.shape[0]
    m2 = rng.uniform(0.0, 2.0, n_cell)
    theory_nodes = _theory_grid(k_in)

    mat_shot = build_mesh_window_matrix(
        fps, k_in, ells=ELLS, weights=weights, mode_scale=None, map_m2=m2
    )
    # the correction is monopole-only: P2/P4 rows unchanged
    assert np.allclose(mat_shot.matrix[12:], mat_plain.matrix[12:])
    # P0 rows: plain − cols; apply() adds the offset
    shot = map_sampling_shot_diagonal(
        fps, weights=weights, mode_scale=None, map_m2=m2, k_in=k_in
    )
    n_out = len(fps.k1dbins) - 1
    diff = (mat_shot.matrix[0:n_out] - mat_plain.matrix[0:n_out]) @ theory_nodes
    expect = -(shot["cols"].T @ theory_nodes)
    assert np.allclose(diff, expect, rtol=1e-10, atol=1e-10 * np.max(np.abs(expect)))
    # apply: plain − cols@theory + offset == the corrected model
    model_shot = mat_shot.apply({0: theory_nodes})
    model_plain = mat_plain.apply({0: theory_nodes})
    assert np.allclose(
        model_shot[0],
        model_plain[0] + shot["offset"][0] - shot["cols"].T @ theory_nodes,
        rtol=1e-10,
        atol=1e-10 * np.max(np.abs(model_plain[0])),
    )
    # and P2/P4 are unchanged by the offset (monopole-only)
    for ell in (2, 4):
        assert np.allclose(model_shot[ell], model_plain[ell])


def test_ngp_raw_cell_comb_and_mas_out_api():
    """Library helpers assemble the preferred MAS-out mesh recipe."""
    from meer21cm.window import build_mesh_window_mas_out, ngp_raw_cell_comb

    fps = _shot_fps()
    comb = ngp_raw_cell_comb(fps)
    assert comb.shape == tuple(BOX_NDIM)
    assert float(comb.sum()) == pytest.approx(float(fps.pix_coor_in_box.shape[0]))

    k_in = np.geomspace(0.012, 0.16, N_K_IN)
    weights = _mask(BOX_NDIM, BOX_LEN)
    mat = build_mesh_window_mas_out(
        fps, k_in, renorm_weights=weights, ells=ELLS, raw_comb=weights
    )
    assert mat.matrix.shape[0] == len(ELLS) * (len(fps.k1dbins) - 1)


def test_map_sampling_mode_scale_level0():
    """Level-0 map sampling matches mean-sinc |S|^2."""
    from meer21cm.multipole_ops import map_sampling_mode_scale
    from meer21cm.power_ops import step_window_attenuation
    from meer21cm.util import get_nd_slicer

    weights = _mask(BOX_NDIM, BOX_LEN)
    fps = _make_fps(0, weights, _far_observer())
    fps.pix_resol_in_mpc = 5.0
    fps.los_resol_in_mpc = 4.0
    s = map_sampling_mode_scale(fps, z_resolved=False)
    slicer = get_nd_slicer()
    kx = np.asarray(fps.k_vec[0][slicer[0]], dtype=float)
    ky = np.asarray(fps.k_vec[1][slicer[1]], dtype=float)
    kz = np.asarray(fps.k_vec[2][slicer[2]], dtype=float)
    expect = (
        step_window_attenuation(kx, 5.0, p=2)
        * step_window_attenuation(ky, 5.0, p=2)
        * step_window_attenuation(kz, 4.0, p=2)
    )
    assert np.allclose(s, expect)


# ---------------------------------------------------------------------------
# 5. Extended-q path (Band 2 / Band 3) — additive, defaults unchanged
# ---------------------------------------------------------------------------


def test_cell_sampling_kernel_matches_radial_sinc():
    """Aligned cells + q ∥ n̂ recover sinc(q Δ_∥ / 2)."""
    from meer21cm.multipole_ops import cell_sampling_kernel
    from meer21cm.power_ops import step_window_attenuation

    n_cell = 32
    nhat = np.zeros((n_cell, 3))
    nhat[:, 2] = 1.0
    dperp = np.full(n_cell, 5.0)
    dpar = np.full(n_cell, 4.0)
    q_abs = 0.02
    s = cell_sampling_kernel((0.0, 0.0, 1.0), q_abs, nhat, dperp, dpar)
    expect = np.sqrt(step_window_attenuation(q_abs, 4.0, p=2))
    assert np.allclose(s, expect)
    # low-q |S|² vs level-0 radial factor
    t0 = step_window_attenuation(q_abs, 4.0, p=2)
    assert abs(float(np.mean(s**2)) / t0 - 1.0) < 1e-3


def test_cell_sampling_kernel_lowq_matches_level0_mean():
    """Angle-averaged |S_b|² tracks the survey-mean sinc at low q."""
    from meer21cm.multipole_ops import (
        cell_sampling_kernel_mu_rms,
        map_sampling_mode_scale,
    )

    weights = _mask(BOX_NDIM, BOX_LEN)
    fps = _make_fps(0, weights, _far_observer())
    fps.pix_resol_in_mpc = 5.0
    fps.los_resol_in_mpc = 4.0
    s0 = map_sampling_mode_scale(fps, z_resolved=False)
    k = np.asarray(fps.k_mode, dtype=float)
    low = (k > 0.035) & (k < 0.055)
    t_mean = float(np.mean(s0[low]))
    # isotropic cells with the same mean widths
    n_cell = 64
    dperp = np.full(n_cell, 5.0)
    dpar = np.full(n_cell, 4.0)
    q_abs = 0.045
    rms = cell_sampling_kernel_mu_rms(q_abs, dperp, dpar, nmu=16)
    assert abs(float(np.mean(rms**2)) / t_mean - 1.0) < 2e-3


# ---------------------------------------------------------------------------
# 6. Beam transfer at the output mode
# ---------------------------------------------------------------------------


def test_beam_out_mode_scale_box_frame_matches_gaussian_attenuation():
    """frame='box' is the legacy Gaussian B(k_perp)^2 on the box-frame k_perp."""
    from meer21cm.multipole_ops import beam_out_mode_scale
    from meer21cm.power_ops import gaussian_beam_attenuation
    from meer21cm.util import get_nd_slicer

    weights = _mask(BOX_NDIM, BOX_LEN)
    fps = _make_fps(0, weights, _far_observer())
    sigma = 12.0
    got = beam_out_mode_scale(fps, frame="box", sigma_beam_in_mpc=sigma)
    slicer = get_nd_slicer()
    kx = np.asarray(fps.k_vec[0][slicer[0]], dtype=float)
    ky = np.asarray(fps.k_vec[1][slicer[1]], dtype=float)
    kz = np.asarray(fps.k_vec[2][slicer[2]], dtype=float)
    expect = (
        gaussian_beam_attenuation(np.sqrt(kx**2 + ky**2 + 0.0 * kz), sigma) ** 2
    )
    assert np.allclose(got, expect)


def test_beam_ylm_decomposition_matches_cell_average():
    """Addition-theorem <B> equals the brute-force cell mean on a small set."""
    from meer21cm.multipole_ops import mean_gaussian_beam_on_modes
    from meer21cm.spherical import get_real_Ylm

    rng = np.random.default_rng(4)
    nhat = rng.normal(size=(48, 3))
    nhat = nhat / np.linalg.norm(nhat, axis=1)[:, None]
    sigma_ch = np.array([8.0, 10.0, 14.0])
    k_hat = np.array([0.3, 0.4, np.sqrt(1.0 - 0.3**2 - 0.4**2)])
    k_abs = 0.07
    mu = nhat @ k_hat
    brute = 0.0
    for sig in sigma_ch:
        brute += float(np.mean(np.exp(-0.5 * (k_abs * sig) ** 2 * (1.0 - mu**2))))
    brute /= len(sigma_ch)
    # single-mode arrays with the same broadcasting as the rFFT helpers
    k_abs_a = np.array([k_abs])
    khat_a = (np.array([k_hat[0]]), np.array([k_hat[1]]), np.array([k_hat[2]]))
    got = mean_gaussian_beam_on_modes(
        k_abs_a, khat_a, nhat, sigma_ch, coherent=True, ell_max=16, nmu=64
    )
    assert abs(float(got[0]) / brute - 1.0) < 2e-4
    del get_real_Ylm


def test_beam_cells_frame_reduces_to_box_frame_for_narrow_footprint():
    """Constant sigma and n̂ ≈ ẑ recovers the box-frame k_perp Gaussian."""
    from meer21cm.multipole_ops import (
        beam_out_mode_scale,
        mean_gaussian_beam_on_modes,
    )
    from meer21cm.power_ops import gaussian_beam_attenuation
    from meer21cm.spherical import unit_khat_from_k_vec
    from meer21cm.util import get_nd_slicer

    weights = _mask(BOX_NDIM, BOX_LEN)
    fps = _make_fps(0, weights, _far_observer())
    sigma = 10.0
    slicer = get_nd_slicer()
    kx = np.asarray(fps.k_vec[0][slicer[0]], dtype=float)
    ky = np.asarray(fps.k_vec[1][slicer[1]], dtype=float)
    kz = np.asarray(fps.k_vec[2][slicer[2]], dtype=float)
    k_abs = np.sqrt(kx**2 + ky**2 + kz**2)
    khat = unit_khat_from_k_vec(fps.k_vec)
    nhat = np.zeros((16, 3))
    nhat[:, 2] = 1.0
    mean_b = mean_gaussian_beam_on_modes(
        k_abs, khat, nhat, [sigma], coherent=True, ell_max=12, nmu=48
    )
    lvl0 = gaussian_beam_attenuation(np.sqrt(kx**2 + ky**2 + 0.0 * kz), sigma)
    # In-zone k of the coarse lightcone (k σ ≲ 1); high-k modes on this
    # periodic test box need a much larger L expansion.
    ok = (k_abs > 0.02) & (k_abs < 0.10)
    rel = np.abs(mean_b[ok] / np.maximum(lvl0[ok], 1.0e-12) - 1.0)
    assert float(np.median(rel)) < 5e-3
    # box-frame helper still matches the closed form
    assert np.allclose(
        beam_out_mode_scale(fps, frame="box", sigma_beam_in_mpc=sigma),
        lvl0**2,
    )


def test_mesh_window_beam_out_mode_scale_matches_direct():
    """Mesh matrix with a beam out_mode_scale equals the direct convolution."""
    weights = _mask(BOX_NDIM, BOX_LEN)
    fps = _make_fps(0, weights, _true_observer())
    k_in = np.geomspace(0.012, 0.16, N_K_IN)
    theory_nodes = _theory_grid(k_in)
    from meer21cm.power_ops import gaussian_beam_attenuation
    from meer21cm.util import get_nd_slicer

    slicer = get_nd_slicer()
    kx = np.asarray(fps.k_vec[0][slicer[0]], dtype=float)
    ky = np.asarray(fps.k_vec[1][slicer[1]], dtype=float)
    kz = np.asarray(fps.k_vec[2][slicer[2]], dtype=float)
    beam = gaussian_beam_attenuation(np.sqrt(kx**2 + ky**2 + 0.0 * kz), 15.0) ** 2
    mat = build_mesh_window_matrix(
        fps, k_in, ells=ELLS, weights=weights, out_mode_scale=beam
    )
    model = mat.apply({0: theory_nodes})
    direct = _direct_mesh_model(fps, weights, k_in, theory_nodes, out_mode_scale=beam)
    for ell in ELLS:
        assert np.allclose(
            model[ell], direct[ell], rtol=1e-8, atol=1e-8 * np.max(np.abs(direct[ell]))
        ), f"ell={ell}: beam out_mode_scale matrix != direct"


def test_mean_beam_amplitude_on_cells_matches_direct():
    """Y_LM cell amplitude equals the brute-force Gaussian at one mode."""
    from meer21cm.multipole_ops import mean_beam_amplitude_on_cells

    rng = np.random.default_rng(5)
    nhat = rng.normal(size=(32, 3))
    nhat = nhat / np.linalg.norm(nhat, axis=1)[:, None]
    sigma_b = np.full(32, 11.0)
    k_hat = np.array([0.2, 0.5, np.sqrt(1.0 - 0.2**2 - 0.5**2)])
    k_abs = 0.055
    mu = nhat @ k_hat
    brute = np.exp(-0.5 * (k_abs * 11.0) ** 2 * (1.0 - mu**2))
    got = mean_beam_amplitude_on_cells(
        np.array([k_abs]),
        (np.array([k_hat[0]]), np.array([k_hat[1]]), np.array([k_hat[2]])),
        nhat,
        sigma_b,
        ell_max=12,
        nmu=64,
    )
    assert float(np.max(np.abs(got / brute - 1.0))) < 3e-4


def test_mesh_window_constant_bin_mass_equals_out_mode_scale():
    """Cell-independent B_b in out_bin_weights equals scalar B^2 out_mode_scale."""
    weights = _mask(BOX_NDIM, BOX_LEN)
    fps = _make_fps(0, weights, _true_observer())
    k_in = np.geomspace(0.012, 0.16, N_K_IN)
    theory_nodes = _theory_grid(k_in)
    from meer21cm.power_ops import gaussian_beam_attenuation
    from meer21cm.util import get_nd_slicer

    slicer = get_nd_slicer()
    kx = np.asarray(fps.k_vec[0][slicer[0]], dtype=float)
    ky = np.asarray(fps.k_vec[1][slicer[1]], dtype=float)
    kz = np.asarray(fps.k_vec[2][slicer[2]], dtype=float)
    b_amp = gaussian_beam_attenuation(np.sqrt(kx**2 + ky**2 + 0.0 * kz), 15.0)
    # A spatially constant mass c scales xi by c^2, matching out_mode_scale=c^2.
    # Use one c for every bin so the two matrices are identical.
    c = 0.7
    n_out = len(np.asarray(fps.k1dbins)) - 1
    out_bin_weights = [c * weights for _ in range(n_out)]
    mat_out = build_mesh_window_matrix(
        fps, k_in, ells=ELLS, weights=weights, out_bin_weights=out_bin_weights
    )
    mat_scale = build_mesh_window_matrix(
        fps,
        k_in,
        ells=ELLS,
        weights=weights,
        out_mode_scale=np.full_like(b_amp, c**2),
    )
    model_out = mat_out.apply({0: theory_nodes})
    model_scale = mat_scale.apply({0: theory_nodes})
    for ell in ELLS:
        assert np.allclose(
            model_out[ell],
            model_scale[ell],
            rtol=1e-8,
            atol=1e-8 * np.max(np.abs(model_scale[ell])),
        ), f"ell={ell}: constant-mass output-mode kernel != scalar B^2"


def test_beam_mode_group_index_partitions_estimator_modes():
    """(|k| bin, |mu|) groups tile exactly the modes the estimator bins."""
    from meer21cm.multipole_ops import beam_mode_group_index

    weights = _mask(BOX_NDIM, BOX_LEN)
    fps = _make_fps(0, weights, _true_observer())
    n_out = len(np.asarray(fps.k1dbins)) - 1

    idx1, n1 = beam_mode_group_index(fps, n_mu=1)
    assert n1 == n_out
    idx3, n3 = beam_mode_group_index(fps, n_mu=3)
    assert n3 == 3 * n_out
    # same set of modes is covered, and each group maps back to its own bin
    assert np.array_equal(idx1 >= 0, idx3 >= 0)
    assert np.array_equal(idx3[idx3 >= 0] // 3, idx1[idx1 >= 0])
    counts = np.bincount(idx3[idx3 >= 0].ravel(), minlength=n3)
    for i in range(n_out):
        n_bin = int(np.sum(idx1 == i))
        if n_bin < 3:
            continue
        sub = counts[3 * i : 3 * i + 3]
        assert sub.sum() == n_bin
        # equal-count quantiles: no group may be empty for a populated bin
        assert sub.min() > 0


def test_cell_grid_los_reproduces_the_deposited_cube():
    """The kernel's zero mode must equal the cell sum built on cell_grid_los.

    beam_diagonal_correction subtracts a cell-space mean field from the
    exact one; if the LOS bookkeeping does not match what
    ngp_raw_cell_comb + los_xhat actually produce, the subtraction leaves
    a spurious ell>0 residual instead of removing one.
    """
    from meer21cm.multipole_ops import cell_grid_los
    from meer21cm.spherical import get_real_Ylm
    from meer21cm.window import ngp_raw_cell_comb

    ps = _shot_fps()
    n_cell = np.asarray(ps.pix_coor_in_box).reshape(-1, 3).shape[0]
    rng = np.random.default_rng(13)
    mass = rng.uniform(0.3, 1.0, n_cell)
    cube = ngp_raw_cell_comb(ps, particle_mass=mass)
    n_grid = float(np.prod(np.asarray(ps.box_ndim, int)))

    nhat_leg, inside = cell_grid_los(ps)
    for ell in (0, 2, 4):
        for m in range(-ell, ell + 1):
            ylm = get_real_Ylm(ell, m)
            from_cube = float(np.mean(cube * ylm(*ps.los_xhat)))
            y_cell = np.asarray(
                ylm(nhat_leg[:, 0], nhat_leg[:, 1], nhat_leg[:, 2]), float
            ) * np.ones(n_cell)
            from_cells = float(np.sum(mass * inside * y_cell)) / n_grid
            scale = max(abs(from_cube), 1e-30)
            assert (
                abs(from_cells - from_cube) < 1e-10 * scale
            ), f"ell={ell} m={m}: {from_cells:.6e} vs {from_cube:.6e}"


def test_mesh_window_diag_correction_is_a_pure_diagonal(mesh_plain_true_obs):
    """diag_correction adds T(k) P(k) only: no leakage between k_in shells."""
    fps, weights, k_in, mat0 = mesh_plain_true_obs
    rng = np.random.default_rng(11)
    corr = {
        (ell, m): rng.normal(size=np.asarray(fps.k_mode).shape) * 1e-3
        for ell in ELLS
        for m in range(-ell, ell + 1)
    }
    mat1 = build_mesh_window_matrix(
        fps, k_in, ells=ELLS, weights=weights, diag_correction=corr
    )
    delta = mat1.matrix - mat0.matrix
    # a kappa=0 term can only move power within a shell, so the added
    # matrix must vanish wherever the theory shell misses the output bin
    n_out = len(np.asarray(fps.k1dbins)) - 1
    k_mode = np.asarray(fps.k_mode, float).ravel()
    edges = np.concatenate(([0.0], 0.5 * (k_in[:-1] + k_in[1:]), [np.inf]))
    bin_idx = np.digitize(k_mode, np.asarray(fps.k1dbins, float)) - 1
    for j in range(len(k_in)):
        in_j = (k_mode >= edges[j]) & (k_mode < edges[j + 1])
        touched = set(np.unique(bin_idx[in_j]).tolist())
        for i in range(n_out):
            if i in touched:
                continue
            for i_ell in range(len(ELLS)):
                assert (
                    delta[i_ell * n_out + i, j] == 0.0
                ), f"diag_correction leaked into bin {i} from column {j}"
    assert np.max(np.abs(delta)) > 0.0, "diag_correction had no effect"


def test_exact_beam_legs_match_brute_force():
    """The Y_LM expansion of the exact zero-lag legs equals a direct cell sum.

    These legs are what a k-hat independent cell mass cannot reproduce for
    ell > 0: the estimator's Y_lm(nhat) leg couples to the beam's own L
    structure, so ell needs beam moments up to L = ell.
    """
    from meer21cm.multipole_ops import exact_beam_legs
    from meer21cm.spherical import get_real_Ylm

    rng = np.random.default_rng(7)
    n_cell = 400
    # a wide footprint: nhat spread ~60 deg about z, as on the 06 lightcone
    nhat = np.stack(
        [
            rng.uniform(-0.8, 0.8, n_cell),
            rng.uniform(-0.8, 0.8, n_cell),
            np.ones(n_cell),
        ],
        axis=1,
    )
    nhat /= np.linalg.norm(nhat, axis=1)[:, None]
    sigma_b = rng.choice(np.linspace(8.0, 24.0, 12), n_cell)
    cell_mass = rng.uniform(0.5, 1.0, n_cell)

    n_mode = 9
    kvec = rng.normal(size=(n_mode, 3))
    kvec /= np.linalg.norm(kvec, axis=1)[:, None]
    k_abs = rng.uniform(0.01, 0.07, n_mode)
    khat = (kvec[:, 0], kvec[:, 1], kvec[:, 2])

    ells = (0, 2, 4)
    legs = exact_beam_legs(
        k_abs, khat, nhat, sigma_b, cell_mass, ells=ells, l_max_beam=12, nmu=96
    )
    for n in range(n_mode):
        mu_b = nhat @ kvec[n]
        b = np.exp(-0.5 * k_abs[n] ** 2 * (1.0 - mu_b**2) * sigma_b**2)
        assert abs(float(legs[None][n]) / float(np.sum(cell_mass * b)) - 1.0) < 1e-3
        for ell in ells:
            for m in range(-ell, ell + 1):
                y_n = np.asarray(
                    get_real_Ylm(ell, m)(nhat[:, 0], nhat[:, 1], nhat[:, 2]), float
                ) * np.ones(n_cell)
                brute = float(np.sum(cell_mass * b * y_n))
                got = float(np.asarray(legs[(ell, m)])[n])
                assert abs(got - brute) <= 2e-3 * abs(brute) + 1e-9 * abs(
                    float(legs[None][n])
                ), f"ell={ell} m={m} mode {n}: {got:.6e} vs {brute:.6e}"


def test_beam_legs_l0_truncation_fails_above_monopole():
    """A k-hat independent cell mass only supplies L=0: exact for ell=0 only.

    This is the reason a scalar out_mode_scale (or any mean-field comb
    mass) cannot carry the beam into P2/P4.
    """
    from meer21cm.multipole_ops import exact_beam_legs

    rng = np.random.default_rng(8)
    n_cell = 400
    nhat = np.stack(
        [
            rng.uniform(-0.8, 0.8, n_cell),
            rng.uniform(-0.8, 0.8, n_cell),
            np.ones(n_cell),
        ],
        axis=1,
    )
    nhat /= np.linalg.norm(nhat, axis=1)[:, None]
    sigma_b = rng.choice(np.linspace(10.0, 26.0, 8), n_cell)
    cell_mass = np.ones(n_cell)
    kvec = rng.normal(size=(12, 3))
    kvec /= np.linalg.norm(kvec, axis=1)[:, None]
    k_abs = np.full(12, 0.06)
    khat = (kvec[:, 0], kvec[:, 1], kvec[:, 2])

    l_keep = (0, 2, 4, 6)
    ref = exact_beam_legs(
        k_abs, khat, nhat, sigma_b, cell_mass, ells=(0, 2), l_max_beam=12
    )
    trunc = {
        L: exact_beam_legs(
            k_abs, khat, nhat, sigma_b, cell_mass, ells=(0, 2), l_max_beam=L
        )
        for L in l_keep
    }
    err_mono = {
        L: float(np.max(np.abs(trunc[L][None] / ref[None] - 1.0))) for L in l_keep
    }
    err_quad = {
        L: max(
            float(np.max(np.abs(trunc[L][(2, m)] - ref[(2, m)])))
            / float(np.max(np.abs(ref[(2, m)])))
            for m in range(-2, 3)
        )
        for L in l_keep
    }
    # L=0 is the k-hat independent mean field.  Per mode it is already
    # ~16% wrong for the monopole leg (the shell average hides that) and
    # it misses the ell=2 legs almost entirely.
    assert err_mono[0] > 0.05, f"L=0 unexpectedly accurate for the monopole: {err_mono}"
    assert err_quad[0] > 0.5, f"L=0 unexpectedly accurate for ell=2: {err_quad}"
    # convergence needs L beyond ell, and must be monotone
    assert err_mono[2] < 0.01, err_mono
    assert err_quad[4] < 0.05, err_quad
    assert err_quad[6] < 0.005, err_quad
    for a, b in zip(l_keep[:-1], l_keep[1:]):
        assert err_quad[b] <= err_quad[a], (a, b, err_quad)


def test_mesh_window_mode_groups_reduce_to_ungrouped(mesh_plain_true_obs):
    """Splitting each |k| bin into |mu| groups is exact for identical kernels.

    The group fill must be additive with the *full* bin weight as the
    denominator, otherwise the shell average is silently rescaled.
    """
    from meer21cm.multipole_ops import beam_mode_group_index

    fps, weights, k_in, mat_plain = mesh_plain_true_obs
    theory_nodes = _theory_grid(k_in)
    idx, n_group = beam_mode_group_index(fps, n_mu=3)

    mat_grouped = build_mesh_window_matrix(
        fps,
        k_in,
        ells=ELLS,
        weights=weights,
        out_bin_weights=[weights] * n_group,
        out_group_index=idx,
    )
    model_plain = mat_plain.apply({0: theory_nodes})
    model_grouped = mat_grouped.apply({0: theory_nodes})
    for ell in ELLS:
        assert np.allclose(
            model_grouped[ell],
            model_plain[ell],
            rtol=1e-8,
            atol=1e-8 * np.max(np.abs(model_plain[ell])),
        ), f"ell={ell}: mu-grouped fill != ungrouped"


def test_mesh_window_theory_groups_reduce_to_ungrouped(mesh_plain_true_obs):
    """Splitting the *theory* shell into |mu| groups is exact for one kernel.

    The theory-mode beam path (``in_bin_weights``) sums groups into the
    same column, so with a q-independent cube it must reproduce the plain
    matrix bit for bit.  This pins the q-side bookkeeping (shell x group
    partition, additive fill) independently of any beam.
    """
    from meer21cm.multipole_ops import beam_theory_mode_groups

    fps, weights, k_in, mat_plain = mesh_plain_true_obs
    theory_nodes = _theory_grid(k_in)
    idx, n_group = beam_theory_mode_groups(fps, n_mu=3)
    assert n_group == 3
    assert set(np.unique(idx)) == {0, 1, 2}

    mat_grouped = build_mesh_window_matrix(
        fps,
        k_in,
        ells=ELLS,
        weights=weights,
        in_bin_weights=lambda j, g: weights,
        in_group_index=idx,
    )
    model_plain = mat_plain.apply({0: theory_nodes})
    model_grouped = mat_grouped.apply({0: theory_nodes})
    for ell in ELLS:
        assert np.allclose(
            model_grouped[ell],
            model_plain[ell],
            rtol=1e-8,
            atol=1e-8 * np.max(np.abs(model_plain[ell])),
        ), f"ell={ell}: q-grouped fill != ungrouped"


def test_beam_theory_cell_kernels_group_mean_is_the_exact_perp_moment():
    """u_b = tr(M) - n_b.M.n_b equals the group mean of q_perp,b² per cell.

    The cube can only hold one q, so the beam argument is averaged over
    the (shell, |mu|) group.  Doing that with the second-moment matrix is
    exact for the *argument* — no representative direction, so the
    azimuthal spread of q̂ about n̂_ref is kept.  This is the step that
    a flat-sky ⟨B⟩ over a |k| shell gets wrong.
    """
    from meer21cm.multipole_ops import beam_theory_mode_groups

    fps = _shot_fps()
    rng = np.random.default_rng(4)
    nhat = rng.normal(size=(600, 3)) + np.array([0.0, 0.0, 6.0])
    nhat /= np.linalg.norm(nhat, axis=1)[:, None]
    idx, n_group = beam_theory_mode_groups(fps, n_mu=3)

    k_in = np.geomspace(0.02, 0.12, 8)
    edges = np.concatenate(([0.0], 0.5 * (k_in[:-1] + k_in[1:]), [np.inf]))
    k_mode = np.asarray(fps.k_mode, float).ravel()
    q_vec = np.stack(
        [
            np.broadcast_to(np.asarray(c, float), fps.k_mode.shape).ravel()
            for c in np.meshgrid(*fps.k_vec, indexing="ij")
        ],
        axis=1,
    )
    g_flat = np.asarray(idx).ravel()
    cells = [0, 17, 123, 401]
    for j in (1, 4, 7):
        for g in range(n_group):
            sel = (k_mode >= edges[j]) & (k_mode < edges[j + 1]) & (g_flat == g)
            if not np.any(sel):
                continue
            qs = q_vec[sel]
            mmat = qs.T @ qs / qs.shape[0]
            u_moment = np.trace(mmat) - np.einsum("ci,ij,cj->c", nhat, mmat, nhat)
            for c in cells:
                brute = float(np.mean(np.sum(qs**2, axis=1) - (qs @ nhat[c]) ** 2))
                assert abs(float(u_moment[c]) - brute) <= 1e-10 * max(brute, 1e-30)


def test_beam_theory_matrix_reduces_to_nobeam_without_a_beam():
    """beam_at_theory_mode with sigma_beam_ch=None is the plain MAS-out matrix."""
    from meer21cm.window import build_mesh_window_mas_out

    fps = _shot_fps()
    fps.sigma_beam_ch = None
    k_in = np.geomspace(0.02, 0.12, 6)
    theory_nodes = _theory_grid(k_in)
    counts = _mask(BOX_NDIM, BOX_LEN) + 0.1

    base = build_mesh_window_mas_out(fps, k_in, renorm_weights=counts, ells=ELLS)
    beam = build_mesh_window_mas_out(
        fps,
        k_in,
        renorm_weights=counts,
        ells=ELLS,
        beam_at_theory_mode=True,
        beam_n_mu=3,
    )
    m_base = base.apply({0: theory_nodes})
    m_beam = beam.apply({0: theory_nodes})
    for ell in ELLS:
        assert np.allclose(
            m_beam[ell],
            m_base[ell],
            rtol=1e-8,
            atol=1e-8 * np.max(np.abs(m_base[ell])),
        ), f"ell={ell}: beam_at_theory_mode changed the no-beam matrix"


def test_mesh_window_leg_scale_multiplies_only_its_own_ell():
    """leg_scale rescales one leg product without touching the others.

    The beam correction is applied this way (a per-mode ratio on the whole
    kappa profile, not just its zero-lag value), so the plumbing has to be
    exactly multiplicative and ell-local.
    """
    weights = _mask(BOX_NDIM, BOX_LEN)
    fps = _make_fps(0, weights, _true_observer())
    k_in = np.geomspace(0.012, 0.16, 12)
    theory_nodes = _theory_grid(k_in)

    base = build_mesh_window_matrix(fps, k_in, ells=ELLS, weights=weights)
    rfft_shape = np.asarray(fps.k_mode).shape
    scale = {(2, m): np.full(rfft_shape, 3.0) for m in range(-2, 3)}
    scaled = build_mesh_window_matrix(
        fps, k_in, ells=ELLS, weights=weights, leg_scale=scale
    )
    m_base = base.apply({0: theory_nodes})
    m_scaled = scaled.apply({0: theory_nodes})
    assert np.allclose(m_scaled[2], 3.0 * m_base[2], rtol=1e-10, atol=0.0)
    for ell in (0, 4):
        assert np.allclose(m_scaled[ell], m_base[ell], rtol=1e-10, atol=0.0)

    with pytest.raises(ValueError):
        build_mesh_window_matrix(
            fps,
            k_in,
            ells=ELLS,
            weights=weights,
            leg_scale=scale,
            diag_correction={(0, 0): np.zeros(rfft_shape)},
        )


def test_beam_theory_n_mu_4_partitions_all_theory_modes():
    """Production n_mu=4 covers every rFFT mode; groups are nonempty."""
    from meer21cm.multipole_ops import beam_theory_mode_groups

    fps = _shot_fps()
    idx, n_group = beam_theory_mode_groups(fps, n_mu=4)
    assert n_group == 4
    flat = np.asarray(idx).ravel()
    assert set(np.unique(flat)) == {0, 1, 2, 3}
    counts = np.bincount(flat, minlength=4)
    assert np.all(counts > 0)


def test_beam_theory_n_mu_4_groups_split_q_perp():
    """Low-|μ| groups have larger ⟨q_⊥²⟩ than high-|μ| groups.

    That is the n_mu=4 leakage split: the same |q| is no longer assigned
    one shell-mean ⟨q_⊥²⟩ ~ (2/3) q² for every direction.
    """
    from meer21cm.multipole_ops import beam_theory_mode_groups

    fps = _shot_fps()
    idx, n_group = beam_theory_mode_groups(fps, n_mu=4)
    q_vec = np.stack(
        [
            np.broadcast_to(np.asarray(c, dtype=float), fps.k_mode.shape).ravel()
            for c in np.meshgrid(*fps.k_vec, indexing="ij")
        ],
        axis=1,
    )
    nref = np.array(
        [float(np.mean(np.asarray(c, dtype=float))) for c in fps.los_xhat],
        dtype=float,
    )
    nref = nref / float(np.linalg.norm(nref))
    g_flat = np.asarray(idx).ravel()
    qperp2 = []
    for g in range(n_group):
        qs = q_vec[g_flat == g]
        qperp2.append(float(np.mean(np.sum(qs**2, axis=1) - (qs @ nref) ** 2)))
    assert qperp2[0] > 1.2 * qperp2[-1], qperp2


def _beamed_ps_namespace():
    """Minimal duck type with a chromatic Gaussian for theory-mode beam tests."""
    from astropy.cosmology import Planck18
    from types import SimpleNamespace

    fps = _shot_fps()
    nu = np.linspace(900.0e6, 1050.0e6, 8)
    return SimpleNamespace(
        k_mode=fps.k_mode,
        k_vec=fps.k_vec,
        los_xhat=fps.los_xhat,
        box_len=fps.box_len,
        box_ndim=fps.box_ndim,
        box_origin=np.asarray(fps.los_observer, dtype=float),
        pix_coor_in_box=fps.pix_coor_in_box,
        pix_coor_in_cartesian=None,
        grid_scheme="cic",
        sigma_beam_ch=np.full(8, 0.4),
        sigma_beam_ch_in_mpc=np.linspace(8.0, 20.0, 8),
        nu=nu,
        freq_resol=float(np.diff(nu).mean()),
        pix_resol=1.0,
        astropy_cosmo_fiducial=Planck18,
    )


def test_beam_diag_additive_and_ratio_are_both_defined():
    """Both κ=0 corrections run; the quadrupole is not a no-op.

    Production is additive (beam_diag_as_ratio=False).  The ratio form is
    still exact on the diagonal; it is not the default because it
    rescales the n_mu-split leakage.
    """
    from meer21cm.multipole_ops import beam_theory_diagonal_correction

    ps = _beamed_ps_namespace()
    n_cell = int(np.asarray(ps.pix_coor_in_box).reshape(-1, 3).shape[0])
    k_in = np.geomspace(0.02, 0.12, 6)
    cell_mass = np.ones(n_cell, dtype=float)
    ratio = beam_theory_diagonal_correction(
        ps, k_in, ells=(0, 2), n_mu=4, ratio=True, cell_mass=cell_mass
    )
    add = beam_theory_diagonal_correction(
        ps, k_in, ells=(0, 2), n_mu=4, ratio=False, cell_mass=cell_mass
    )
    assert set(ratio) == set(add)
    assert (0, 0) in add and (2, 0) in add
    assert float(np.max(np.abs(add[(2, 0)]))) > 0.0
    assert float(np.max(np.abs(np.asarray(ratio[(2, 0)]) - 1.0))) > 1e-3


def test_beam_theory_n_phi_1_matches_mu_only():
    """n_phi=1 is bit-identical to the |μ|-only grouping."""
    from meer21cm.multipole_ops import beam_theory_mode_groups

    fps = _shot_fps()
    a, na = beam_theory_mode_groups(fps, n_mu=4)
    b, nb = beam_theory_mode_groups(fps, n_mu=4, n_phi=1)
    assert na == nb == 4
    assert np.array_equal(a, b)


def test_beam_theory_n_phi_4_partitions_all_modes():
    """n_mu=4 × n_phi=4 covers every rFFT mode; all 16 groups are nonempty."""
    from meer21cm.multipole_ops import beam_theory_mode_groups

    fps = _shot_fps()
    idx, n_group = beam_theory_mode_groups(fps, n_mu=4, n_phi=4)
    assert n_group == 16
    flat = np.asarray(idx).ravel()
    assert set(np.unique(flat)) == set(range(16))
    assert np.all(np.bincount(flat, minlength=16) > 0)


def test_beam_theory_phi_bins_have_different_M_axes():
    """Two φ bins at the same |μ| have different in-plane M principal axes."""
    from meer21cm.multipole_ops import beam_theory_mode_groups

    fps = _shot_fps()
    idx, _n = beam_theory_mode_groups(fps, n_mu=4, n_phi=4)
    nref = np.array(
        [float(np.mean(np.asarray(c, dtype=float))) for c in fps.los_xhat],
        dtype=float,
    )
    nref = nref / float(np.linalg.norm(nref))
    q_vec = np.stack(
        [
            np.broadcast_to(np.asarray(c, dtype=float), fps.k_mode.shape).ravel()
            for c in np.meshgrid(*fps.k_vec, indexing="ij")
        ],
        axis=1,
    )
    g_flat = np.asarray(idx).ravel()
    found = False
    for i_mu in range(4):
        axes = []
        for i_phi in range(4):
            g = i_mu * 4 + i_phi
            qs = q_vec[g_flat == g]
            if qs.shape[0] < 16:
                continue
            mmat = qs.T @ qs / qs.shape[0]
            proj = np.eye(3) - np.outer(nref, nref)
            mp = proj @ mmat @ proj
            _w, vecs = np.linalg.eigh(mp)
            axis = vecs[:, int(np.argmax(_w))]
            axis = axis - nref * float(axis @ nref)
            nrm = float(np.linalg.norm(axis))
            if nrm < 1e-12:
                continue
            axes.append(axis / nrm)
        if len(axes) < 2:
            continue
        align = abs(float(axes[0] @ axes[-1]))
        assert align < 0.95, (i_mu, align)
        found = True
        break
    assert found


def test_beam_ylm_labels_lmax2():
    """L≤2 even real Y_LM is 1 + 5 = 6 terms."""
    from meer21cm.multipole_ops import beam_ylm_labels

    labels = beam_ylm_labels(2)
    assert labels[0] == (0, 0)
    assert labels == [
        (0, 0),
        (2, -2),
        (2, -1),
        (2, 0),
        (2, 1),
        (2, 2),
    ]


def test_beam_ylm_s0_matches_truncated_exact_legs():
    """Σ_LM α_LM ⟨c_LM⟩ equals exact_beam_legs S^0 at the same L_max.

    f_L is frozen at the theory node and k_abs is set to that node so the
    two expressions are the same addition theorem.
    """
    from meer21cm.multipole_ops import (
        beam_cell_sigma_perp,
        beam_ylm_alpha,
        beam_ylm_labels,
        cell_grid_los,
        exact_beam_legs,
        gaussian_beam_legendre_moments,
    )
    from meer21cm.spherical import get_real_Ylm, unit_khat_from_k_vec

    ps = _beamed_ps_namespace()
    labels = beam_ylm_labels(2)
    nhat, sigma_b = beam_cell_sigma_perp(ps)
    _nhat_leg, inside = cell_grid_los(ps)
    e_b = np.ones(nhat.shape[0], dtype=float) * inside
    n_grid = float(np.prod(np.asarray(ps.box_ndim, dtype=int)))
    k_j = 0.05
    k_abs = np.full_like(np.asarray(ps.k_mode, dtype=float), k_j)
    khat = unit_khat_from_k_vec(ps.k_vec)
    s_ex = exact_beam_legs(
        k_abs,
        khat,
        nhat,
        sigma_b,
        e_b,
        ells=(0,),
        l_max_beam=2,
        norm=n_grid,
        nhat_leg=nhat,
    )
    alpha = beam_ylm_alpha(ps, labels)
    recon = np.zeros(np.asarray(ps.k_mode).size, dtype=float)
    for g, (L, M) in enumerate(labels):
        f_L = gaussian_beam_legendre_moments(k_j * sigma_b, (L,))[0]
        y = np.asarray(
            get_real_Ylm(L, M)(nhat[:, 0], nhat[:, 1], nhat[:, 2]), dtype=float
        )
        s0g = float(np.sum(e_b * f_L * y)) / n_grid
        recon = recon + alpha[g].ravel() * s0g
    assert np.allclose(recon, s_ex[None].ravel(), rtol=1e-8, atol=1e-10)


def test_in_group_scale_ones_matches_single_group():
    """A uniform in_group_scale is the same as one all-mode group."""
    weights = _mask(BOX_NDIM, BOX_LEN)
    fps = _make_fps(0, weights, _true_observer())
    k_in = np.geomspace(0.012, 0.16, 8)
    theory_nodes = _theory_grid(k_in)

    def kern(j, g):
        return weights

    idx = np.zeros(np.asarray(fps.k_mode).shape, dtype=np.int64)
    m_idx = build_mesh_window_matrix(
        fps, k_in, ells=ELLS, weights=weights, in_bin_weights=kern, in_group_index=idx
    )
    m_sc = build_mesh_window_matrix(
        fps,
        k_in,
        ells=ELLS,
        weights=weights,
        in_bin_weights=kern,
        in_group_scale=[np.ones(np.asarray(fps.k_mode).shape, dtype=float)],
    )
    a = m_idx.apply({0: theory_nodes})
    b = m_sc.apply({0: theory_nodes})
    for ell in ELLS:
        assert np.allclose(
            a[ell], b[ell], rtol=1e-10, atol=1e-10 * np.max(np.abs(a[ell]))
        ), f"ell={ell}: in_group_scale ones != single group"


def test_beam_ylm_diagonal_correction_quadrupole_nonzero():
    """L≤2 diagonal cubes miss cross terms and higher L; the additive is not 0."""
    from meer21cm.multipole_ops import beam_ylm_diagonal_correction

    ps = _beamed_ps_namespace()
    n_cell = int(np.asarray(ps.pix_coor_in_box).reshape(-1, 3).shape[0])
    cell_mass = np.ones(n_cell, dtype=float)
    corr = beam_ylm_diagonal_correction(
        ps, np.geomspace(0.02, 0.12, 6), ells=(0, 2), l_max_cube=2, cell_mass=cell_mass
    )
    assert (0, 0) in corr and (2, 0) in corr
    assert float(np.max(np.abs(corr[(2, 0)]))) > 0.0


def test_mesh_window_nonbinary_k1dweights_matches_direct_convolution():
    """build_mesh_window_matrix must apply non-binary k1dweights in numerator and denominator."""
    from meer21cm.power_ops import rfft_mode_multiplicity

    ndim = (16, 16, 16)
    blen = (120.0, 120.0, 120.0)
    weights = _mask(ndim, blen, sigma_perp=40.0, sigma_para=30.0)
    fps = FieldPowerSpectrum(
        np.ones(ndim, dtype="f8"),
        blen,
        weights_1=weights,
        los="endpoint",
        los_observer=np.array([-60.0, -60.0, 100.0], dtype=float),
        _skip_specification=True,
    )
    fps.k1dbins = np.linspace(0.06, 0.28, 6)
    rng = np.random.default_rng(7)
    rand_w = rng.uniform(0.2, 3.0, size=fps.k_mode.shape)
    rand_w[0, 0, 0] = 0.0
    k_in = np.geomspace(0.04, float(np.max(fps.k_mode)), 18)
    theory_nodes = _theory_grid(k_in)

    for kw in (rfft_mode_multiplicity(ndim, exclude_dc=True), rand_w):
        fps.k1dweights = kw
        mat = build_mesh_window_matrix(
            fps, k_in, ells=ELLS, weights=weights, mode_scale=None
        )
        model = mat.apply({0: theory_nodes})
        direct = _direct_mesh_model(fps, weights, k_in, theory_nodes)
        for ell in ELLS:
            scale = max(float(np.nanmax(np.abs(direct[0]))), 1.0)
            assert np.allclose(
                model[ell], direct[ell], rtol=1e-8, atol=1e-8 * scale
            ), f"ell={ell}: non-binary k1dweights mismatch"


def test_mesh_window_thin_box_anisotropic_cuts_exact():
    """Thin box with harsh Nyquist+DC and wedge cuts: mesh W_{ell,0} tracks exact 3D avg."""
    from scipy.special import eval_legendre

    from meer21cm.window import propose_mesh_k_in

    ndim = (10, 18, 48)
    blen = (500.0, 900.0, 400.0)
    fps = FieldPowerSpectrum(
        np.ones(ndim, dtype="f8"),
        blen,
        weights_1=np.ones(ndim, dtype="f8"),
        los="endpoint",
        los_observer=np.array([0.0, 0.0, 1.0e8], dtype=float),
        _skip_specification=True,
    )
    fps.k1dbins = np.linspace(0.02, 0.18, 9)
    slicer = get_nd_slicer()
    nyq = np.ones_like(fps.k_mode, dtype=float)
    for i in range(3):
        nyq *= (np.abs(fps.k_vec[i])[slicer[i]] <= 0.5 * fps.k_nyquist[i]).astype(float)
    nyq[0, :, :] = 0.0
    nyq[:, 0, :] = 0.0
    nyq[:, :, 0] = 0.0
    kperp = np.asarray(fps.k_perp, dtype=float)[:, :, None]
    kpara = np.abs(np.asarray(fps.k_para, dtype=float))[None, None, :]
    wedge = nyq * (kpara >= 2.0 * kperp).astype(float)

    p3d_iso = _theory_grid(fps.k_mode, k0=0.05, amp=1.0e4, index=1.5)
    mu_z = fps.mu_mode
    for kw in (nyq, wedge):
        fps.k1dweights = kw
        k_in = propose_mesh_k_in(fps, n=64)
        mat = build_mesh_window_matrix(
            fps, k_in, ells=ELLS, weights=fps.weights_1, renorm_weights=fps.weights_1
        )
        pred = mat.apply({0: _theory_grid(mat.k_in, k0=0.05, amp=1.0e4, index=1.5)})
        p0_ex, _, nm = bin_3d_to_1d(p3d_iso, fps.k_mode, fps.k1dbins, weights=kw)
        valid = nm > 0
        p0_s = np.maximum(np.abs(p0_ex), 1e-30)
        for ell in ELLS:
            ex, _, _ = bin_3d_to_1d(
                p3d_iso * (2 * ell + 1) * eval_legendre(ell, mu_z),
                fps.k_mode,
                fps.k1dbins,
                weights=kw,
            )
            rel_p0 = np.abs(pred[ell] - ex)[valid] / p0_s[valid]
            rel_sig = np.abs(pred[ell] - ex)[valid] / np.maximum(
                np.abs(ex)[valid], p0_s[valid]
            )
            tol_p0 = 1.0e-3 if ell == 0 else 5.0e-3
            assert (
                float(np.nanmedian(rel_p0)) < tol_p0
            ), f"ell={ell}: med rel_p0={np.nanmedian(rel_p0):.4e}"
            assert (
                float(np.nanmedian(rel_sig)) < 1.0e-3
            ), f"ell={ell}: med rel_sig={np.nanmedian(rel_sig):.4e}"


def test_propose_mesh_k_in_occupied_shells_and_quadrature():
    """propose_mesh_k_in eliminates empty Voronoi shells and stays accurate on thin boxes."""
    from meer21cm.window import propose_mesh_k_in

    for ndim, blen, kbins in [
        ((24, 24, 24), (300.0, 300.0, 300.0), np.linspace(0.03, 0.20, 8)),
        ((11, 23, 55), (600.0, 1200.0, 500.0), np.linspace(0.02, 0.20, 10)),
    ]:
        fps = FieldPowerSpectrum(
            np.ones(ndim, dtype="f8"),
            blen,
            los="endpoint",
            los_observer=np.array([0.0, 0.0, 1.0e8], dtype=float),
            _skip_specification=True,
        )
        fps.k1dbins = kbins
        fps.k1dweights = np.ones_like(fps.k_mode, dtype=float)
        fps.k1dweights[0, 0, 0] = 0.0
        kp = np.asarray(fps.k_mode, dtype=float).ravel()
        kp = kp[kp > 0]
        for n_req in (24, 60):
            k_in = propose_mesh_k_in(fps, n=n_req)
            assert np.all(np.diff(k_in) > 0)
            assert k_in[-1] >= float(np.max(kp))
            edges = np.concatenate(([0.0], 0.5 * (k_in[:-1] + k_in[1:]), [np.inf]))
            sidx = np.clip(
                np.searchsorted(edges, kp, side="right") - 1, 0, len(k_in) - 1
            )
            counts = np.bincount(sidx, minlength=len(k_in))
            assert int(np.sum(counts == 0)) == 0
        # Piecewise-constant Voronoi quadrature error on k^-2 at n=60
        k_in = propose_mesh_k_in(fps, n=60)
        edges = np.concatenate(([0.0], 0.5 * (k_in[:-1] + k_in[1:]), [np.inf]))
        km = np.asarray(fps.k_mode, dtype=float)
        sidx = np.clip(
            np.searchsorted(edges, km.ravel(), side="right") - 1, 0, len(k_in) - 1
        )
        p_in = (k_in / 0.05) ** (-2.0)
        p_pw = p_in[sidx].reshape(km.shape)
        p_pw[0, 0, 0] = 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            p_ex = np.where(km > 0, (km / 0.05) ** (-2.0), 0.0)
        b_pw, _, nm = bin_3d_to_1d(p_pw, km, kbins, weights=fps.k1dweights)
        b_ex, _, _ = bin_3d_to_1d(p_ex, km, kbins, weights=fps.k1dweights)
        valid = nm > 0
        assert (
            float(np.nanmax(np.abs(b_pw[valid] - b_ex[valid]) / b_ex[valid])) < 5.0e-3
        )


def _bruteforce_pair_sum_window_matrix(
    fps, k_in, w1, w2, ells_out, ells_in, los, inv_d_for_odd_in=False
):
    """Literal O(N^2) real-space pair sum reference for W_{ell i, ell' j}."""
    from scipy.special import eval_legendre

    from meer21cm.spherical import los_distances_from_observer

    shape = tuple(int(n) for n in w1.shape)
    n_grid = int(np.prod(shape))
    R = float(power_weights_renorm(w1, w2))
    wA, wB = (w1, w2) if los == "firstpoint" else (w2, w1)
    sigma_los = 1.0 if los == "firstpoint" else -1.0

    xhat = np.stack([np.asarray(c, dtype=float).ravel() for c in fps.los_xhat], axis=-1)
    inv_d_flat = None
    if inv_d_for_odd_in:
        dist = los_distances_from_observer(fps.x_vec, fps.los_observer).ravel()
        inv_d_flat = np.where(dist > 0.0, 1.0 / np.where(dist > 0.0, dist, 1.0), 0.0)

    idx_x = np.stack(
        np.meshgrid(*[np.arange(n) for n in shape], indexing="ij"), axis=-1
    ).reshape(-1, 3)
    dk = 2.0 * np.pi / np.asarray(fps.box_len, dtype=float)
    rfft_k = np.stack(
        np.meshgrid(*[np.asarray(c, dtype=float) for c in fps.k_vec], indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    k_norm = np.linalg.norm(rfft_k, axis=-1)
    khat_flat = np.zeros_like(rfft_k)
    nz_k = k_norm > 0
    khat_flat[nz_k] = rfft_k[nz_k] / k_norm[nz_k, None]
    rfft_n = np.rint(rfft_k / dk[None, :]).astype(int)

    # Full 3D k-grid for exact Hermitian Fourier representation of each shell
    full_k_axes = [
        2.0 * np.pi * np.fft.fftfreq(n, d=L / n) for n, L in zip(shape, fps.box_len)
    ]
    full_k = np.stack(np.meshgrid(*full_k_axes, indexing="ij"), axis=-1).reshape(-1, 3)
    full_knorm = np.linalg.norm(full_k, axis=-1)
    full_khat = np.zeros_like(full_k)
    nz_f = full_knorm > 0
    full_khat[nz_f] = full_k[nz_f] / full_knorm[nz_f, None]
    full_n = np.rint(full_k / dk[None, :]).astype(int)

    dx = idx_x[:, None, :] - idx_x[None, :, :]
    phase_q = np.exp(
        2j * np.pi * np.einsum("ijc,qc->ijq", dx, full_n / np.asarray(shape)[None, :])
    )
    phase_k = np.exp(
        -2j * np.pi * np.einsum("ijc,kc->ijk", dx, rfft_n / np.asarray(shape)[None, :])
    )

    k_in_np = np.asarray(k_in, dtype=float)
    edges = np.concatenate(([0.0], 0.5 * (k_in_np[:-1] + k_in_np[1:]), [np.inf]))
    n_in = len(k_in_np)
    n_out = len(fps.k1dbins) - 1
    out = np.zeros((len(ells_out) * n_out, len(ells_in) * n_in), dtype=float)

    wA_f = wA.ravel()
    wB_f = wB.ravel()
    w_pair_base = np.outer(wA_f, wB_f) / n_grid
    w_pair_invd = (
        np.outer(wA_f * inv_d_flat, wB_f) / n_grid if inv_d_for_odd_in else w_pair_base
    )
    mu_ak = xhat @ khat_flat.T
    mu_aq = xhat @ full_khat.T

    for j_ep, ellp in enumerate(ells_in):
        leg_q = eval_legendre(ellp, mu_aq)
        if ellp > 0:
            leg_q[:, ~nz_f] = 0.0
        w_pair = w_pair_invd if (inv_d_for_odd_in and (ellp % 2 == 1)) else w_pair_base
        # Hermitian odd factor matches irfftn convention
        eta = (1j * sigma_los) if (ellp % 2 == 1) else 1.0
        for j in range(n_in):
            sel = (full_knorm >= edges[j]) & (full_knorm < edges[j + 1])
            if not np.any(sel):
                continue
            xi_ij = np.einsum(
                "iq,ijq->ij",
                leg_q[:, sel],
                phase_q[:, :, sel],
            ) * (eta / n_grid)
            xi_ij = np.real(xi_ij)
            c_ij = w_pair * xi_ij
            c_ik = np.einsum("ij,ijk->ik", c_ij, phase_k)
            for i_e, ell in enumerate(ells_out):
                leg_k = eval_legendre(ell, mu_ak)
                s_k = np.sum(leg_k * c_ik, axis=0)
                part = (sigma_los * np.imag(s_k)) if (ell % 2 == 1) else np.real(s_k)
                p3d = ((2 * ell + 1) * R * part).reshape(fps.k_mode.shape)
                p1d, _, _ = bin_3d_to_1d(
                    p3d, fps.k_mode, fps.k1dbins, weights=fps.k1dweights
                )
                out[i_e * n_out : (i_e + 1) * n_out, j_ep * n_in + j] = p1d
    return out


def test_mesh_window_multi_ell_matches_bruteforce_pair_sum():
    """All 25 (ell, ell') in {0..4}^2 blocks match literal O(N^2) pair sum for cross & auto."""
    rng = np.random.default_rng(123)
    ndim = (5, 5, 5)
    blen = (50.0, 55.0, 60.0)
    w1 = rng.uniform(0.1, 1.5, size=ndim)
    w2 = rng.uniform(0.2, 1.8, size=ndim)
    obs = np.array([-18.0, 22.0, 75.0], dtype=float)  # close tilted observer

    fps = FieldPowerSpectrum(
        np.ones(ndim, dtype="f8"),
        blen,
        weights_1=w1,
        weights_2=w2,
        los="endpoint",
        los_observer=obs,
        _skip_specification=True,
    )
    fps.k1dbins = np.linspace(0.08, 0.36, 4)
    kw = np.ones_like(fps.k_mode, dtype=float)
    kw[0, 0, 0] = 0.0
    fps.k1dweights = kw
    k_in = np.linspace(0.11, 0.42, 4)
    ells = (0, 1, 2, 3, 4)

    mats_cross = {}
    for los in ("firstpoint", "endpoint"):
        mat = build_mesh_window_matrix(
            fps,
            k_in,
            weights=w1,
            weights_2=w2,
            ells=ells,
            ells_in=ells,
            los=los,
            wide_angle=False,
        )
        ref = _bruteforce_pair_sum_window_matrix(
            fps, k_in, w1, w2, ells, ells, los, inv_d_for_odd_in=False
        )
        scale = max(float(np.max(np.abs(ref))), 1.0)
        np.testing.assert_allclose(mat.matrix, ref, rtol=1e-12, atol=1e-12 * scale)
        mats_cross[los] = mat

    # Cross tracer-swap symmetry: firstpoint(w1, w2) == (-1)^ell endpoint(w2, w1) for even ell'
    mat_ep_swap = build_mesh_window_matrix(
        fps,
        k_in,
        weights=w2,
        weights_2=w1,
        ells=ells,
        ells_in=(0, 2, 4),
        los="endpoint",
        wide_angle=False,
    )
    mat_fp_even = build_mesh_window_matrix(
        fps,
        k_in,
        weights=w1,
        weights_2=w2,
        ells=ells,
        ells_in=(0, 2, 4),
        los="firstpoint",
        wide_angle=False,
    )
    n_out = len(fps.k1dbins) - 1
    for i_e, ell in enumerate(ells):
        sign = -1.0 if (ell % 2) else 1.0
        sl = slice(i_e * n_out, (i_e + 1) * n_out)
        np.testing.assert_allclose(
            mat_fp_even.matrix[sl],
            sign * mat_ep_swap.matrix[sl],
            rtol=1e-12,
            atol=1e-12,
        )


def test_mesh_window_wide_angle_per_voxel_inv_d_and_chunking():
    """wide_angle=True matches per-voxel 1/d(x) brute-force + chunking + binned 3D cubes."""
    from meer21cm.wide_angle import power_spectrum_odd_wide_angle_matrix
    from meer21cm.window import (
        accumulate_mesh_window_cubes,
        accumulate_mesh_window_matrices,
    )

    rng = np.random.default_rng(77)
    ndim = (5, 5, 5)
    blen = (50.0, 55.0, 60.0)
    w1 = rng.uniform(0.1, 1.5, size=ndim)
    w2 = rng.uniform(0.2, 1.8, size=ndim)
    obs = np.array([-18.0, 22.0, 75.0], dtype=float)

    fps = FieldPowerSpectrum(
        np.ones(ndim, dtype="f8"),
        blen,
        weights_1=w1,
        weights_2=w2,
        los="endpoint",
        los_observer=obs,
        _skip_specification=True,
    )
    fps.k1dbins = np.linspace(0.08, 0.36, 4)
    kw = np.ones_like(fps.k_mode, dtype=float)
    kw[0, 0, 0] = 0.0
    fps.k1dweights = kw
    k_in = np.linspace(0.11, 0.42, 4)
    ells_out = (0, 1, 2, 3, 4)
    ells_in = (0, 2, 4)
    ells_wa_full = (0, 1, 2, 3, 4, 5)
    theory_ells = {
        0: 1.0e3 * (k_in / 0.15) ** (-1.4),
        2: 4.0e2 * (k_in / 0.15) ** (-1.2),
        4: 8.0e1 * (k_in / 0.15) ** (-1.0),
    }

    for los in ("firstpoint", "endpoint"):
        mat = build_mesh_window_matrix(
            fps,
            k_in,
            weights=w1,
            weights_2=w2,
            ells=ells_out,
            ells_in=ells_in,
            los=los,
            wide_angle=True,
        )
        assert mat.ells_in == ells_in
        # Brute-force with per-voxel wA/d(x) for odd ell', resummed by M_WA(d=1)
        ref_raw = _bruteforce_pair_sum_window_matrix(
            fps, k_in, w1, w2, ells_out, ells_wa_full, los, inv_d_for_odd_in=True
        )
        m_wa = power_spectrum_odd_wide_angle_matrix(
            k_in, ells_in=ells_in, ells_out=ells_wa_full, d=1.0, los=los
        )
        ref_resum = ref_raw @ m_wa
        scale = max(float(np.max(np.abs(ref_resum))), 1.0)
        np.testing.assert_allclose(
            mat.matrix, ref_resum, rtol=1e-12, atol=1e-12 * scale
        )

        # Column-parallel chunks summed + resummed match serial exactly
        part1 = build_mesh_window_matrix(
            fps,
            k_in,
            weights=w1,
            weights_2=w2,
            ells=ells_out,
            ells_in=ells_in,
            los=los,
            wide_angle=True,
            columns=[0, 1],
        )
        part2 = build_mesh_window_matrix(
            fps,
            k_in,
            weights=w1,
            weights_2=w2,
            ells=ells_out,
            ells_in=ells_in,
            los=los,
            wide_angle=True,
            columns=[2, 3],
        )
        comb = accumulate_mesh_window_matrices([part1, part2])
        comb.resum_input_odd_wide_angle(los=los, d=1.0, ells_even=ells_in)
        np.testing.assert_allclose(
            comb.matrix, mat.matrix, rtol=1e-13, atol=1e-13 * scale
        )

        # Binned 3D cubes with theory_ells + wide_angle=True match W @ P_ell
        cubes = accumulate_mesh_window_cubes(
            fps,
            k_in,
            weights=w1,
            weights_2=w2,
            ells=ells_out,
            ells_in=ells_in,
            los=los,
            wide_angle=True,
            theory_ells=theory_ells,
        )
        pred_mat = mat.apply(theory_ells)
        for ell in ells_out:
            p1d, _, _ = bin_3d_to_1d(
                cubes[ell], fps.k_mode, fps.k1dbins, weights=fps.k1dweights
            )
            np.testing.assert_allclose(
                p1d,
                pred_mat[ell],
                rtol=1e-12,
                atol=1e-12 * max(float(np.max(np.abs(pred_mat[0]))), 1.0),
            )


def test_mesh_window_far_observer_kaiser_matches_3d_conv():
    """Tilted far-LOS Kaiser W_{ell, ell'} @ P_{ell'} matches exact 3D convolution."""
    from scipy.special import eval_legendre

    from meer21cm.window import propose_mesh_k_in

    ndim = (24, 24, 24)
    blen = (400.0, 440.0, 400.0)
    w = _asymmetric_mask(ndim, blen)
    los_dir = np.array([1.0, 2.0, 3.0], dtype=float)
    los_dir /= np.linalg.norm(los_dir)
    obs = 1.0e7 * los_dir

    fps = FieldPowerSpectrum(
        np.ones(ndim, dtype="f8"),
        blen,
        weights_1=w,
        los="endpoint",
        los_observer=obs,
        _skip_specification=True,
    )
    fps.k1dbins = np.linspace(0.03, 0.14, 6)
    slicer = get_nd_slicer()
    kw = np.ones_like(fps.k_mode, dtype=float)
    for i in range(3):
        kw *= (np.abs(fps.k_vec[i])[slicer[i]] <= 0.5 * fps.k_nyquist[i]).astype(float)
    kw[0, 0, 0] = 0.0
    fps.k1dweights = kw

    def _cdm_like(k_arr):
        x = np.asarray(k_arr, dtype=float) / 0.05
        return 1.0e4 * x / (1.0 + x**2.5)

    b, f_g = 1.5, 0.85
    c0 = b**2 + 2.0 * b * f_g / 3.0 + f_g**2 / 5.0
    c2 = 4.0 * b * f_g / 3.0 + 4.0 * f_g**2 / 7.0
    c4 = 8.0 * f_g**2 / 35.0
    k_in = propose_mesh_k_in(fps, n=48)
    pm_in = _cdm_like(k_in)
    p_in = {0: c0 * pm_in, 2: c2 * pm_in, 4: c4 * pm_in}

    mat = build_mesh_window_matrix(
        fps, k_in, weights=w, ells=ELLS, ells_in=ELLS, los="endpoint"
    )
    pred = mat.apply(p_in)

    # Exact 3D convolution on the full FFT grid with tilted mu = khat . los_dir
    full_axes = [2.0 * np.pi * np.fft.fftfreq(n, d=L / n) for n, L in zip(ndim, blen)]
    kx, ky, kz = np.meshgrid(*full_axes, indexing="ij")
    km = np.sqrt(kx**2 + ky**2 + kz**2)
    mu = np.zeros_like(km)
    nz = km > 0
    mu[nz] = (kx[nz] * los_dir[0] + ky[nz] * los_dir[1] + kz[nz] * los_dir[2]) / km[nz]
    p_true = _cdm_like(km) * (b + f_g * mu**2) ** 2
    w_k = np.fft.fftn(w, norm="forward")
    conv_full = np.real(
        np.fft.fftn(np.fft.ifftn(p_true) * np.fft.ifftn(np.abs(w_k) ** 2))
    ) * int(np.prod(ndim))
    nz_r = ndim[2] // 2 + 1
    R = float(power_weights_renorm(w, w))
    p3d_conv = R * conv_full[..., :nz_r]
    mu_r = mu[..., :nz_r]

    p0_ref = _bin(fps, p3d_conv)
    for ell in ELLS:
        ref_ell = _bin(fps, p3d_conv * (2 * ell + 1) * eval_legendre(ell, mu_r))
        rel_p0 = np.abs(pred[ell] - ref_ell) / np.maximum(np.abs(p0_ref), 1e-30)
        assert (
            float(np.nanmedian(rel_p0)) < 3.0e-3
        ), f"ell={ell}: med |d/P0| = {np.nanmedian(rel_p0):.4e}"

    # Verify W_{ell, 0} alone misses Kaiser P_2 completely
    mat0 = build_mesh_window_matrix(
        fps, k_in, weights=w, ells=ELLS, ells_in=(0,), los="endpoint"
    )
    pred0 = mat0.apply({0: p_in[0]})
    p2_ref = _bin(fps, p3d_conv * 5.0 * eval_legendre(2, mu_r))
    assert float(np.nanmedian(np.abs(pred0[2] - p2_ref) / np.abs(p2_ref))) > 0.5


@pytest.mark.parametrize("scheme", ["nnb", "cic", "tsc"])
def test_mas_out_deconvolve_mas_matches_explicit_and_plane_wave(scheme):
    """deconvolve_mas=True in MAS-out matches explicit build and plane-wave transfer."""
    from meer21cm.grid import (
        fourier_window_for_assignment,
        project_particle_to_regular_grid,
    )
    from meer21cm.window import build_mesh_window_mas_out, propose_mesh_k_in

    ndim = (16, 16, 16)
    blen = (240.0, 240.0, 240.0)
    # Dense uniform off-grid particle lattice (4 cells/axis = 64/voxel) inside [30, 210]^3
    g1 = np.linspace(30.0, 210.0, 48, endpoint=False) + 1.875
    gx, gy, gz = np.meshgrid(g1, g1, g1, indexing="ij")
    pos = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    # Smooth non-uniform cell weights (~10x contrast)
    u = (pos - 120.0) / 90.0
    cell_w = 0.2 + 2.0 * np.exp(-2.0 * np.sum(u**2, axis=1))

    # Plane-wave transfer test: exp(i q0 . x_b) -> MAS deposit -> |F0(q0)|^2 / |F0_raw(q0)|^2 == W_MAS(q0)^2
    ix, iy, iz = 2, 3, 2
    fps = FieldPowerSpectrum(
        np.ones(ndim, dtype="f8"),
        blen,
        los="endpoint",
        los_observer=np.array([-120.0, -120.0, 450.0]),
        _skip_specification=True,
    )
    fps.grid_scheme = scheme
    fps.pix_coor_in_box = pos
    q0 = np.array([fps.k_vec[0][ix], fps.k_vec[1][iy], fps.k_vec[2][iz]], dtype=float)
    ph = pos @ q0
    m_re, w_mas_grid, _ = project_particle_to_regular_grid(
        pos,
        blen,
        ndim,
        grid_scheme=scheme,
        particle_mass=np.cos(ph),
        particle_weights=cell_w,
        average=False,
    )
    m_im, _, _ = project_particle_to_regular_grid(
        pos,
        blen,
        ndim,
        grid_scheme=scheme,
        particle_mass=np.sin(ph),
        particle_weights=cell_w,
        average=False,
    )
    f0_dep = np.fft.fftn(m_re + 1j * m_im, norm="forward")[ix, iy, iz]
    f0_raw = np.sum(cell_w * np.exp(1j * ph) * np.exp(-1j * ph)) / float(np.prod(ndim))
    w_mas_rfft = fourier_window_for_assignment(ndim, scheme)
    w_mas2_q0 = float(w_mas_rfft[ix, iy, iz] ** 2)
    ratio = float(np.abs(f0_dep) ** 2 / np.abs(f0_raw) ** 2)
    assert np.isclose(
        ratio, w_mas2_q0, rtol=3e-2
    ), f"scheme={scheme}: realized |F0|^2/|F0_raw|^2 = {ratio:.5f} != W_MAS^2 = {w_mas2_q0:.5f}"

    # API equivalence: build_mesh_window_mas_out(..., deconvolve_mas=True) == explicit build
    fps.weights_1 = w_mas_grid
    fps.k1dbins = np.linspace(0.03, 0.14, 5)
    kw = np.ones_like(fps.k_mode, dtype=float)
    kw[0, 0, 0] = 0.0
    fps.k1dweights = kw
    k_in = propose_mesh_k_in(fps, n=12)

    mat_api = build_mesh_window_mas_out(
        fps,
        k_in,
        renorm_weights=w_mas_grid,
        ells=ELLS,
        ells_in=ELLS,
        los="endpoint",
        deconvolve_mas=True,
    )
    mat_ref = build_mesh_window_matrix(
        fps,
        k_in,
        weights=w_mas_grid,
        renorm_weights=w_mas_grid,
        ells=ELLS,
        ells_in=ELLS,
        los="endpoint",
        out_mode_scale=w_mas_rfft**2,
        deconvolve_mas=True,
        w_mas=w_mas_rfft,
    )
    np.testing.assert_allclose(
        mat_api.matrix,
        mat_ref.matrix,
        rtol=1e-12,
        atol=1e-12 * max(float(np.max(np.abs(mat_ref.matrix))), 1.0),
    )

    # Non-uniform cell_w: unit-mass MAS-out differs significantly from weighted deconvolve_mas
    mat_unit = build_mesh_window_mas_out(
        fps,
        k_in,
        renorm_weights=w_mas_grid,
        ells=(0,),
        ells_in=(0,),
        los="endpoint",
        particle_mass=None,
        deconvolve_mas=False,
    )
    mat_weighted_ngp = build_mesh_window_mas_out(
        fps,
        k_in,
        renorm_weights=w_mas_grid,
        ells=(0,),
        ells_in=(0,),
        los="endpoint",
        particle_mass=cell_w,
        deconvolve_mas=False,
    )
    p_cdm = 1.0 / (1.0 + (k_in / 0.05) ** 2)
    p0_in = {0: p_cdm}
    p_dec = mat_api.apply({0: p_cdm, 2: np.zeros_like(k_in), 4: np.zeros_like(k_in)})[0]
    p_wngp = mat_weighted_ngp.apply(p0_in)[0]
    p_unit = mat_unit.apply(p0_in)[0]
    # Weighted NGP and deconvolve_mas track each other closely, while unit-mass is far off
    assert float(np.median(np.abs(p_dec / p_wngp - 1.0))) < 0.05
    assert float(np.median(np.abs(p_dec / p_unit - 1.0))) > 0.25

    with pytest.raises(ValueError, match="deconvolve_mas=True"):
        build_mesh_window_mas_out(
            fps,
            k_in,
            renorm_weights=w_mas_grid,
            raw_comb=w_mas_grid,
            deconvolve_mas=True,
        )


def test_mas_out_deconvolve_mas_cross_weights_2():
    """build_mesh_window_mas_out(..., deconvolve_mas=True) supports asymmetric weights_2 cross."""
    from meer21cm.grid import fourier_window_for_assignment
    from meer21cm.window import build_mesh_window_mas_out, propose_mesh_k_in

    ndim = (10, 10, 10)
    blen = np.array([200.0, 200.0, 200.0], dtype=float)
    g = [np.linspace(-1.0, 1.0, n) for n in ndim]
    X, Y, Z = np.meshgrid(*g, indexing="ij")
    w1 = np.exp(-1.5 * (X**2 + Y**2 + Z**2))
    w2 = np.exp(-1.5 * ((X - 0.35) ** 2 + (Y + 0.15) ** 2 + (Z - 0.25) ** 2))

    fps = FieldPowerSpectrum(
        np.zeros(ndim),
        blen,
        weights_1=w1,
        weights_2=w2,
        los="endpoint",
        los_observer=np.array([0.0, 0.0, 600.0]),
    )
    fps.grid_scheme = "cic"
    fps.k1dbins = np.linspace(0.03, 0.14, 5)
    kw = np.ones_like(fps.k_mode, dtype=float)
    kw[0, 0, 0] = 0.0
    fps.k1dweights = kw
    k_in = propose_mesh_k_in(fps, n=10)
    w_mas = fourier_window_for_assignment(ndim, "cic")

    mat_ep = build_mesh_window_mas_out(
        fps,
        k_in,
        renorm_weights=w1,
        renorm_weights_2=w2,
        ells=(0, 1, 2, 4),
        ells_in=(0, 2, 4),
        los="endpoint",
        deconvolve_mas=True,
    )
    ref_ep = build_mesh_window_matrix(
        fps,
        k_in,
        weights=w1,
        weights_2=w2,
        renorm_weights=w1,
        renorm_weights_2=w2,
        ells=(0, 1, 2, 4),
        ells_in=(0, 2, 4),
        los="endpoint",
        out_mode_scale=w_mas**2,
        deconvolve_mas=True,
        w_mas=w_mas,
    )
    np.testing.assert_allclose(mat_ep.matrix, ref_ep.matrix, rtol=1e-12, atol=1e-12)

    mat_fp = build_mesh_window_mas_out(
        fps,
        k_in,
        renorm_weights=w1,
        renorm_weights_2=w2,
        ells=(0, 1, 2, 4),
        ells_in=(0, 2, 4),
        los="firstpoint",
        deconvolve_mas=True,
    )
    # Asymmetric footprints generate non-zero odd dipole (ell=1) that differs between endpoint/firstpoint
    n_out = len(fps.k1dbins) - 1
    p1_ep = mat_ep.matrix[n_out : 2 * n_out, :]
    p1_fp = mat_fp.matrix[n_out : 2 * n_out, :]
    assert float(np.max(np.abs(p1_ep))) > 1e-3
    assert not np.allclose(p1_ep, p1_fp)


def test_map_sampling_shot_diagonal_odd_nz_matches_full_fft():
    """map_sampling_shot_diagonal handles odd Nz without dropping the top rFFT kz plane."""
    from meer21cm.window import map_sampling_shot_diagonal

    ndim = (7, 7, 7)  # odd Nz: top rFFT plane nzg == 3 has a conjugate partner -3!
    blen = np.array([140.0, 140.0, 140.0], dtype=float)
    rng = np.random.default_rng(42)
    w = np.ones(ndim, dtype=float)
    n_cell = 40
    pix = rng.uniform(25.0, 115.0, size=(n_cell, 3))
    map_m2 = np.ones(n_cell, dtype=float)

    fps = FieldPowerSpectrum(
        np.zeros(ndim),
        blen,
        weights_1=w,
        los="endpoint",
        los_observer=np.array([0.0, 0.0, 500.0]),
        _skip_specification=True,
    )
    fps.pix_coor_in_box = pix
    fps.grid_scheme = (
        "nnb"  # pure zero lag (0,0,0) -> sum over modes equals mode multiplicity
    )
    fps.k1dbins = np.linspace(0.04, 0.16, 4)
    kw = np.ones_like(fps.k_mode, dtype=float)
    kw[0, 0, 0] = 0.0
    fps.k1dweights = kw
    rfft_shape = (ndim[0], ndim[1], ndim[2] // 2 + 1)
    fps.auto_power_matter_model_r = np.ones(rfft_shape, dtype=float)

    # For odd Nz=7, top rFFT plane nz_top=3 is NOT Nyquist (it has conjugate partner -3),
    # so placing unit power on (0, 0, nz_top) must give the exact same multiplicity (2)
    # as placing unit power on interior plane (0, 0, 1)!
    nz_top = ndim[2] // 2
    ms_top = np.zeros(rfft_shape, dtype=float)
    ms_top[0, 0, nz_top] = 1.0
    ms_int = np.zeros(rfft_shape, dtype=float)
    ms_int[0, 0, 1] = 1.0
    k_in = np.array([0.05, 0.5])

    r_top = map_sampling_shot_diagonal(
        fps, weights=w, mode_scale=ms_top, map_m2=map_m2, k_in=k_in
    )
    r_int = map_sampling_shot_diagonal(
        fps, weights=w, mode_scale=ms_int, map_m2=map_m2, k_in=k_in
    )
    assert np.all(np.isfinite(r_top["full"]))
    assert float(np.max(np.abs(r_top["full"]))) > 0.0
    np.testing.assert_allclose(r_top["full"], r_int["full"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        r_top["cols"].sum(axis=0), r_int["cols"].sum(axis=0), rtol=1e-12, atol=1e-12
    )


def test_accumulate_cubes_presum_and_q_batched_match_column_sum():
    """Fast pre-sum want='cubes' and q_batched matrix path match column-by-column sums to <1e-12."""
    from meer21cm.window import (
        accumulate_mesh_window_cubes,
        accumulate_mesh_window_matrices,
        sum_mesh_window_cubes,
    )

    weights = _asymmetric_mask((10, 10, 10), (200.0, 200.0, 200.0))
    fps = FieldPowerSpectrum(
        np.zeros((10, 10, 10)),
        np.array([200.0, 200.0, 200.0]),
        weights_1=weights,
        los="endpoint",
        los_observer=np.array([-100.0, -100.0, 350.0]),
        _skip_specification=True,
    )
    fps.k1dbins = np.linspace(0.03, 0.14, 5)
    kw = np.ones_like(fps.k_mode, dtype=float)
    kw[0, 0, 0] = 0.0
    fps.k1dweights = kw

    k_in = np.linspace(0.02, 0.25, 8)
    theory_ells = {
        0: 100.0 / (1.0 + (k_in / 0.05) ** 2),
        2: 40.0 / (1.0 + (k_in / 0.05) ** 2),
        4: 8.0 / (1.0 + (k_in / 0.05) ** 2),
    }
    rng = np.random.default_rng(17)
    rfft_shape = fps.k_mode.shape
    diag_c = {
        (ell, m): rng.normal(scale=1e-2, size=rfft_shape)
        for ell in (0, 2, 4)
        for m in range(-ell, ell + 1)
    }

    # 1. Multi-ell' with wide_angle=True + diag_correction: pre-sum vs column-by-column
    for wa in (False, True):
        fast = accumulate_mesh_window_cubes(
            fps,
            k_in,
            weights=weights,
            ells=(0, 2, 4),
            ells_in=(0, 2, 4),
            los="endpoint",
            wide_angle=wa,
            diag_correction=diag_c,
            theory_ells=theory_ells,
        )
        partials = [
            accumulate_mesh_window_cubes(
                fps,
                k_in,
                weights=weights,
                ells=(0, 2, 4),
                ells_in=(0, 2, 4),
                los="endpoint",
                wide_angle=wa,
                diag_correction=diag_c,
                theory_ells=theory_ells,
                columns=[j],
            )
            for j in range(len(k_in))
        ]
        ref = sum_mesh_window_cubes(partials)
        for ell in (0, 2, 4):
            scale = max(float(np.max(np.abs(ref[ell]))), 1.0)
            np.testing.assert_allclose(
                fast[ell], ref[ell], rtol=1e-12, atol=1e-12 * scale
            )

    # 2. leg_scale + theory_kmu fast pre-sum vs column-by-column
    leg_s = {
        (ell, m): 1.0 + 0.05 * rng.normal(size=rfft_shape)
        for ell in (0, 2)
        for m in range(-ell, ell + 1)
    }
    pk_mu = 100.0 / (1.0 + (fps.k_mode / 0.06) ** 2)
    fast_kmu = accumulate_mesh_window_cubes(
        fps,
        k_in,
        weights=weights,
        ells=(0, 2),
        ells_in=(0,),
        los="firstpoint",
        leg_scale=leg_s,
        theory_kmu=pk_mu,
    )
    ref_kmu = sum_mesh_window_cubes(
        [
            accumulate_mesh_window_cubes(
                fps,
                k_in,
                weights=weights,
                ells=(0, 2),
                ells_in=(0,),
                los="firstpoint",
                leg_scale=leg_s,
                theory_kmu=pk_mu,
                columns=[j],
            )
            for j in range(len(k_in))
        ]
    )
    for ell in (0, 2):
        scale = max(float(np.max(np.abs(ref_kmu[ell]))), 1.0)
        np.testing.assert_allclose(
            fast_kmu[ell], ref_kmu[ell], rtol=1e-12, atol=1e-12 * scale
        )

    # 3. Batched q_batched matrix path matches chunked column accumulation (wide_angle=True)
    mat_full = build_mesh_window_matrix(
        fps,
        k_in,
        weights=weights,
        ells=(0, 2, 4),
        ells_in=(0, 2, 4),
        los="endpoint",
        wide_angle=True,
    )
    mat_chunks = accumulate_mesh_window_matrices(
        [
            build_mesh_window_matrix(
                fps,
                k_in,
                weights=weights,
                ells=(0, 2, 4),
                ells_in=(0, 2, 4),
                los="endpoint",
                wide_angle=True,
                columns=ch,
            )
            for ch in ([0, 1, 2, 3], [4, 5, 6, 7])
        ]
    )
    mat_chunks.resum_input_odd_wide_angle(los="endpoint", d=1.0, ells_even=(0, 2, 4))
    np.testing.assert_allclose(
        mat_full.matrix, mat_chunks.matrix, rtol=1e-12, atol=1e-12
    )


def test_mesh_window_nonbatched_fallback_workers_and_k_in_regimes():
    """Pins the non-batched ell'>0 fallback path (large boxes / out_bin_weights),
    list_mesh_window_columns, (g, j) chunks, progress callback, 1D theory cubes,
    explicit weights_2 / out_mode_scale_extra, accumulate guards, and propose_mesh_k_in.
    """
    from meer21cm.window import (
        DiscreteShellWindowMatrix,
        accumulate_mesh_window_cubes,
        accumulate_mesh_window_matrices,
        build_mesh_window_mas_out,
        list_mesh_window_columns,
        propose_mesh_k_in,
        sum_mesh_window_cubes,
    )

    ndim = (10, 10, 10)
    blen = (120.0, 120.0, 120.0)
    w = _asymmetric_mask(ndim, blen)
    w2 = np.flip(w, axis=0).copy()
    fps = FieldPowerSpectrum(
        np.ones(ndim, dtype="f8"),
        blen,
        weights_1=w,
        los="endpoint",
        los_observer=np.array([-60.0, -60.0, 220.0]),
        _skip_specification=True,
    )
    fps.k1dbins = np.linspace(0.05, 0.22, 4)
    fps.k1dweights = np.ones_like(fps.k_mode, dtype=float)
    fps.k1dweights[0, 0, 0] = 0.0
    k_in = propose_mesh_k_in(fps, n=8)
    n_out = len(fps.k1dbins) - 1
    rfft_shape = fps.k_mode.shape
    rng = np.random.default_rng(31)

    # 1. Non-batched ell'>0 fallback parity (out_bin_weights forces use_fast_valid=False)
    #    including leg_scale on ell'=0 and multi-pole ells_in=(0, 2, 4)!
    leg_s = {
        (ell, m): 1.0 + 0.03 * rng.normal(size=rfft_shape)
        for ell in (0, 2, 4)
        for m in range(-ell, ell + 1)
    }
    mat_batched = build_mesh_window_matrix(
        fps,
        k_in,
        weights=w,
        weights_2=w2,
        ells=(0, 2, 4),
        ells_in=(0, 2, 4),
        los="endpoint",
        leg_scale=leg_s,
    )
    mat_nonbatched = build_mesh_window_matrix(
        fps,
        k_in,
        weights=w,
        weights_2=w2,
        ells=(0, 2, 4),
        ells_in=(0, 2, 4),
        los="endpoint",
        out_bin_weights=[w] * n_out,
        leg_scale=leg_s,
    )
    np.testing.assert_allclose(
        mat_nonbatched.matrix, mat_batched.matrix, rtol=1e-12, atol=1e-12
    )

    # 2. list_mesh_window_columns across plain, in_group_index, in_group_scale, column_empty & guard
    assert list_mesh_window_columns(5) == [0, 1, 2, 3, 4]
    gi = np.zeros(fps.k_mode.size, dtype=int)
    gi[::2] = 0
    gi[1::2] = 2  # group 1 intentionally empty!
    k_flat = fps.k_mode.ravel()
    edges = np.concatenate(([0.0], 0.5 * (k_in[:-1] + k_in[1:]), [np.inf]))
    in_shell = [
        (k_flat >= edges[j]) & (k_flat < edges[j + 1]) for j in range(len(k_in))
    ]
    cols_gi = list_mesh_window_columns(
        len(k_in),
        in_group_index=gi,
        in_shell=in_shell,
        in_bin_weights=lambda j, g: None if (j == 0 and g == 0) else w,
    )
    assert all(g in (0, 2) for g, _ in cols_gi)
    assert (0, 0) not in cols_gi
    cols_sc = list_mesh_window_columns(
        3,
        in_group_scale=[np.ones(rfft_shape), np.ones(rfft_shape)],
        column_empty=lambda j, g: (j == 1 and g == 1),
    )
    assert (1, 1) not in cols_sc and len(cols_sc) == 5
    with pytest.raises(ValueError, match="require in_group_index"):
        list_mesh_window_columns(3, in_bin_weights=lambda j, g: w)

    # 3. 1D theory= cubes + progress callback + (g, j) column chunks
    seen = []
    th1d = 100.0 * (k_in / 0.1) ** (-1.2)
    cubes_1d = accumulate_mesh_window_cubes(
        fps,
        k_in,
        weights=w,
        ells=(0, 2),
        ells_in=(0,),
        theory=th1d,
        progress=lambda: seen.append(1),
    )
    assert len(seen) == len(k_in)
    mat_0 = build_mesh_window_matrix(fps, k_in, weights=w, ells=(0, 2), ells_in=(0,))
    pred_0 = mat_0.apply({0: th1d})
    for ell in (0, 2):
        np.testing.assert_allclose(_bin(fps, cubes_1d[ell]), pred_0[ell], rtol=1e-12)

    # (g, j) column chunks with in_group_index + in_bin_weights
    gi_2 = (np.arange(fps.k_mode.size) % 2).reshape(rfft_shape)
    all_gj = list_mesh_window_columns(
        len(k_in), in_group_index=gi_2, in_shell=in_shell, in_bin_weights=lambda j, g: w
    )
    mid = len(all_gj) // 2
    p_a = build_mesh_window_matrix(
        fps,
        k_in,
        weights=w,
        ells=(0, 2),
        in_group_index=gi_2,
        in_bin_weights=lambda j, g: w,
        columns=all_gj[:mid],
    )
    p_b = build_mesh_window_matrix(
        fps,
        k_in,
        weights=w,
        ells=(0, 2),
        in_group_index=gi_2,
        in_bin_weights=lambda j, g: w,
        columns=all_gj[mid:],
    )
    p_sum = accumulate_mesh_window_matrices([p_a, p_b])
    np.testing.assert_allclose(p_sum.matrix, mat_0.matrix, rtol=1e-12, atol=1e-12)

    # 4. MAS-out explicit weights_2 & out_mode_scale_extra (+ shape mismatch guard)
    fps.grid_scheme = "cic"
    extra_s = 1.0 + 0.1 * rng.random(rfft_shape)
    mat_ex = build_mesh_window_mas_out(
        fps,
        k_in,
        renorm_weights=w,
        renorm_weights_2=w2,
        weights_2=w2,
        raw_comb=w,
        ells=(0, 2),
        out_mode_scale_extra=extra_s,
    )
    assert mat_ex.matrix.shape == (2 * n_out, len(k_in))
    with pytest.raises(ValueError, match="out_mode_scale_extra shape"):
        build_mesh_window_mas_out(
            fps,
            k_in,
            renorm_weights=w,
            raw_comb=w,
            out_mode_scale_extra=np.ones((2, 2, 2)),
        )

    # 5. accumulate_mesh_window_matrices offset propagation & error guards
    m_off1 = DiscreteShellWindowMatrix(
        matrix=np.ones((2, 3)),
        k_in=np.array([0.1, 0.2, 0.3]),
        k_out=np.array([0.15, 0.25]),
        nmodes=np.array([4.0, 8.0]),
        ells=(0,),
        offset=None,
    )
    m_off2 = DiscreteShellWindowMatrix(
        matrix=2.0 * np.ones((2, 3)),
        k_in=np.array([0.1, 0.2, 0.3]),
        k_out=np.array([0.15, 0.25]),
        nmodes=np.array([4.0, 8.0]),
        ells=(0,),
        offset={0: np.array([5.0, 6.0])},
    )
    m_acc = accumulate_mesh_window_matrices([m_off1, m_off2])
    np.testing.assert_allclose(m_acc.matrix, 3.0)
    np.testing.assert_allclose(m_acc.offset[0], [5.0, 6.0])
    with pytest.raises(ValueError, match="at least one matrix"):
        accumulate_mesh_window_matrices([])
    with pytest.raises(ValueError, match="mismatched matrix shapes"):
        accumulate_mesh_window_matrices(
            [
                m_off1,
                DiscreteShellWindowMatrix(
                    matrix=np.ones((2, 2)),
                    k_in=np.array([0.1, 0.2]),
                    k_out=np.array([0.15, 0.25]),
                    nmodes=np.array([4.0, 8.0]),
                    ells=(0,),
                ),
            ]
        )
    with pytest.raises(ValueError, match="mismatched k_in"):
        accumulate_mesh_window_matrices(
            [
                m_off1,
                DiscreteShellWindowMatrix(
                    matrix=np.ones((2, 3)),
                    k_in=np.array([0.1, 0.2, 0.4]),
                    k_out=np.array([0.15, 0.25]),
                    nmodes=np.array([4.0, 8.0]),
                    ells=(0,),
                ),
            ]
        )
    with pytest.raises(ValueError, match="at least one partial"):
        sum_mesh_window_cubes([])

    # 6. propose_mesh_k_in without k1dweights, small n_above, and missing k1dbins guard
    fps.k1dweights = None
    k_no_w = propose_mesh_k_in(fps, n=6)
    assert k_no_w[-1] >= float(np.max(fps.k_mode))
    assert np.all(np.diff(k_no_w) > 0)
    fps.k1dbins = None
    with pytest.raises(ValueError, match="k1dbins is required"):
        propose_mesh_k_in(fps, n=8)
