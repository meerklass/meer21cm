"""Tests for real spherical harmonics and LOS unit vectors."""

import numpy as np
import pytest
from scipy.special import eval_legendre

from meer21cm.spherical import (
    get_real_Ylm,
    los_distances_from_observer,
    real_gaunt,
    real_gaunt_expansion,
    real_gaunt_table,
    unit_khat_from_k_vec,
    unit_los_from_observer,
    unit_vectors_from_components,
)


def test_y00_is_constant():
    Y00 = get_real_Ylm(0, 0, modules="scipy")
    rng = np.random.default_rng(0)
    n = rng.normal(size=(3, 16))
    n /= np.linalg.norm(n, axis=0, keepdims=True)
    vals = Y00(n[0], n[1], n[2])
    np.testing.assert_allclose(vals, 1.0 / np.sqrt(4.0 * np.pi))


def test_real_ylm_addition_theorem():
    rng = np.random.default_rng(1)
    k = rng.normal(size=3)
    n = rng.normal(size=3)
    k /= np.linalg.norm(k)
    n /= np.linalg.norm(n)
    mu = float(np.dot(k, n))
    for ell in (0, 1, 2, 3, 4):
        s = 0.0
        for m in range(-ell, ell + 1):
            Ylm = get_real_Ylm(ell, m, modules="scipy")
            s += float(Ylm(*k) * Ylm(*n))
        expected = (2 * ell + 1) / (4.0 * np.pi) * float(eval_legendre(ell, mu))
        np.testing.assert_allclose(s, expected, rtol=1e-10, atol=1e-12)


def test_get_real_ylm_rejects_bad_m_and_modules():
    import pytest

    with pytest.raises(ValueError, match="\\|m\\|"):
        get_real_Ylm(2, 3, modules="scipy")
    with pytest.raises(ValueError, match="modules"):
        get_real_Ylm(1, 0, modules="numpy")


def test_unit_los_and_khat():
    x_vec = (np.array([0.5, 1.5]), np.array([0.5, 1.5]), np.array([0.5, 1.5]))
    nx, ny, nz = unit_los_from_observer(x_vec, (0.0, 0.0, 10.0))
    assert nx.shape == (2, 2, 2)
    norms = np.sqrt(nx**2 + ny**2 + nz**2)
    np.testing.assert_allclose(norms, 1.0)
    # far +z observer → n̂ ≈ z-hat
    np.testing.assert_allclose(nz, 1.0, atol=0.2)
    zx, zy, zz = unit_vectors_from_components(0.0, 0.0, 0.0)
    assert zx == 0.0 and zy == 0.0 and zz == 0.0
    k_vec = (
        np.array([0.0, 1.0]),
        np.array([0.0, -1.0]),
        np.array([0.0, 0.5]),
    )
    khx, khy, khz = unit_khat_from_k_vec(k_vec)
    assert khx.shape == (2, 2, 2)
    # k=0 mode
    assert khx[0, 0, 0] == 0.0


def test_los_distances_from_observer():
    x_vec = (np.array([1.0, 2.0]), np.array([-1.0, 3.0]), np.array([0.5, 4.5]))
    obs = np.array([10.0, -20.0, 30.0])
    dist = los_distances_from_observer(x_vec, obs)
    assert dist.shape == (2, 2, 2)
    xx, yy, zz = np.meshgrid(*x_vec, indexing="ij")
    expected = np.sqrt((xx + obs[0]) ** 2 + (yy + obs[1]) ** 2 + (zz + obs[2]) ** 2)
    np.testing.assert_allclose(dist, expected, rtol=1e-13, atol=1e-13)
    nx, ny, nz = unit_los_from_observer(x_vec, obs)
    np.testing.assert_allclose(nx * dist, xx + obs[0], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(ny * dist, yy + obs[1], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(nz * dist, zz + obs[2], rtol=1e-13, atol=1e-13)


def test_real_gaunt_expansion_identity_and_symmetry():
    """Real Gaunt expansion matches Y_{l1,m1} Y_{l2,m2} to machine precision."""
    rng = np.random.default_rng(42)
    n = rng.normal(size=(3, 25))
    n /= np.linalg.norm(n, axis=0, keepdims=True)
    Y_vals = {}
    for L in range(9):
        for M in range(-L, L + 1):
            Y_vals[(L, M)] = np.broadcast_to(
                np.asarray(get_real_Ylm(L, M)(n[0], n[1], n[2]), dtype=float),
                (n.shape[1],),
            )

    max_err = 0.0
    for l1 in range(5):
        for l2 in range(5):
            for m1 in range(-l1, l1 + 1):
                for m2 in range(-l2, l2 + 1):
                    terms = real_gaunt_expansion(l1, m1, l2, m2)
                    recon = np.zeros(n.shape[1], dtype=float)
                    for L, M, g in terms:
                        assert abs(l1 - l2) <= L <= l1 + l2
                        assert (l1 + l2 + L) % 2 == 0
                        recon += g * Y_vals[(L, M)]
                        # Full permutation symmetry of the triple integral
                        assert np.isclose(
                            g, real_gaunt(l2, m2, l1, m1, L, M), rtol=1e-12, atol=1e-13
                        )
                        assert np.isclose(
                            g, real_gaunt(L, M, l1, m1, l2, m2), rtol=1e-12, atol=1e-13
                        )
                    err = float(
                        np.max(np.abs(recon - Y_vals[(l1, m1)] * Y_vals[(l2, m2)]))
                    )
                    max_err = max(max_err, err)
    assert max_err < 1e-12, f"max Gaunt reconstruction error {max_err:.3e}"

    # Minimal needed_LM for even (0, 2, 4) x (0, 2, 4): even L in {0, 2, 4, 6, 8} => 45 modes
    needed_LM, grouped = real_gaunt_table((0, 2, 4), (0, 2, 4))
    assert len(needed_LM) == 1 + 5 + 9 + 13 + 17
    assert all(L % 2 == 0 for L, _ in needed_LM)
    assert (4, 0, 4) in grouped


def test_sympy_vs_scipy_ylm_parity_and_gaunt_selection_rules():
    """Explicit sympy vs scipy Y_lm match to <1e-13; forbidden Gaunt triples vanish."""
    from meer21cm.spherical import _real_gaunt_block, real_gaunt, real_gaunt_expansion

    rng = np.random.default_rng(77)
    n = rng.normal(size=(3, 128))
    n /= np.linalg.norm(n, axis=0, keepdims=True)
    x, y, z = n

    for ell in range(5):
        for m in range(-ell, ell + 1):
            y_sp = np.broadcast_to(
                np.asarray(get_real_Ylm(ell, m, modules="sympy")(x, y, z), dtype=float),
                x.shape,
            )
            y_sc = np.broadcast_to(
                np.asarray(get_real_Ylm(ell, m, modules="scipy")(x, y, z), dtype=float),
                x.shape,
            )
            np.testing.assert_allclose(y_sp, y_sc, rtol=1e-13, atol=1e-13)

    # Triangle-, parity-, and m-violating triples must return exact 0.0
    assert real_gaunt(0, 0, 0, 0, 2, 0) == 0.0
    assert real_gaunt(1, 0, 1, 0, 1, 0) == 0.0
    assert real_gaunt(2, 0, 2, 0, 2, 1) == 0.0

    with pytest.raises(ValueError, match="non-negative"):
        _real_gaunt_block(-1, 0)
    with pytest.raises(ValueError, match=r"\|m\| <= ell"):
        real_gaunt_expansion(1, 2, 0, 0)
