"""
Real spherical harmonics and unit-vector helpers for Yamamoto multipoles.

``get_real_Ylm`` follows pypower / nbodykit (Hand et al. real-Ylm convention).
Sympy + numexpr are used when installed; otherwise scipy ``lpmv``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import lpmv

__all__ = [
    "get_real_Ylm",
    "los_distances_from_observer",
    "real_gaunt",
    "real_gaunt_expansion",
    "real_gaunt_table",
    "unit_khat_from_k_vec",
    "unit_los_from_observer",
    "unit_vectors_from_components",
]


def get_real_Ylm(
    ell: int, m: int, modules: str | None = None
) -> Callable[..., NDArray]:
    """
    Return a function that evaluates the real spherical harmonic :math:`Y_{\\ell m}`.

    Adapted from pypower ``fft_power.get_real_Ylm`` / nbodykit.

    Parameters
    ----------
    ell : int
        Degree.
    m : int
        Order; ``|m| <= ell``.
    modules : {'sympy', 'scipy', None}, optional
        If ``None``, use sympy (+ numexpr) when available, else scipy.

    Returns
    -------
    Ylm : callable
        ``Ylm(xhat, yhat, zhat)`` on unit-normalised Cartesian components.
    """
    ell_i = int(ell)
    m_i = int(m)
    if abs(m_i) > ell_i:
        raise ValueError(f"Require |m| <= ell; got ell={ell_i}, m={m_i}")
    mod_key = None if modules is None else str(modules)
    return _get_real_Ylm_cached(ell_i, m_i, mod_key)


@lru_cache(maxsize=256)
def _get_real_Ylm_cached(
    ell: int, m: int, modules: str | None
) -> Callable[..., NDArray]:
    amp = np.sqrt((2 * ell + 1) / (4.0 * np.pi))
    if m != 0:
        fac = 1
        for n in range(ell - abs(m) + 1, ell + abs(m) + 1):
            fac *= n
        amp *= np.sqrt(2.0 / fac)

    sp = None
    if modules is None:
        try:
            import sympy as sp  # noqa: F401
        except ImportError:
            sp = None
        else:
            import sympy as sp
    elif "sympy" in str(modules):
        import sympy as sp
    elif "scipy" not in str(modules):
        raise ValueError('modules must be one of ["sympy", "scipy", None]')

    if sp is None:

        def Ylm(xhat, yhat, zhat):
            toret = amp * ((-1) ** m) * lpmv(abs(m), ell, zhat)
            phi = np.arctan2(yhat, xhat)
            if m < 0:
                toret = toret * np.sin(abs(m) * phi)
            elif m > 0:
                toret = toret * np.cos(m * phi)
            return toret

        Ylm.l = ell  # type: ignore[attr-defined]
        Ylm.m = m  # type: ignore[attr-defined]
        return Ylm

    x, y, z, r = sp.symbols("x y z r", real=True, positive=True)
    xhat_s, yhat_s, zhat_s = sp.symbols("xhat yhat zhat", real=True, positive=True)
    phi, theta = sp.symbols("phi theta")
    defs = [
        (sp.sin(phi), y / sp.sqrt(x**2 + y**2)),
        (sp.cos(phi), x / sp.sqrt(x**2 + y**2)),
        (sp.cos(theta), z / sp.sqrt(x**2 + y**2 + z**2)),
    ]
    expr = ((-1) ** m) * sp.assoc_legendre(ell, abs(m), sp.cos(theta))
    if m < 0:
        expr *= sp.expand_trig(sp.sin(abs(m) * phi))
    elif m > 0:
        expr *= sp.expand_trig(sp.cos(m * phi))
    expr = sp.together(expr.subs(defs)).subs(x**2 + y**2 + z**2, r**2)
    expr = amp * expr.expand().subs([(x / r, xhat_s), (y / r, yhat_s), (z / r, zhat_s)])
    try:
        import numexpr  # noqa: F401
    except ImportError:
        numexpr = None
    Ylm = sp.lambdify(
        (xhat_s, yhat_s, zhat_s),
        expr,
        modules="numexpr" if numexpr is not None else ["scipy", "numpy"],
    )
    Ylm.expr = expr  # type: ignore[attr-defined]
    Ylm.l = ell  # type: ignore[attr-defined]
    Ylm.m = m  # type: ignore[attr-defined]
    return Ylm


def unit_vectors_from_components(
    x: ArrayLike, y: ArrayLike, z: ArrayLike
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    """Return unit vectors ``(x, y, z) / |r|``, with zeros where ``|r|=0``."""
    x_np = np.asarray(x, dtype=float)
    y_np = np.asarray(y, dtype=float)
    z_np = np.asarray(z, dtype=float)
    norm = np.sqrt(x_np**2 + y_np**2 + z_np**2)
    out_x = np.zeros_like(x_np, dtype=float)
    out_y = np.zeros_like(y_np, dtype=float)
    out_z = np.zeros_like(z_np, dtype=float)
    good = norm > 0.0
    np.divide(x_np, norm, out=out_x, where=good)
    np.divide(y_np, norm, out=out_y, where=good)
    np.divide(z_np, norm, out=out_z, where=good)
    return out_x, out_y, out_z


def unit_los_from_observer(
    x_vec: Sequence[ArrayLike],
    los_observer: ArrayLike,
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    r"""
    Per-voxel line-of-sight unit vector on a Cartesian mesh.

    .. math::

        \hat n(x) = (x + x_{\mathrm{obs}}) / |x + x_{\mathrm{obs}}|

    ``x_vec`` is the 1D cell-centre coordinate tuple from
    :func:`~meer21cm.power_ops.get_x_vector` (``ij`` meshgrid).
    """
    observer = np.asarray(los_observer, dtype=float).reshape(3)
    xx, yy, zz = np.meshgrid(
        *[np.asarray(c, dtype=float) for c in x_vec], indexing="ij"
    )
    return unit_vectors_from_components(
        xx + observer[0], yy + observer[1], zz + observer[2]
    )


def los_distances_from_observer(
    x_vec: Sequence[ArrayLike],
    los_observer: ArrayLike,
) -> NDArray[np.floating]:
    r"""
    Per-voxel comoving distance :math:`d(x) = |x + x_{\mathrm{obs}}|` on the mesh.

    Uses the same coordinate convention as :func:`unit_los_from_observer`.
    """
    observer = np.asarray(los_observer, dtype=float).reshape(3)
    xx, yy, zz = np.meshgrid(
        *[np.asarray(c, dtype=float) for c in x_vec], indexing="ij"
    )
    return np.sqrt(
        (xx + observer[0]) ** 2 + (yy + observer[1]) ** 2 + (zz + observer[2]) ** 2
    )


@lru_cache(maxsize=64)
def _real_gaunt_block(
    ell1: int, ell2: int
) -> dict[tuple[int, int], tuple[tuple[int, int, float], ...]]:
    """Cached exact real Gaunt expansion for all ``(m1, m2)`` at ``(ell1, ell2)``."""
    l1 = int(ell1)
    l2 = int(ell2)
    if l1 < 0 or l2 < 0:
        raise ValueError(f"Degrees must be non-negative; got ell1={l1}, ell2={l2}")
    l_min = abs(l1 - l2)
    l_max = l1 + l2
    # Exact Gauss-Legendre in mu and uniform trapezoidal in phi:
    # product Y_{l1,m1} Y_{l2,m2} Y_{L,M} has polynomial degree <= l1+l2+l_max
    # in mu and trigonometric degree <= l1+l2+l_max in phi.
    deg_tot = l1 + l2 + l_max
    n_mu = deg_tot // 2 + 2
    n_phi = deg_tot + 2
    mu, w_mu = np.polynomial.legendre.leggauss(n_mu)
    sin_t = np.sqrt(np.maximum(1.0 - mu**2, 0.0))
    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    w_phi = 2.0 * np.pi / n_phi

    x = sin_t[:, None] * np.cos(phi)[None, :]
    y = sin_t[:, None] * np.sin(phi)[None, :]
    z = np.broadcast_to(mu[:, None], x.shape)
    w2d = (w_mu[:, None] * w_phi) * np.ones_like(x)

    needed_L = set(range(l_min, l_max + 1, 2)) | {l1, l2}
    Y_grid: dict[tuple[int, int], NDArray[np.floating]] = {}
    for L in sorted(needed_L):
        for M in range(-L, L + 1):
            Y_grid[(L, M)] = np.broadcast_to(
                np.asarray(get_real_Ylm(L, M)(x, y, z), dtype=float), x.shape
            )

    out: dict[tuple[int, int], tuple[tuple[int, int, float], ...]] = {}
    for m1 in range(-l1, l1 + 1):
        y1 = Y_grid[(l1, m1)]
        for m2 in range(-l2, l2 + 1):
            prod = y1 * Y_grid[(l2, m2)] * w2d
            terms: list[tuple[int, int, float]] = []
            for L in range(l_min, l_max + 1, 2):
                for M in range(-L, L + 1):
                    val = float(np.sum(prod * Y_grid[(L, M)]))
                    if abs(val) > 1e-13:
                        terms.append((L, M, val))
            out[(m1, m2)] = tuple(terms)
    return out


def real_gaunt_expansion(
    ell1: int, m1: int, ell2: int, m2: int
) -> tuple[tuple[int, int, float], ...]:
    r"""
    Sparse real Gaunt expansion of :math:`Y_{\ell_1 m_1}(\hat n)\,Y_{\ell_2 m_2}(\hat n)`.

    Returns tuples ``(L, M, G)`` such that

    .. math::

        Y_{\ell_1 m_1}(\hat n)\,Y_{\ell_2 m_2}(\hat n)
        = \sum_{L, M} G^{\ell_1 m_1, \ell_2 m_2}_{LM}\,Y_{LM}(\hat n),

    in the exact real-spherical-harmonic convention of :func:`get_real_Ylm`.
    """
    l1, m1_i = int(ell1), int(m1)
    l2, m2_i = int(ell2), int(m2)
    if abs(m1_i) > l1 or abs(m2_i) > l2:
        raise ValueError(
            f"Require |m| <= ell; got (ell1={l1}, m1={m1_i}), (ell2={l2}, m2={m2_i})"
        )
    return _real_gaunt_block(l1, l2)[(m1_i, m2_i)]


def real_gaunt(ell1: int, m1: int, ell2: int, m2: int, L: int, M: int) -> float:
    r"""
    Real Gaunt integral :math:`\int_{S^2} Y_{\ell_1 m_1} Y_{\ell_2 m_2} Y_{LM}\,d\Omega`.
    """
    L_i, M_i = int(L), int(M)
    for l_k, m_k, val in real_gaunt_expansion(ell1, m1, ell2, m2):
        if l_k == L_i and m_k == M_i:
            return val
    return 0.0


def real_gaunt_table(
    ells_out: Sequence[int], ells_in: Sequence[int]
) -> tuple[
    list[tuple[int, int]],
    dict[tuple[int, int, int], list[tuple[tuple[int, int], list[tuple[int, float]]]]],
]:
    r"""
    Precompute grouped real Gaunt contraction indices for ``(ells_out, ells_in)``.

    Returns
    -------
    needed_LM : list of (L, M)
        Sorted minimal list of unique harmonics :math:`Y_{LM}` appearing across
        all products :math:`Y_{\ell m} Y_{\ell' m'}` for ``ell in ells_out``
        and ``ell' in ells_in``.
    grouped : dict
        Maps ``(ell, m, ell')`` to a list of ``((L, M), [(m', G), ...])`` so
        that :math:`\sum_{m', L, M} G\,Q_{LM}\,\Phi_{\ell' m'}` can be
        contracted with minimal array multiplications.
    """
    needed_set: set[tuple[int, int]] = set()
    grouped: dict[
        tuple[int, int, int], list[tuple[tuple[int, int], list[tuple[int, float]]]]
    ] = {}
    for ell in ells_out:
        ell_i = int(ell)
        for ellp in ells_in:
            ellp_i = int(ellp)
            block = _real_gaunt_block(ell_i, ellp_i)
            for m in range(-ell_i, ell_i + 1):
                by_lm: dict[tuple[int, int], list[tuple[int, float]]] = {}
                for mp in range(-ellp_i, ellp_i + 1):
                    for L, M, g in block[(m, mp)]:
                        key = (L, M)
                        needed_set.add(key)
                        by_lm.setdefault(key, []).append((mp, g))
                grouped[(ell_i, m, ellp_i)] = sorted(by_lm.items())
    return sorted(needed_set), grouped


def unit_khat_from_k_vec(
    k_vec: Sequence[ArrayLike],
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    """Unit wavevector :math:`\\hat k` on the rFFT lattice of ``k_vec``."""
    kx, ky, kz = np.meshgrid(
        *[np.asarray(c, dtype=float) for c in k_vec], indexing="ij"
    )
    return unit_vectors_from_components(kx, ky, kz)
