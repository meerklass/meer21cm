"""Galaxy--intensity stacking on a map cube.

:func:`stack` loops over galaxies on the native channels.
:class:`Stacking` with ``stack_estimator='correlation'`` paints those
galaxies on the sky voxels, sums the channels into uniform comoving bins,
and estimates the same cubelet with a real FFT. With a random catalogue
the worker also stores the data stack minus the random-position stack.
"""

import logging
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from .grid import project_particle_to_regular_grid
from .io import read_catalogue_fits
from .los_model import (
    TransverseProjectionModel,
    azimuthal_pixel_window,
    beam_window,
    channel_comoving_distances,
    channel_comoving_widths,
    chi_nodes_and_weights,
    discrete_beam_window,
)
from .power import PowerSpectrum
from .power_ops import step_window_attenuation
from .util import find_ch_id, radec_to_indx, redshift_to_freq, tagging

logger = logging.getLogger(__name__)

_UNSET = object()


def azimuthal_pixel_window_lag(kperp, dperp, di=0, dj=0, n_phi=64, pixel_power=2):
    r"""Azimuthally averaged square-pixel window at angular lag :math:`(\Delta i, \Delta j)`.

    Thin alias of :func:`meer21cm.los_model.azimuthal_pixel_window`.
    For sky-cube stacking where the intensity map is averaged over square
    pixels and galaxies are snapped to the same pixel grid, both legs
    contribute one factor of the pixel top-hat so ``pixel_power=2``
    (:math:`|W_{\rm pix}|^2`).

    Parameters
    ----------
    kperp : array_like
        Transverse wavenumbers, in Mpc^-1.
    dperp : float
        Comoving pixel side length :math:`D_\perp`, in Mpc.
    di, dj : int, default 0
        Integer angular lag offsets in map-pixel units.
    n_phi : int, default 64
        Number of azimuthal quadrature angles on :math:`[0, 2\pi)`.
    pixel_power : int or float, default 2
        Exponent :math:`p` of the pixel top-hat window (``2`` for
        :math:`|W_{\rm pix}|^2`, ``1`` for single-leg diagnostics, ``0`` for
        no pixel smoothing).

    Returns
    -------
    window : ndarray
        Azimuthally averaged pixel window, shape ``(len(kperp),)``.
    """
    return azimuthal_pixel_window(
        kperp, dperp, di=di, dj=dj, n_phi=n_phi, pixel_power=pixel_power
    )


def beam_window_amplitude(kperp, sigma_b):
    r"""Field-level Gaussian dish-beam amplitude window :math:`\exp(-\tfrac12 k_\perp^2 \sigma_B^2)`.

    Thin alias of :func:`meer21cm.los_model.beam_window` with ``power=1``.
    Unlike the HI auto-power spectrum (which uses :math:`W_{\rm beam}^2`),
    galaxy--HI stacking carries only one factor of the beam because only the
    intensity map is convolved with the primary beam.

    Parameters
    ----------
    kperp : array_like
        Transverse wavenumbers, in Mpc^-1.
    sigma_b : float
        Comoving Gaussian beam standard deviation :math:`\sigma_B`, in Mpc.

    Returns
    -------
    window : ndarray
        Beam amplitude window with the same shape as ``kperp``.
    """
    return beam_window(kperp, sigma_b, power=1.0)


def discrete_beam_window_amplitude(
    kperp,
    dperp,
    sigma_b,
    di=0,
    dj=0,
    n_phi=64,
    pixel_power=2,
    truncate_sigma=5.0,
):
    r"""Azimuthally averaged pixel + discrete pixel-grid Gaussian beam window.

    Thin alias of :func:`meer21cm.los_model.discrete_beam_window` with
    ``beam_power=1`` for galaxy--HI stacking.

    Parameters
    ----------
    kperp : array_like
        Transverse wavenumbers, in Mpc^-1.
    dperp : float
        Comoving pixel side length :math:`D_\perp`, in Mpc.
    sigma_b : float
        Comoving Gaussian beam width :math:`\sigma_B`, in Mpc.
    di, dj : int, default 0
        Integer angular lag offsets in map-pixel units.
    n_phi : int, default 64
        Number of azimuthal quadrature angles.
    pixel_power : int or float, default 2
        Exponent of the square-pixel window.
    truncate_sigma : float, default 5.0
        Kernel truncation half-width in units of :math:`\sigma_{\rm pix}`.

    Returns
    -------
    window : ndarray
        Azimuthally averaged product of lag phase, pixel window, and discrete
        beam DFT, shape ``(len(kperp),)``.
    """
    return discrete_beam_window(
        kperp,
        dperp,
        sigma_b,
        di=di,
        dj=dj,
        n_phi=n_phi,
        pixel_power=pixel_power,
        beam_power=1.0,
        truncate_sigma=truncate_sigma,
    )


def _trapezoid_weights(x):
    """Trapezoidal quadrature weights for a strictly ascending 1D grid."""
    x_arr = np.asarray(x, dtype=float).ravel()
    if x_arr.size < 2 or np.any(np.diff(x_arr) <= 0.0):
        raise ValueError("kpar must be a strictly ascending 1D array with >= 2 points")
    w = np.empty_like(x_arr)
    w[0] = 0.5 * (x_arr[1] - x_arr[0])
    w[-1] = 0.5 * (x_arr[-1] - x_arr[-2])
    if x_arr.size > 2:
        w[1:-1] = 0.5 * (x_arr[2:] - x_arr[:-2])
    return w


def channel_cross_covariance(
    chi_ch,
    dchi_ch,
    kpar,
    p1d_kpar,
    clean_matrix=None,
    dchi_gal=None,
):
    r"""Native channel-to-channel cross-covariance matrix from :math:`P_{1D}(k_\parallel)`.

    Evaluates the exact continuous-to-channel cross-covariance

    .. math::
        C^{\rm ch}_{c_1, c_2}
        = \frac{1}{\pi}\int_0^{k_{\parallel,\max}}\mathrm{d}k_\parallel\;
          P_{1D}(k_\parallel)\,
          \operatorname{sinc}\!\left(\frac{k_\parallel\Delta\chi_{c_1}}{2}\right)
          \operatorname{sinc}\!\left(\frac{k_\parallel\Delta\chi_{{\rm gal},c_2}}{2}\right)
          \cos\!\big(k_\parallel(\chi_{c_1} - \chi_{c_2})\big)

    via a single BLAS matrix product, supporting arbitrary signed
    :math:`P_{1D}(k_\parallel)` (for nonzero angular lags) and an optional
    linear frequency-axis cleaning matrix :math:`\mathbb{M}` acting on the map
    leg (:math:`\mathbf{C}^{\rm obs} = \mathbb{M}\,\mathbf{C}^{\rm ch}`).

    Parameters
    ----------
    chi_ch : array_like
        Comoving channel centres, in Mpc, shape ``(n_ch,)``.
    dchi_ch : array_like
        Comoving channel widths on the intensity-map leg, in Mpc, shape
        ``(n_ch,)``.
    kpar : array_like
        Strictly ascending non-negative :math:`k_\parallel` quadrature nodes
        in Mpc^-1, shape ``(n_kpar,)``.
    p1d_kpar : array_like
        One-dimensional cross-power :math:`P_{1D}(k_\parallel)` evaluated at
        ``kpar``, shape ``(n_kpar,)``.
    clean_matrix : array_like, optional
        Linear cleaning operator :math:`\mathbb{M}` of shape
        ``(n_ch, n_ch)``, ordered identically to ``chi_ch``. Applied on the
        left (map leg).
    dchi_gal : array_like or float, optional
        Comoving channel widths on the galaxy leg. ``None`` defaults to
        ``dchi_ch`` (galaxies binned into native channels); ``0.0`` sets the
        galaxy radial window to unity (:math:`W_\parallel^g = 1`).

    Returns
    -------
    cov : ndarray
        Channel cross-covariance matrix of shape ``(n_ch, n_ch)``.
    """
    chi = np.asarray(chi_ch, dtype=float).ravel()
    dchi_l = np.asarray(dchi_ch, dtype=float).ravel()
    if chi.size == 0 or dchi_l.shape != chi.shape:
        raise ValueError(
            "chi_ch and dchi_ch must be non-empty 1D arrays of equal length"
        )
    if dchi_gal is None:
        dchi_g = dchi_l
    elif np.ndim(dchi_gal) == 0:
        dchi_g = np.full(chi.size, float(dchi_gal), dtype=float)
    else:
        dchi_g = np.asarray(dchi_gal, dtype=float).ravel()
        if dchi_g.shape != chi.shape:
            raise ValueError("dchi_gal must match chi_ch length")

    kpar_arr = np.asarray(kpar, dtype=float).ravel()
    p1d_arr = np.asarray(p1d_kpar, dtype=float).ravel()
    if p1d_arr.shape != kpar_arr.shape:
        raise ValueError("p1d_kpar must have the same shape as kpar")
    weights = _trapezoid_weights(kpar_arr) / np.pi

    # Shift chi by its midpoint to keep complex phases well-conditioned.
    chi_rel = chi - 0.5 * (chi.min() + chi.max())
    phase = np.exp(1j * chi_rel[:, None] * kpar_arr[None, :])
    a_l = step_window_attenuation(kpar_arr[None, :], dchi_l[:, None], p=1) * phase
    if np.array_equal(dchi_g, dchi_l):
        a_g = a_l
    else:
        a_g = step_window_attenuation(kpar_arr[None, :], dchi_g[:, None], p=1) * phase

    cov = np.real((a_l * (weights * p1d_arr)[None, :]) @ a_g.conj().T)
    if clean_matrix is not None:
        m_mat = np.asarray(clean_matrix, dtype=float)
        if m_mat.shape != (chi.size, chi.size):
            raise ValueError(
                f"clean_matrix must have shape {(chi.size, chi.size)}, got {m_mat.shape}"
            )
        cov = m_mat @ cov
    return cov


def contract_channel_covariance(
    cov_ch,
    pair_weight,
    bin_which=None,
    n_bin=None,
    weighting="conventional",
    symmetrize=False,
    q0=None,
):
    r"""Contract a channel covariance matrix with pair weights and LOS binning.

    Computes the exact expected stacked 1D lag profile for one angular lag
    :math:`(\Delta i, \Delta j)`:

    .. math::
        \mathbf{N}^{\rm bin} = S\,\big(W \odot \mathbf{C}^{\rm obs}\big)\,S^T,
        \qquad
        \mathbf{D}^{\rm bin} = S\,W\,S^T,

    where :math:`S_{b,c} \in \{0, 1\}` maps native channels into uniform
    comoving bins (or :math:`S = \mathbb{I}` when ``bin_which is None``), and
    sums each diagonal :math:`\Delta b = -(N_b - 1), \dots, +(N_b - 1)` of
    :math:`\mathbf{N}^{\rm bin}` and :math:`\mathbf{D}^{\rm bin}` identically
    to :func:`correlate_cubelet` and :func:`stack_cubelet`.

    Parameters
    ----------
    cov_ch : array_like
        Channel-to-channel cross-covariance :math:`\mathbf{C}^{\rm obs}`,
        shape ``(n_ch, n_ch)``.
    pair_weight : array_like
        Exact pair-weight matrix :math:`W_{c_1, c_2} = \sum_{i,j} w_L(i+\Delta i,
        j+\Delta j, c_1)\,\bar{N}_g(i, j, c_2)`, shape ``(n_ch, n_ch)``.
    bin_which : array_like of int, optional
        Bin index ``0 .. n_bin - 1`` for each channel. ``None`` keeps native
        channels without binning.
    n_bin : int, optional
        Total number of LOS bins (required when empty trailing bins exist;
        defaults to ``max(bin_which) + 1``).
    weighting : {'conventional', 'quadratic'}, default 'conventional'
        Normalisation scheme matching the estimator.
    symmetrize : bool, default False
        Fold :math:`\pm \Delta b` before normalising, matching the estimator.
    q0 : float, optional
        Unsymmetrised global zero-lag scalar normalisation
        :math:`Q_0 = \sum_b D^{\rm bin,(0,0)}_{b,b}` used when
        ``weighting='quadratic'`` at off-centre angular lags
        :math:`(\Delta i, \Delta j) \neq (0, 0)`. When ``symmetrize=True``,
        ``q0`` is doubled automatically to match :func:`stack_cubelet` and
        :func:`data_and_fkp_cubelets`. Defaults to the zero-LOS-lag element of
        ``pair_weight``.

    Returns
    -------
    profile : ndarray
        Model stacked spectrum of shape ``(2 * n_los - 1,)``.
    denom : ndarray
        Model pair-count denominator of shape ``(2 * n_los - 1,)``.
    """
    if weighting not in ("conventional", "quadratic"):
        raise ValueError(
            f"weighting must be 'conventional' or 'quadratic', got {weighting!r}"
        )
    cov = np.asarray(cov_ch, dtype=float)
    wt = np.asarray(pair_weight, dtype=float)
    if cov.ndim != 2 or cov.shape[0] != cov.shape[1] or wt.shape != cov.shape:
        raise ValueError(
            "cov_ch and pair_weight must be square 2D arrays of equal shape"
        )
    n_ch = cov.shape[0]
    if bin_which is not None:
        which = np.asarray(bin_which, dtype=int).ravel()
        if which.size != n_ch:
            raise ValueError("bin_which length must match cov_ch size")
        nb = int(which.max()) + 1 if n_bin is None else int(n_bin)
        s_mat = np.zeros((nb, n_ch), dtype=float)
        s_mat[which, np.arange(n_ch)] = 1.0
        num_bin = s_mat @ (wt * cov) @ s_mat.T
        den_bin = s_mat @ wt @ s_mat.T
    else:
        nb = n_ch
        num_bin = wt * cov
        den_bin = wt

    lags = np.arange(-(nb - 1), nb, dtype=int)
    num_diag = np.array(
        [np.trace(num_bin, offset=-int(db)) for db in lags], dtype=float
    )
    den_diag = np.array(
        [np.trace(den_bin, offset=-int(db)) for db in lags], dtype=float
    )
    if symmetrize:
        num_diag = num_diag + num_diag[::-1]
        den_diag = den_diag + den_diag[::-1]

    if weighting == "conventional":
        out = np.zeros_like(num_diag)
        hit = _pair_hit(den_diag)
        out[hit] = num_diag[hit] / den_diag[hit]
    else:
        if q0 is None:
            q0_eff = float(den_diag[nb - 1])
        else:
            q0_eff = float(q0) * (2.0 if symmetrize else 1.0)
        out = num_diag / q0_eff if q0_eff != 0.0 else np.zeros_like(num_diag)
    return out, den_diag


def build_sym_lag_operators(
    chi_work,
    dchi_work,
    dchi_g_work,
    kpar_eval,
    kpar_quad,
    sym_pair_weights,
    *,
    tf_quad=None,
    clean_matrix=None,
    bin_which=None,
    n_bin=None,
    lag_indices=None,
    weighting="conventional",
    symmetrize=False,
    q0_global=None,
):
    r"""Compile exact linear operators mapping :math:`P_{1D}(s, k_\parallel)` to 1D stacked lags.

    Exploits two exact algebraic identities matching
    :func:`channel_cross_covariance` and :func:`contract_channel_covariance` to
    machine precision:

    1. All angular lags :math:`(\Delta i, \Delta j)` sharing an 8-fold symmetric
       key share the same :math:`P_{1D}(s, k_\parallel)`, so their
       denominator-normalised aperture pair weights sum before the Fourier
       contraction.
    2. For each line-of-sight lag :math:`\Delta b`, only native channel pairs
       ``(c1, c2)`` with ``bin_which[c1] - bin_which[c2] == delta_b`` contribute,
       and the channel Fourier basis is shared across all symmetric keys.

    Supports both separable :math:`T_{\rm clean}(k_\parallel)` (``tf_quad``) and
    linear frequency-space cleaning matrices :math:`\mathbb{M}`
    (``clean_matrix`` in ``chi_work`` order), both ``'conventional'`` and
    ``'quadratic'`` weighting, ``symmetrize=True/False``, and both rebinned
    (``bin_which`` set) and native-channel (``bin_which=None``) stacking.

    Returns
    -------
    m_op_sym : ndarray
        Linear contraction tensor of shape ``(n_sym, len(lag_indices), len(kpar_eval))``.
    """
    if weighting not in ("conventional", "quadratic"):
        raise ValueError(
            f"weighting must be 'conventional' or 'quadratic', got {weighting!r}"
        )
    chi = np.asarray(chi_work, dtype=float).ravel()
    dchi_l = np.asarray(dchi_work, dtype=float).ravel()
    if np.ndim(dchi_g_work) == 0:
        dchi_g = np.full(chi.size, float(dchi_g_work), dtype=float)
    else:
        dchi_g = np.asarray(dchi_g_work, dtype=float).ravel()
    kpar_e = np.asarray(kpar_eval, dtype=float).ravel()
    kpar_q = np.asarray(kpar_quad, dtype=float).ravel()
    n_ch = chi.size
    n_q = kpar_q.size
    n_eval = kpar_e.size
    n_sym = len(sym_pair_weights)

    if bin_which is not None:
        bw = np.asarray(bin_which, dtype=int).ravel()
        nb = int(bw.max()) + 1 if n_bin is None else int(n_bin)
        s_mat = np.zeros((nb, n_ch), dtype=float)
        s_mat[bw, np.arange(n_ch)] = 1.0
    else:
        bw = np.arange(n_ch, dtype=int)
        nb = n_ch
        s_mat = None

    if lag_indices is None:
        lag_arr = np.arange(2 * nb - 1, dtype=int)
    else:
        lag_arr = np.asarray(lag_indices, dtype=int).ravel()

    centre = nb - 1
    w_quad = _trapezoid_weights(kpar_q) / np.pi
    if tf_quad is not None:
        w_quad = w_quad * np.asarray(tf_quad, dtype=float).ravel()

    s_mat_spline = CubicSpline(kpar_e, np.eye(n_eval), axis=0)(kpar_q)
    chi_rel = chi - 0.5 * (chi.min() + chi.max())
    phase = np.exp(1j * chi_rel[:, None] * kpar_q[None, :])
    a_l = step_window_attenuation(kpar_q[None, :], dchi_l[:, None], p=1) * phase
    if np.array_equal(dchi_g, dchi_l):
        a_g = a_l
    else:
        a_g = step_window_attenuation(kpar_q[None, :], dchi_g[:, None], p=1) * phase
    if clean_matrix is not None:
        m_mat = np.asarray(clean_matrix, dtype=float)
        if m_mat.shape != (n_ch, n_ch):
            raise ValueError(
                f"clean_matrix must have shape {(n_ch, n_ch)}, got {m_mat.shape}"
            )
        a_l = m_mat @ a_l

    db_ch = bw[:, None] - bw[None, :]
    lag_pairs = []
    for l_i in lag_arr:
        delta_b = int(l_i - centre)
        if symmetrize and delta_b != 0:
            c1_p, c2_p = np.where((db_ch == delta_b) | (db_ch == -delta_b))
        else:
            c1_p, c2_p = np.where(db_ch == delta_b)
        lag_pairs.append((c1_p, c2_p, delta_b))

    w_sym_by_lag = [
        np.zeros((n_sym, c1_p.size), dtype=float) for c1_p, _, _ in lag_pairs
    ]
    all_lags = np.arange(-(nb - 1), nb, dtype=int)
    for s_i, entries in enumerate(sym_pair_weights):
        for w_ap, pair_w in entries:
            den_bin = pair_w if s_mat is None else (s_mat @ pair_w @ s_mat.T)
            den_all = np.array(
                [np.trace(den_bin, offset=-int(db)) for db in all_lags], dtype=float
            )
            if symmetrize:
                den_all = den_all + den_all[::-1]
            hit_all = _pair_hit(den_all)
            if weighting == "quadratic":
                if q0_global is None:
                    q0_eff = float(den_all[centre])
                else:
                    q0_eff = float(q0_global) * (2.0 if symmetrize else 1.0)
            else:
                q0_eff = 0.0

            for out_i, (l_i, (c1_p, c2_p, delta_b)) in enumerate(
                zip(lag_arr, lag_pairs)
            ):
                if c1_p.size == 0:
                    continue
                if weighting == "conventional":
                    if not hit_all[int(l_i)]:
                        continue
                    denom = float(den_all[int(l_i)])
                else:
                    if q0_eff == 0.0:
                        continue
                    denom = q0_eff
                factor = 2.0 if (symmetrize and delta_b == 0) else 1.0
                w_sym_by_lag[out_i][s_i] += (w_ap * factor / denom) * pair_w[c1_p, c2_p]

    m_op_sym = np.zeros((n_sym, lag_arr.size, n_eval), dtype=float)
    a_l_re, a_l_im = a_l.real, a_l.imag
    a_g_re, a_g_im = a_g.real, a_g.imag
    ws_mat = w_quad[:, None] * s_mat_spline
    chunk_size = 2048

    for out_i, (c1_p, c2_p, _delta_b) in enumerate(lag_pairs):
        n_p = c1_p.size
        if n_p == 0:
            continue
        w_mat = w_sym_by_lag[out_i]
        k_quad_sym = np.zeros((n_sym, n_q), dtype=float)
        for p0 in range(0, n_p, chunk_size):
            p1 = min(p0 + chunk_size, n_p)
            i1 = c1_p[p0:p1]
            i2 = c2_p[p0:p1]
            basis = a_l_re[i1] * a_g_re[i2] + a_l_im[i1] * a_g_im[i2]
            k_quad_sym += w_mat[:, p0:p1] @ basis
        m_op_sym[:, out_i, :] = k_quad_sym @ ws_mat

    return m_op_sym


def _validate_catalogue_arrays(name, ra, dec, z, weights=None):
    """Validate that a catalogue's coordinate and optional weight arrays agree."""
    coords = (ra, dec, z)
    present = [arr is not None for arr in coords]
    if not any(present):
        if weights is not None:
            raise ValueError(
                f"weights_{name} cannot be set without ra_{name}, dec_{name}, and z_{name}"
            )
        return None
    if not all(present):
        raise ValueError(
            f"ra_{name}, dec_{name}, and z_{name} must all be provided together"
        )
    ra_arr = np.asarray(ra, dtype=float)
    dec_arr = np.asarray(dec, dtype=float)
    z_arr = np.asarray(z, dtype=float)
    if ra_arr.ndim != 1 or dec_arr.shape != ra_arr.shape or z_arr.shape != ra_arr.shape:
        raise ValueError(
            f"ra_{name}, dec_{name}, and z_{name} must be 1D arrays of equal length"
        )
    w_arr = None
    if weights is not None:
        w_arr = np.asarray(weights, dtype=float)
        if w_arr.shape != ra_arr.shape:
            raise ValueError(
                f"weights_{name} must have the same length as ra_{name} "
                f"({ra_arr.size}), got {w_arr.shape}"
            )
    return ra_arr, dec_arr, z_arr, w_arr


def stack_cubelet(
    map_in,
    w_map_in,
    indx_0_g,
    indx_1_g,
    indx_z_g,
    weights_gal=None,
    weighting="conventional",
    stack_angular_num_nearby_pix=10,
    symmetrize=False,
):
    r"""
    Workhorse routine that builds the 3D stacked cubelet from an intensity map and a set of
    source pixel positions. This function does not depend on any :class:`meer21cm.Specification`
    object; all inputs are plain arrays.

    Following the stacking formalism, the 3D cubelet around the :math:`i`-th source is

    .. math::
        \bm{I}_{\bm{s}\bm{x}_i} = \sum_{\bm{x}} \mathcal{S}^{\bm{s}}_{\bm{x}_i\bm{x}}\, \bm{L}_{\bm{x}},
        \qquad
        \mathcal{S}^{\bm{s}}_{\bm{x}_i\bm{x}} = \delta^{\rm K}_{(\bm{x}-\bm{x}_i)\bm{s}}\, w_{\bm{x}},

    i.e. the cubelet voxel at separation :math:`\bm{s}` is the map value :math:`L_{\bm{x}_i+\bm{s}}`
    weighted by the map weight :math:`w_{\bm{x}_i+\bm{s}}`. The 3D stacked signal is the
    galaxy-weighted sum over all sources, normalised by a factor :math:`Q_0`,

    .. math::
        \bm{I}_{\bm{s}} = \frac{1}{Q_0} \sum_i \bm{w}^{\rm gal}_i\, \bm{I}_{\bm{s}\bm{x}_i}
        = \frac{1}{Q_0}\sum_i \bm{w}^{\rm gal}_i\, w_{\bm{x}_i+\bm{s}}\, L_{\bm{x}_i+\bm{s}}.

    The galaxy weight :math:`\bm{w}^{\rm gal}_i` is a single constant per source and is **not** a
    function of the separation :math:`\bm{s}`; for example it can be a binary weight that selects a
    particular subsample of the galaxy catalogue.

    In both cases the numerator is the same galaxy-weighted sum
    :math:`\sum_i \bm{w}^{\rm gal}_i\, w_{\bm{x}_i+\bm{s}}\, L_{\bm{x}_i+\bm{s}}`; the two
    normalisation schemes differ only in :math:`Q_0`:

    - ``"conventional"``: :math:`Q_0` is the per-separation sum of the effective weights, using the
      map pixel weight evaluated at each separation coordinate :math:`\bm{x}_i+\bm{s}`, so that the
      cubelet is the weighted **average** over the contributing sources,

      .. math::
          \bm{I}_{\bm{s}} = \frac{\sum_i \bm{w}^{\rm gal}_i\, w_{\bm{x}_i+\bm{s}}\, L_{\bm{x}_i+\bm{s}}}
               {\sum_i \bm{w}^{\rm gal}_i\, w_{\bm{x}_i+\bm{s}}}.

    - ``"quadratic"``: :math:`Q_0` is the single scalar normalisation of the quadratic estimator,
      i.e. the sum over sources of the galaxy weight times the map pixel weight evaluated at the
      **centre pixel** :math:`\bm{x}_i` (Eq. 30 of the formalism),

      .. math::
          Q_0 = \sum_i \bm{w}^{\rm gal}_i\, w_{\bm{x}_i}.

      Unlike the conventional scheme, :math:`Q_0` is independent of the separation :math:`\bm{s}`
      because the map pixel weight is taken at the source centre rather than at each separation.

    The cubelet extends over the entire frequency range of the map so the spectral separation is
    sampled at [:math:`-N_{\rm ch}\delta\nu`,...,0,..., :math:`N_{\rm ch}\delta\nu`].
    Positive spectral lag index corresponds to ``ch_map - ch_gal > 0`` (ascending frequency
    :math:`+\Delta\nu`, i.e. descending comoving distance :math:`-\Delta\chi` for standard
    ascending-frequency cubes). By contrast, :func:`rebin_sightlines` and the ``'correlation'``
    estimator sort channels in ascending :math:`\chi`, so positive lag index corresponds to
    :math:`+\Delta\chi`.
    The angular sampling of the cubelet corresponds to the map pixels, and the size of the angular
    plane is set by ``stack_angular_num_nearby_pix``. Note that ``stack_angular_num_nearby_pix`` is
    the number of pixels **each side of the centre** so the size of the angular plane is
    ``(2 * stack_angular_num_nearby_pix + 1)**2``. ``0`` keeps only the centre pixel.

    If ``symmetrize``, a mirroring of the individual cubelets is performed along :math:`\Delta\nu=0`.
    This corresponds to the 180deg rotation along the spectral axis described in Sinigaglia et al.
    (2022) [1] and is the only symmetry that single-dish IM stacking is sensitive to.

    Parameters
    ----------
        map_in: array.
            The intensity map data cube, with shape ``(n_ra, n_dec, n_ch)``.
        w_map_in: array.
            The per-voxel map weights :math:`w_{\bm{x}}`, with the same shape as ``map_in``.
        indx_0_g: array.
            The first angular pixel index of each source centre.
        indx_1_g: array.
            The second angular pixel index of each source centre.
        indx_z_g: array.
            The frequency channel index of each source centre.
        weights_gal: array, optional, default None.
            The per-source weights :math:`\bm{w}^{\rm gal}_i`. If None, uniform weights are used.
        weighting: str, optional, default "conventional".
            The normalisation scheme, either ``"conventional"`` (per-separation weighted average,
            map pixel weight at each separation) or ``"quadratic"`` (scalar quadratic-estimator
            normalisation :math:`\sum_i w^{\rm gal}_i w_{\bm{x}_i}`, map pixel weight at the centre pixel).
        stack_angular_num_nearby_pix: optional, default 10.
            The number of map pixels sampled on each side relative to the source centre.
        symmetrize: optional, default False.
            Whether to symmetrize the stacking.

    Returns
    -------
        stack_3D_map: array.
            The normalised cubelet for the stacking.
        stack_3D_weight: array.
            The accumulated per-voxel effective weights :math:`\sum_i \bm{w}^{\rm gal}_i w_{\bm{x}_i+\bm{s}}`.
            This is the per-voxel normalisation used by the ``"conventional"`` scheme.

    References
    ----------
    .. [1] Sinigaglia, F. et al., "Optimizing spectral stacking for 21-cm observations of galaxies: accuracy assessment and symmetrized stacking", https://ui.adsabs.harvard.edu/abs/2022MNRAS.514.4205S.

    """
    if weighting not in ("conventional", "quadratic"):
        raise ValueError(
            f"weighting must be 'conventional' or 'quadratic', got '{weighting}'"
        )
    pad = int(stack_angular_num_nearby_pix)
    if pad < 0:
        raise ValueError(
            f"stack_angular_num_nearby_pix must be non-negative, got {pad}"
        )
    map_in = np.asarray(map_in)
    w_map_in = np.asarray(w_map_in)
    num_ch = map_in.shape[-1]
    # copy so that the in-place padding shift does not mutate the caller's arrays
    indx_0_g = np.array(indx_0_g)
    indx_1_g = np.array(indx_1_g)
    indx_z_g = np.asarray(indx_z_g)
    num_g = indx_0_g.size
    if weights_gal is None:
        weights_gal = np.ones(num_g)
    weights_gal = np.asarray(weights_gal, dtype=float)
    # check if some galaxies are outside the range
    sel = (
        (indx_0_g < 0)
        | (indx_0_g >= map_in.shape[0])
        | (indx_1_g < 0)
        | (indx_1_g >= map_in.shape[1])
        | (indx_z_g < 0)
        | (indx_z_g >= num_ch)
    )
    if sel.sum() > 0:
        raise ValueError("some galaxies are outside survey area or frequency range")
    # zero pad the sky map and the weights
    padded_shape = (
        map_in.shape[0] + 2 * pad,
        map_in.shape[1] + 2 * pad,
        num_ch,
    )
    map_stack = np.zeros(padded_shape)
    w_stack = np.zeros(padded_shape)
    if pad > 0:
        map_stack[pad:-pad, pad:-pad] = map_in
        w_stack[pad:-pad, pad:-pad] = w_map_in
    else:
        map_stack[...] = map_in
        w_stack[...] = w_map_in
    # indices are shifted by zero-padding
    indx_0_g += pad
    indx_1_g += pad

    num_angular_bin = 2 * pad + 1
    # take a nearby area around each source
    indx_xx, indx_yy = np.meshgrid(
        *((np.arange(-pad, pad + 1),) * 2),
        indexing="ij",
    )
    indx_0_sample = indx_0_g[None, None, :] + indx_xx[:, :, None]
    indx_1_sample = indx_1_g[None, None, :] + indx_yy[:, :, None]
    # the results to be stacked
    stack_3D_map = np.zeros((num_angular_bin, num_angular_bin, 2 * num_ch - 1))
    stack_3D_weight = np.zeros((num_angular_bin, num_angular_bin, 2 * num_ch - 1))
    # loop over frequency channel should be a good balance between speed and memory
    for ch_id in range(num_ch):
        # the centre image around each source in channel i
        map_source_i = map_stack[
            indx_0_sample.ravel(), indx_1_sample.ravel(), ch_id
        ].reshape(indx_0_sample.shape)
        weight_source_i = w_stack[
            indx_0_sample.ravel(), indx_1_sample.ravel(), ch_id
        ].reshape(indx_0_sample.shape)
        # fold the per-source galaxy weight into the effective voxel weight so that both the
        # numerator and the normalisation are weighted by w_gal_i (see Eq. 6 of the formalism)
        weight_source_i = weight_source_i * weights_gal[None, None, :]
        # each source is added to a different channel in the final cube
        # this is wrong because repeating indices are only added in the last occurance
        # stack_3D_map[:, :, ch_id - indx_z_g + num_ch - 1] += (
        #    map_source_i * weight_source_i
        # )
        # stack_3D_weight[:, :, ch_id - indx_z_g + num_ch - 1] += weight_source_i
        add_id = ch_id - indx_z_g + num_ch - 1
        if symmetrize:
            add_id = np.append(add_id, 2 * num_ch - 2 - add_id)
            weight_source_i = np.concatenate(
                [weight_source_i, weight_source_i], axis=-1
            )
            map_source_i = np.concatenate([map_source_i, map_source_i], axis=-1)
        # some new np black magic
        np.add.at(stack_3D_weight, (slice(None), slice(None), add_id), weight_source_i)
        np.add.at(
            stack_3D_map,
            (slice(None), slice(None), add_id),
            weight_source_i * map_source_i,
        )

    # normalise
    if weighting == "conventional":
        # per-separation weighted average: divide by the accumulated weights at each separation,
        # i.e. the map pixel weight evaluated at each separation coordinate x_i + s
        stack_3D_map[stack_3D_weight > 0] = (
            stack_3D_map[stack_3D_weight > 0] / stack_3D_weight[stack_3D_weight > 0]
        )
    else:
        # quadratic estimator normalisation Q0 = sum_i w_gal_i w_L(x_i) (Eq. 30 of the formalism):
        # the sum over sources of the galaxy weight times the map pixel weight at the centre pixel
        # (indx_0_g, indx_1_g are the zero-padding-shifted centre indices of w_stack)
        centre_w = w_stack[indx_0_g, indx_1_g, indx_z_g]
        q0 = np.sum(weights_gal * centre_w)
        if symmetrize:
            # each cubelet is mirrored and added twice, so the numerator is doubled accordingly
            q0 = 2 * q0
        if q0 != 0:
            stack_3D_map = stack_3D_map / q0
    return stack_3D_map, stack_3D_weight


def stack(
    sp,
    weights_gal=None,
    weighting="conventional",
    stack_angular_num_nearby_pix=10,
    symmetrize=False,
):
    r"""
    Calculate a stacked 3D cubelet using the intensity maps and source positions stored in ``sp``.

    This is a thin wrapper around :func:`stack_cubelet`. It extracts the intensity map
    (``sp.data``), the map weights (``sp.w_HI``) and the source positions
    (``sp.ra_gal``, ``sp.dec_gal``, ``sp.z_gal``) from the input object, converts the source sky
    positions into map pixel/channel indices, and delegates the actual stacking to
    :func:`stack_cubelet`.

    Parameters
    ----------
        sp: :class:`meer21cm.Specification` object.
            The data used for stacking.
        weights_gal: array, optional, default None.
            The per-source weights :math:`\bm{w}^{\rm gal}_i`. If None, uniform weights are used.
        weighting: str, optional, default "conventional".
            The normalisation scheme, either ``"conventional"`` (per-separation weighted average,
            map pixel weight at each separation) or ``"quadratic"`` (scalar quadratic-estimator
            normalisation :math:`\sum_i w^{\rm gal}_i w_{\bm{x}_i}`, map pixel weight at the centre pixel).
        stack_angular_num_nearby_pix: optional, default 10.
            The number of map pixels sampled on each side relative to the source centre.
        symmetrize: optional, default False.
            Whether to symmetrize the stacking.

    Returns
    -------
        stack_3D_map: array.
            The normalised cubelet for the stacking.
        stack_3D_weight: array.
            The accumulated per-voxel effective weights in the cubelet.

    See Also
    --------
    stack_cubelet : The underlying ``sp``-independent stacking routine.
    """
    map_in = sp.data.copy()
    w_map_in = sp.w_HI.copy()
    ra_g_in = sp.ra_gal.copy()
    dec_g_in = sp.dec_gal.copy()
    z_g_in = sp.z_gal.copy()
    wproj = sp.wproj
    # retrive the centre pixel positions
    indx_0_g, indx_1_g = radec_to_indx(ra_g_in, dec_g_in, wproj)
    indx_z_g = find_ch_id(redshift_to_freq(z_g_in), sp.nu)
    return stack_cubelet(
        map_in,
        w_map_in,
        indx_0_g,
        indx_1_g,
        indx_z_g,
        weights_gal=weights_gal,
        weighting=weighting,
        stack_angular_num_nearby_pix=stack_angular_num_nearby_pix,
        symmetrize=symmetrize,
    )


def sum_3d_stack(stack_3D_map, vel_ch_avg=5, ang_sum_dist=3.0):
    """
    Collapse a stacked cubelet into stacked image and stacked spectrum.

    Note that for stacked image, `vel_ch_avg` is the number of channels that go into
    the summation on each side of the centre channel so that the total number of
    channels that are summed is `(2 * vel_ch_avg + 1)`.

    For stacked spectrum, the angular pixels that go into the summation are determined
    by the distance to the center pixel. Note that the distance is in cell length not physical angular unit.


    Parameters
    ----------
        stack_3D_map: array.
            The stacked cubelet.
        vel_ch_avg: optional, default 5.
            How many channels on each side of the center to sum into stacked image.
        ang_sum_dist: optional, default 3.0.
            The distance within which the angular pixels are summed to stacked spectrum

    Returns
    -------
        angular_stack_map: array.
            The stacked image.
        spectral_stack_map: array.
            The stacked spectrum.
    """
    mid_point = stack_3D_map.shape[-1] // 2
    ang_centre = stack_3D_map.shape[0] // 2
    xx, yy = np.meshgrid(
        np.linspace(-ang_centre, ang_centre, stack_3D_map.shape[0]),
        np.linspace(-ang_centre, ang_centre, stack_3D_map.shape[0]),
    )
    pix_dist = np.sqrt(xx**2 + yy**2)
    pix_sel = pix_dist <= (ang_sum_dist)
    angular_stack_map = stack_3D_map[
        :, :, mid_point - vel_ch_avg : mid_point + vel_ch_avg + 1
    ].sum(axis=-1)
    spectral_stack_map = stack_3D_map[pix_sel].sum(axis=0)
    return angular_stack_map, spectral_stack_map


def sky_mesh_positions(ra, dec, z, wproj, nu, shape, centre_pixels=True):
    """
    Mesh coordinates of galaxies that land inside a WCS map cube.

    ``radec_to_indx(..., to_int=False)`` supplies the continuous WCS
    coordinate. Astropy pixel ``i`` is centred at ``i``. Mesh cell ``i``
    covers ``[i, i + 1)``, so ``centre_pixels`` adds half a cell and the
    pixel centre falls on the mesh-cell centre. The channel coordinate is
    the centre of the channel from :func:`meer21cm.util.find_ch_id`.
    An object is kept when that shifted coordinate lies in ``[0, n)`` on
    each angular axis and the channel index lies in the cube.

    Parameters
    ----------
        ra, dec, z: arrays.
            Galaxy coordinates. ``z`` is the redshift.
        wproj: :class:`astropy.wcs.WCS`
            The map WCS.
        nu: array.
            Channel frequencies in Hz, monotonically increasing.
        shape: tuple of int.
            ``(n_ra, n_dec, n_ch)`` of the map cube.
        centre_pixels: bool, default True.
            Add half a cell to the angular WCS coordinate.

    Returns
    -------
        positions: array, shape ``(n_inside, 3)``.
            Mesh coordinates ``(i + shift, j + shift, channel + 0.5)``.
        inside: bool array.
            Mask of the input galaxies that were kept.
    """
    channel = find_ch_id(redshift_to_freq(np.asarray(z, dtype=float)), nu)
    ix, iy = radec_to_indx(np.asarray(ra), np.asarray(dec), wproj, to_int=False)
    shift = 0.5 if centre_pixels else 0.0
    x = np.asarray(ix, dtype=float) + shift
    y = np.asarray(iy, dtype=float) + shift
    z = np.asarray(channel, dtype=float) + 0.5
    inside = (
        (channel >= 0)
        & (channel < shape[2])
        & (x >= 0)
        & (x < shape[0])
        & (y >= 0)
        & (y < shape[1])
    )
    positions = np.column_stack([x[inside], y[inside], z[inside]])
    return positions, np.asarray(inside, dtype=bool)


def paint_sky_counts(positions, shape, mass=None):
    """
    Nearest-grid deposit of galaxy weights onto the map mesh.

    ``average=False``, so two galaxies in one voxel add. Mesh cell ``i``
    covers ``[i, i + 1)``.

    Parameters
    ----------
        positions: array, shape ``(n, 3)``.
            Mesh coordinates.
        shape: tuple of int.
            Mesh shape.
        mass: array, optional.
            Per-galaxy weight. Uniform weights if omitted.

    Returns
    -------
        counts: array.
            Painted weights, shape ``shape``.
    """
    positions = np.asarray(positions, dtype=float)
    painted = np.zeros(shape, dtype=float)
    if positions.size == 0:
        return painted
    if mass is None:
        mass = np.ones(positions.shape[0], dtype=float)
    mesh, _weights, _counts = project_particle_to_regular_grid(
        positions,
        np.asarray(shape, dtype=float),
        np.asarray(shape, dtype=int),
        grid_scheme="nnb",
        particle_mass=np.asarray(mass, dtype=float),
        average=False,
        compensate=False,
    )
    painted[...] = np.asarray(mesh, dtype=float)
    return painted


def comoving_bin_indices(chi, dchi):
    """Build uniform comoving line-of-sight bin edges and channel assignments.

    Channels are sorted in ascending comoving distance ``chi``, so positive
    lags after rebinning correspond to :math:`+\\Delta\\chi` (opposite to
    ascending frequency :math:`+\\Delta\\nu`).

    Parameters
    ----------
    chi : array_like
        Comoving distance of each channel, in Mpc.
    dchi : float
        Uniform comoving bin width, in Mpc. Must be positive.

    Returns
    -------
    order : ndarray of int
        Index array sorting ``chi`` in ascending order.
    edges : ndarray of float
        Bin edges in Mpc, shape ``(n_bin + 1,)``.
    centres : ndarray of float
        Bin centres in Mpc, shape ``(n_bin,)``.
    which : ndarray of int
        Bin index ``0 .. n_bin - 1`` assigned to each sorted channel
        ``chi[order]``.
    """
    dchi_f = float(dchi)
    if not np.isfinite(dchi_f) or dchi_f <= 0.0:
        raise ValueError(f"dchi must be a finite positive float, got {dchi!r}")
    chi_arr = np.asarray(chi, dtype=float).ravel()
    if chi_arr.size == 0:
        raise ValueError("chi must be non-empty")
    order = np.argsort(chi_arr)
    chi_s = chi_arr[order]
    edges = np.arange(chi_s[0], chi_s[-1] + 0.5 * dchi_f, dchi_f)
    if edges.size == 0 or edges[-1] <= chi_s[-1]:
        edges = np.append(edges, (chi_s[0] if edges.size == 0 else edges[-1]) + dchi_f)
    which = np.clip(np.digitize(chi_s, edges) - 1, 0, edges.size - 2)
    centres = 0.5 * (edges[:-1] + edges[1:])
    return order, edges, centres, which


def rebin_cube(cube, chi, dchi):
    """Sum a single map cube along its last axis into uniform comoving bins.

    Parameters
    ----------
    cube : array_like
        Array with channel axis last, shape ``(..., n_ch)``.
    chi : array_like
        Comoving distance of each channel, in Mpc.
    dchi : float
        Uniform comoving bin width, in Mpc.

    Returns
    -------
    rebinned : ndarray
        Summed array of shape ``(..., n_bin)``, ordered by ascending
        :math:`\\chi`.
    centres : ndarray
        Comoving bin centres, in Mpc.
    """
    order, edges, centres, which = comoving_bin_indices(chi, dchi)
    nbin = edges.size - 1
    data = np.asarray(cube, dtype=float)[..., order]
    out = np.zeros(data.shape[:-1] + (nbin,), dtype=float)
    for bin_id in range(nbin):
        sel = np.flatnonzero(which == bin_id)
        if sel.size > 0:
            out[..., bin_id] = data[..., sel].sum(axis=-1)
    return out, centres


def rebin_sightlines(weighted, weight, counts, chi, dchi):
    """
    Sum map sightlines into uniform comoving bins.

    ``weighted`` is :math:`w_L L` and ``weight`` is :math:`w_L`. Both are
    summed over the native channels that fall in each bin. Galaxy counts
    are summed, so the number of galaxies is unchanged. Channels are sorted
    in ascending :math:`\\chi`, so positive lags correspond to
    :math:`+\\Delta\\chi`.

    Parameters
    ----------
        weighted, weight, counts: arrays.
            Map cubes, channel axis last. ``chi`` is one comoving distance
            per channel, in Mpc.
        chi: array.
            Comoving distance of each channel, in Mpc.
        dchi: float.
            Bin width in Mpc.

    Returns
    -------
        weighted, weight, counts: arrays.
            Rebinned cubes.
        centres: array.
            Comoving centre of each bin, in Mpc.
    """
    order, edges, centres, which = comoving_bin_indices(chi, dchi)
    nbin = edges.size - 1
    weighted = np.asarray(weighted, dtype=float)[..., order]
    weight = np.asarray(weight, dtype=float)[..., order]
    counts = np.asarray(counts, dtype=float)[..., order]
    out_w = np.zeros(weighted.shape[:2] + (nbin,), dtype=float)
    out_wt = np.zeros_like(out_w)
    out_n = np.zeros_like(out_w)
    for bin_id in range(nbin):
        sel = np.flatnonzero(which == bin_id)
        if sel.size == 0:
            continue
        out_w[..., bin_id] = weighted[..., sel].sum(axis=-1)
        out_wt[..., bin_id] = weight[..., sel].sum(axis=-1)
        out_n[..., bin_id] = counts[..., sel].sum(axis=-1)
    return out_w, out_wt, out_n, centres


def aperture_weights_2d(
    n_nearby,
    aperture="central",
    radius=None,
    weights_2d=None,
    normalize=True,
):
    """Build a 2D angular projection kernel for collapsing a 3D cubelet to 1D.

    Parameters
    ----------
    n_nearby : int
        Angular half-width of the cubelet in pixels (kernel side length is
        ``2 * n_nearby + 1``).
    aperture : {'central', 'tophat', 'gaussian'}, default 'central'
        Preset aperture shape used when ``weights_2d`` is ``None``:

        - ``'central'``: central pixel ``(0, 0)`` only.
        - ``'tophat'``: uniform weight on pixels with
          :math:`\\sqrt{\\Delta i^2 + \\Delta j^2} \\le \\texttt{radius}`.
        - ``'gaussian'``: :math:`\\exp(-(\\Delta i^2 + \\Delta j^2) / (2\\,\\texttt{radius}^2))`.
    radius : float, optional
        Aperture radius (top-hat) or Gaussian :math:`\\sigma` in **map-pixel**
        units. Defaults to ``1.0`` for ``'tophat'`` and ``'gaussian'``.
    weights_2d : array_like, optional
        Custom 2D weight matrix of shape ``(2 * n_nearby + 1, 2 * n_nearby + 1)``.
        Overrides ``aperture`` and ``radius`` when provided.
    normalize : bool, default True
        If True, divide the weights by their sum so the projection is a
        weighted average rather than a raw sum.

    Returns
    -------
    kernel : ndarray
        2D float array of shape ``(2 * n_nearby + 1, 2 * n_nearby + 1)``.
    """
    n_pix = int(n_nearby)
    if n_pix < 0:
        raise ValueError(f"n_nearby must be non-negative, got {n_pix}")
    side = 2 * n_pix + 1
    if weights_2d is not None:
        kernel = np.asarray(weights_2d, dtype=float).copy()
        if kernel.shape != (side, side):
            raise ValueError(
                f"weights_2d must have shape {(side, side)}, got {kernel.shape}"
            )
    else:
        lags = np.arange(-n_pix, n_pix + 1, dtype=float)
        di, dj = np.meshgrid(lags, lags, indexing="ij")
        r2 = di**2 + dj**2
        mode = str(aperture).lower()
        if mode == "central":
            kernel = np.zeros((side, side), dtype=float)
            kernel[n_pix, n_pix] = 1.0
        elif mode == "tophat":
            rad = 1.0 if radius is None else float(radius)
            if not np.isfinite(rad) or rad < 0.0:
                raise ValueError(f"tophat radius must be finite and >= 0, got {rad!r}")
            kernel = (r2 <= rad**2 + 1e-12).astype(float)
        elif mode == "gaussian":
            rad = 1.0 if radius is None else float(radius)
            if not np.isfinite(rad) or rad <= 0.0:
                raise ValueError(f"gaussian radius must be finite and > 0, got {rad!r}")
            kernel = np.exp(-0.5 * r2 / (rad**2))
        else:
            raise ValueError(
                f"aperture must be 'central', 'tophat', or 'gaussian', got {aperture!r}"
            )
    if normalize:
        total = float(np.sum(kernel))
        if total == 0.0:
            raise ValueError("aperture weights sum to zero; cannot normalize")
        kernel = kernel / total
    return kernel


def linear_correlation(field, weight, n_nearby):
    """
    ``sum_x field[x + s] weight[x]`` on the cubelet lags.

    Zero-padding makes the real FFT a linear correlation. Negative lags
    sit at the wrapped end of the padded axis.

    Parameters
    ----------
        field, weight: arrays.
            Same shape. ``weight`` is the galaxy field for a stack.
        n_nearby: int.
            Angular lags kept on each side of zero. The line-of-sight axis
            is kept in full, from ``-(N-1)`` to ``N-1``.

    Returns
    -------
        correlated: array.
            Shape ``(2 n_nearby + 1, 2 n_nearby + 1, 2 N_los - 1)``.
    """
    nx, ny, nz = field.shape
    padded = (nx + n_nearby, ny + n_nearby, 2 * nz - 1)
    field_pad = np.zeros(padded, dtype=float)
    weight_pad = np.zeros(padded, dtype=float)
    field_pad[:nx, :ny, :nz] = field
    weight_pad[:nx, :ny, :nz] = weight
    axes = (0, 1, 2)
    correlated = np.fft.irfftn(
        np.fft.rfftn(field_pad, axes=axes)
        * np.conj(np.fft.rfftn(weight_pad, axes=axes)),
        s=padded,
        axes=axes,
    )
    di = np.arange(-n_nearby, n_nearby + 1)
    dj = np.arange(-n_nearby, n_nearby + 1)
    dc = np.arange(-(nz - 1), nz)
    return correlated[
        di[:, None, None] % padded[0],
        dj[None, :, None] % padded[1],
        dc[None, None, :] % padded[2],
    ]


def _divide_cubelet(numerator, denominator):
    """Ratio of two cubelets. Empty lags stay zero."""
    stacked = np.zeros_like(numerator)
    scale = np.max(np.abs(denominator))
    hit = np.abs(denominator) > (0.0 if scale == 0.0 else 1e-8 * scale)
    stacked[hit] = numerator[hit] / denominator[hit]
    return stacked


def correlate_cubelet(weighted_map, weight, galaxy, n_nearby):
    """
    Conventional cubelet from a painted galaxy field.

    The numerator correlates :math:`w_L L` with the galaxy field. The
    denominator correlates :math:`w_L` with the galaxy field.

    Parameters
    ----------
        weighted_map: array.
            :math:`w_L L` on the map mesh.
        weight: array.
            :math:`w_L` on the map mesh.
        galaxy: array.
            Painted galaxy weights.
        n_nearby: int.
            Angular lags on each side of the centre pixel.

    Returns
    -------
        cubelet, cubelet_weight: arrays.
            Normalised stack and the denominator.
    """
    numerator = linear_correlation(weighted_map, galaxy, n_nearby)
    denominator = linear_correlation(weight, galaxy, n_nearby)
    return _divide_cubelet(numerator, denominator), denominator


def _pair_hit(denominator):
    """Lags whose pair-count denominator is above the FFT roundoff floor."""
    scale = np.max(np.abs(denominator))
    if scale == 0.0:
        return np.zeros(denominator.shape, dtype=bool)
    return np.abs(denominator) > 1e-8 * scale


def data_and_fkp_cubelets(
    weighted_map,
    weight,
    data_counts,
    n_nearby,
    random_counts=None,
    weighting="conventional",
    symmetrize=False,
    return_details=False,
):
    r"""
    Number-count stack, and that stack minus the random-position stack.

    For ``weighting='conventional'``:

    - The data cubelet divides :math:`(w_L L) \star D` by the galaxy pair
      counts :math:`w_L \star D`.
    - The random-position stack divides :math:`(w_L L) \star R` by the random
      pair counts :math:`w_L \star R`.
    - ``fkp`` is their difference :math:`I_D - I_R`, which cancels any constant
      map offset identically at every lag with both data and random pairs. A
      lag missing either pair count stays zero.

    For ``weighting='quadratic'``:

    - The data cubelet divides :math:`(w_L L) \star D` by the scalar
      zero-lag normalisation :math:`Q_{0,D} = (w_L \star D)(\bm{0})`.
    - With randoms, ``fkp`` uses the FKP quadratic estimator
      :math:`[(w_L L) \star (D - \alpha R)] / Q_{0,D}` with
      :math:`\alpha = \sum D / \sum R`.

    If ``symmetrize=True``, positive and negative line-of-sight lags are folded
    by summing both the numerator and denominator with their reversed-LOS
    mirrors before normalisation, matching :func:`stack_cubelet`.

    Parameters
    ----------
        weighted_map: array.
            :math:`w_L L` on the map mesh.
        weight: array.
            :math:`w_L` on the map mesh.
        data_counts: array.
            Painted galaxy counts :math:`D`.
        n_nearby: int.
            Angular lags on each side of the centre pixel.
        random_counts: array, optional.
            Painted random counts :math:`R`. ``None`` skips the subtraction.
        weighting: {'conventional', 'quadratic'}, default 'conventional'.
            Normalisation scheme.
        symmetrize: bool, default False.
            Fold :math:`\pm s_\parallel` before normalising.
        return_details: bool, default False.
            If True, append ``(random_stack, random_denominator, valid_mask)``
            to the returned tuple.

    Returns
    -------
        data, fkp, denominator, alpha: arrays and float (plus
            ``random_stack, random_denominator, valid_mask`` when
            ``return_details=True``).
            Random-related entries are ``None`` when ``random_counts`` is
            omitted. ``denominator`` is the galaxy pair count.
    """
    if weighting not in ("conventional", "quadratic"):
        raise ValueError(
            f"weighting must be 'conventional' or 'quadratic', got {weighting!r}"
        )
    numerator = linear_correlation(weighted_map, data_counts, n_nearby)
    denominator = linear_correlation(weight, data_counts, n_nearby)
    if symmetrize:
        numerator = numerator + numerator[..., ::-1]
        denominator = denominator + denominator[..., ::-1]

    mid = int(n_nearby)
    centre = denominator.shape[-1] // 2
    if weighting == "conventional":
        data = _divide_cubelet(numerator, denominator)
    else:
        q0_d = float(denominator[mid, mid, centre])
        data = numerator / q0_d if q0_d != 0.0 else np.zeros_like(numerator)

    if random_counts is None:
        if return_details:
            return data, None, denominator, None, None, None, None
        return data, None, denominator, None

    r_sum = float(np.sum(random_counts))
    alpha = float(np.sum(data_counts)) / r_sum if r_sum > 0.0 else 0.0
    random_numerator = linear_correlation(weighted_map, random_counts, n_nearby)
    random_denominator = linear_correlation(weight, random_counts, n_nearby)
    if symmetrize:
        random_numerator = random_numerator + random_numerator[..., ::-1]
        random_denominator = random_denominator + random_denominator[..., ::-1]

    if weighting == "conventional":
        random_stack = _divide_cubelet(random_numerator, random_denominator)
        both = _pair_hit(denominator) & _pair_hit(random_denominator)
        fkp = np.zeros_like(data)
        fkp[both] = data[both] - random_stack[both]
    else:
        q0_d = float(denominator[mid, mid, centre])
        q0_r = float(random_denominator[mid, mid, centre])
        random_stack = (
            random_numerator / q0_r if q0_r != 0.0 else np.zeros_like(random_numerator)
        )
        if q0_d != 0.0 and r_sum > 0.0:
            fkp = (numerator - alpha * random_numerator) / q0_d
            both = np.ones(data.shape, dtype=bool)
        else:
            fkp = np.zeros_like(data)
            both = np.zeros(data.shape, dtype=bool)

    if return_details:
        return (
            data,
            fkp,
            denominator,
            float(alpha),
            random_stack,
            random_denominator,
            both,
        )
    return data, fkp, denominator, float(alpha)


class Stacking(PowerSpectrum):
    r"""
    Galaxy--intensity stacking on a map cube.

    ``stack_estimator='loop'`` calls :func:`stack`, which samples each
    galaxy on the native channels (positive LOS lag index corresponds to
    :math:`+\Delta\nu`). ``stack_estimator='correlation'`` paints the
    weighted galaxy counts on the map mesh, sums the sightlines into
    uniform comoving bins sorted in ascending :math:`\chi` (positive LOS
    lag index corresponds to :math:`+\Delta\chi`), and estimates the
    cubelet with a linear real FFT.

    Both ``'conventional'`` and ``'quadratic'`` weighting and
    ``symmetrize=True`` are supported by both estimators. When a random
    catalogue is set in ``'correlation'`` mode, the worker also stores
    :attr:`stack_fkp` (:math:`I_D - I_R` for ``'conventional'`` weighting,
    or :math:`[(w_L L)\star(D - \alpha R)]/Q_{0,D}` for ``'quadratic'``),
    :attr:`stack_rand` (:math:`I_R`), :attr:`stack_rand_weight`
    (:math:`w_L \star R`), :attr:`stack_valid_mask`, and :attr:`fkp_alpha`
    (:math:`\sum D / \sum R`). The loop estimator raises if randoms are
    set.

    The sky stack does not use the survey enclosing box. :attr:`n_gal_stacked`
    and :attr:`n_ran_stacked` count objects whose shifted coordinates fall
    inside the cube.

    Parameters
    ----------
        stack_estimator : {'loop', 'correlation'}, default 'loop'
            Which measurement to run.
        stack_angular_num_nearby_pix : int, default 4
            Map pixels kept on each side of the centre. ``4`` is a 9×9 cubelet;
            ``0`` keeps only the centre pixel.
        stack_weighting : {'conventional', 'quadratic'}, default 'conventional'
            Normalisation scheme used by both estimators.
        symmetrize: bool, default False.
            Mirror the cubelet about zero line-of-sight separation.
        dchi_mpc: float, default 4.
            Comoving width, in Mpc, of the line-of-sight sum used by the
            correlation estimator.
        centre_pixels: bool, default True.
            Add half a cell before the nearest-grid deposit, matching the
            lightcone paint of a WCS pixel.
        ra_gal, dec_gal, z_gal: arrays, optional.
            Galaxy catalogue. Stored on the worker.
        weights_gal: array, optional.
            Per-galaxy weights. ``None`` is unit weight.
        ra_rand, dec_rand, z_rand: arrays, optional.
            Random catalogue. The correlation estimator then stores the
            random-subtracted cubelet on :attr:`stack_fkp`.
        weights_rand: array, optional.
            Per-random weights. ``None`` is unit weight.
        n_chi: int, default 5.
            Number of comoving distance nodes used to band-average the
            transverse pixel and beam windows.
        kperp_edges: array_like, optional.
            Explicit :math:`k_\perp` integration bin edges in Mpc^-1.
        n_kperp: int, default 256.
            Number of uniform :math:`k_\perp` bins when ``kperp_edges`` is
            ``None``.
        kperp_max: float, optional.
            Upper limit of the :math:`k_\perp` integration grid in Mpc^-1.
        include_pixel_window: bool, default True.
            Include the square-pixel top-hat window in the forward model.
        include_beam_window: bool, default True.
            Include the Gaussian dish beam in the forward model when
            :attr:`sigma_beam_ch` is set.
        pixel_power: float, default 2.
            Exponent of the square-pixel window (:math:`|W_{\rm pix}|^2`).
        beam_mode : {'continuous', 'discrete'}, default 'continuous'
            Beam representation used by :class:`~meer21cm.los_model.TransverseProjectionModel`.
        power_kmu_func: callable, optional.
            Optional custom callable ``power_kmu_func(k, mu)`` replacing the
            analytic 3D power model.
        radial_transfer: :class:`~meer21cm.transfer.RadialTransferFunction` or callable, optional.
            Default empirical radial foreground-cleaning transfer
            :math:`T_{\rm clean}(k_\parallel)` applied in
            :meth:`model_3d_stack`, :meth:`model_1d_stack`, and
            :meth:`compile_1d_model`. Mutually exclusive with ``clean_matrix``.
        clean_matrix: array_like, optional.
            Default linear frequency-axis cleaning matrix :math:`\mathbb{M}`
            of shape ``(n_ch, n_ch)`` in native channel order. Mutually
            exclusive with ``radial_transfer``.
        aperture : {'central', 'tophat', 'gaussian'}, default 'central'
            Default 2D angular aperture for :meth:`project_1d`,
            :meth:`model_1d_stack`, and :meth:`compile_1d_model`.
        aperture_radius: float, optional.
            Default aperture radius / Gaussian :math:`\sigma` in map pixels
            (``None`` uses the band-median ``sigma_beam_ch`` in pixels for
            ``'gaussian'``, or ``1.0`` for ``'tophat'``).
        aperture_weights: array_like, optional.
            Optional default custom 2D angular weight array of shape
            ``(2*n_nearby+1, 2*n_nearby+1)``.
        **params:
            Passed to :class:`meer21cm.power.PowerSpectrum`. ``data`` and
            ``weights_map_pixel`` are the intensity map and :math:`w_L`.
    """

    def __init__(
        self,
        stack_estimator="loop",
        stack_angular_num_nearby_pix=4,
        stack_weighting="conventional",
        symmetrize=False,
        dchi_mpc=4.0,
        centre_pixels=True,
        ra_gal=None,
        dec_gal=None,
        z_gal=None,
        weights_gal=None,
        ra_rand=None,
        dec_rand=None,
        z_rand=None,
        weights_rand=None,
        n_chi=5,
        kperp_edges=None,
        n_kperp=256,
        kperp_max=None,
        include_pixel_window=True,
        include_beam_window=True,
        pixel_power=2,
        beam_mode="continuous",
        power_kmu_func=None,
        radial_transfer=None,
        clean_matrix=None,
        aperture="central",
        aperture_radius=None,
        aperture_weights=None,
        **params,
    ):
        if stack_estimator not in ("loop", "correlation"):
            raise ValueError(
                "stack_estimator must be 'loop' or 'correlation', "
                f"got {stack_estimator!r}"
            )
        if stack_weighting not in ("conventional", "quadratic"):
            raise ValueError(
                "stack_weighting must be 'conventional' or 'quadratic', "
                f"got {stack_weighting!r}"
            )
        if int(stack_angular_num_nearby_pix) < 0:
            raise ValueError(
                "stack_angular_num_nearby_pix must be non-negative, "
                f"got {stack_angular_num_nearby_pix!r}"
            )
        if not np.isfinite(float(dchi_mpc)) or float(dchi_mpc) <= 0.0:
            raise ValueError("dchi_mpc must be positive")
        if int(n_chi) < 1:
            raise ValueError("n_chi must be >= 1")
        if int(n_kperp) < 8:
            raise ValueError("n_kperp must be at least 8")
        if beam_mode not in ("continuous", "discrete"):
            raise ValueError(
                f"beam_mode must be 'continuous' or 'discrete', got {beam_mode!r}"
            )
        kperp_edges_arr = (
            None if kperp_edges is None else np.asarray(kperp_edges, dtype=float)
        )
        if kperp_edges_arr is not None and (
            kperp_edges_arr.ndim != 1 or kperp_edges_arr.size < 2
        ):
            raise ValueError("kperp_edges must be a 1-D array with at least two edges")
        if clean_matrix is not None and radial_transfer is not None:
            raise ValueError("Pass either clean_matrix or radial_transfer, not both")
        gal_cat = _validate_catalogue_arrays("gal", ra_gal, dec_gal, z_gal, weights_gal)
        rand_cat = _validate_catalogue_arrays(
            "rand", ra_rand, dec_rand, z_rand, weights_rand
        )
        super().__init__(**params)
        self._chi_ch = None
        self._dchi_ch = None
        self._pair_weight_cubes_cache = None
        self._stack_pair_weight_cache = None
        self._stack_pixel_window_cache = None
        self._stack_matter_power_cache = None
        self._stack_1d_operator_cache = None
        self._radial_transfer = None
        self._clean_matrix = None
        self._aperture_weights = None

        self._stack_estimator = stack_estimator
        self._stack_angular_num_nearby_pix = int(stack_angular_num_nearby_pix)
        self._stack_weighting = stack_weighting
        self._symmetrize = bool(symmetrize)
        self._dchi_mpc = float(dchi_mpc)
        self._centre_pixels = bool(centre_pixels)
        self._n_chi = int(n_chi)
        self._kperp_edges = kperp_edges_arr
        self._n_kperp = int(n_kperp)
        self._kperp_max = None if kperp_max is None else float(kperp_max)
        self._include_pixel_window = bool(include_pixel_window)
        self._include_beam_window = bool(include_beam_window)
        self._pixel_power = float(pixel_power)
        self._beam_mode = beam_mode
        self._power_kmu_func = power_kmu_func
        self.radial_transfer = radial_transfer
        self.clean_matrix = clean_matrix
        self.aperture = aperture
        self.aperture_radius = aperture_radius
        self.aperture_weights = aperture_weights
        self._stack_3d = None
        self._stack_weight = None
        self._stack_fkp = None
        self._stack_rand = None
        self._stack_rand_weight = None
        self._stack_valid_mask = None
        self._bin_chi_edges = None
        self._bin_chi_centres = None
        self._bin_channel_which = None
        self._s_parallel_mpc = None
        self.fkp_alpha = None
        self.n_gal_stacked = 0
        self.n_ran_stacked = 0
        if gal_cat is not None:
            self._ra_gal, self._dec_gal, self._z_gal, w_g = gal_cat
            if w_g is not None:
                self.weights_gal = w_g
            self._clean_tagged_cache("gal_cat")
        if rand_cat is not None:
            self.ra_rand, self.dec_rand, self.z_rand, w_r = rand_cat
            if w_r is not None:
                self.weights_rand = w_r

    # -- stacking & modelling configuration properties with cache invalidation --
    @property
    def stack_estimator(self):
        """Stacking estimator backend: ``'loop'`` or ``'correlation'``."""
        return self._stack_estimator

    @stack_estimator.setter
    def stack_estimator(self, value):
        self._stack_estimator = value
        self._clean_tagged_cache("stack_geom")

    @property
    def stack_angular_num_nearby_pix(self):
        """Angular cubelet half-width in map pixels."""
        return self._stack_angular_num_nearby_pix

    @stack_angular_num_nearby_pix.setter
    def stack_angular_num_nearby_pix(self, value):
        val = int(value)
        if val < 0:
            raise ValueError(
                f"stack_angular_num_nearby_pix must be non-negative, got {value!r}"
            )
        self._stack_angular_num_nearby_pix = val
        self._clean_tagged_cache("stack_geom")
        self._clean_tagged_cache("stack_aperture")

    @property
    def stack_weighting(self):
        """Stacking normalisation scheme: ``'conventional'`` or ``'quadratic'``."""
        return self._stack_weighting

    @stack_weighting.setter
    def stack_weighting(self, value):
        self._stack_weighting = value
        self._clean_tagged_cache("stack_geom")

    @property
    def symmetrize(self):
        """Whether to fold :math:`\\pm s_\\parallel` lags before normalising."""
        return self._symmetrize

    @symmetrize.setter
    def symmetrize(self, value):
        self._symmetrize = bool(value)
        self._clean_tagged_cache("stack_geom")

    @property
    def dchi_mpc(self):
        """Uniform comoving LOS bin width in Mpc for correlation stacking."""
        return self._dchi_mpc

    @dchi_mpc.setter
    def dchi_mpc(self, value):
        val = float(value)
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError("dchi_mpc must be positive")
        self._dchi_mpc = val
        self._clean_tagged_cache("stack_geom")

    @property
    def centre_pixels(self):
        """Whether to shift WCS pixel coordinates by +0.5 before NGP painting."""
        return self._centre_pixels

    @centre_pixels.setter
    def centre_pixels(self, value):
        self._centre_pixels = bool(value)
        self._clean_tagged_cache("stack_geom")

    @property
    def n_chi(self):
        """Number of comoving distance nodes for band-averaging the transverse window."""
        return self._n_chi

    @n_chi.setter
    def n_chi(self, value):
        val = int(value)
        if val < 1:
            raise ValueError("n_chi must be >= 1")
        self._n_chi = val
        self._clean_tagged_cache("los_grid")

    @property
    def n_kperp(self):
        """Number of uniform :math:`k_\\perp` integration bins."""
        return self._n_kperp

    @n_kperp.setter
    def n_kperp(self, value):
        val = int(value)
        if val < 8:
            raise ValueError("n_kperp must be at least 8")
        self._n_kperp = val
        self._clean_tagged_cache("los_grid")

    @property
    def kperp_max(self):
        """Optional upper limit of the :math:`k_\\perp` grid, in Mpc^-1."""
        return self._kperp_max

    @kperp_max.setter
    def kperp_max(self, value):
        self._kperp_max = None if value is None else float(value)
        self._clean_tagged_cache("los_grid")

    @property
    def include_pixel_window(self):
        """Whether to include the square-pixel top-hat window in the model."""
        return self._include_pixel_window

    @include_pixel_window.setter
    def include_pixel_window(self, value):
        self._include_pixel_window = bool(value)
        self._clean_tagged_cache("los_grid")

    @property
    def include_beam_window(self):
        """Whether to include the Gaussian dish beam in the model."""
        return self._include_beam_window

    @include_beam_window.setter
    def include_beam_window(self, value):
        self._include_beam_window = bool(value)
        self._clean_tagged_cache("beam")

    @property
    def pixel_power(self):
        """Exponent of the square-pixel top-hat window (default 2)."""
        return self._pixel_power

    @pixel_power.setter
    def pixel_power(self, value):
        val = float(value)
        if val < 0.0:
            raise ValueError(f"pixel_power must be non-negative, got {value!r}")
        self._pixel_power = val
        self._clean_tagged_cache("los_grid")

    @property
    def beam_mode(self):
        """Dish-beam representation: ``'continuous'`` or ``'discrete'``."""
        return self._beam_mode

    @beam_mode.setter
    def beam_mode(self, value):
        if value not in ("continuous", "discrete"):
            raise ValueError(
                f"beam_mode must be 'continuous' or 'discrete', got {value!r}"
            )
        self._beam_mode = value
        self._clean_tagged_cache("beam")

    @property
    def power_kmu_func(self):
        """Optional replacement callable ``power_kmu_func(k, mu)`` for 3D power."""
        return self._power_kmu_func

    @power_kmu_func.setter
    def power_kmu_func(self, value):
        self._power_kmu_func = value
        self._clean_tagged_cache("los_grid")

    @property
    def radial_transfer(self):
        """Default empirical radial cleaning transfer (``RadialTransferFunction``, callable, or ``None``)."""
        return self._radial_transfer

    @radial_transfer.setter
    def radial_transfer(self, value):
        if value is not None:
            if getattr(self, "_clean_matrix", None) is not None:
                raise ValueError(
                    "Pass either clean_matrix or radial_transfer, not both; "
                    "clear clean_matrix=None first"
                )
            if not (hasattr(value, "cleaning_transfer") or callable(value)):
                raise TypeError(
                    "radial_transfer must be a RadialTransferFunction, callable, "
                    f"or None, got {type(value).__name__}"
                )
        self._radial_transfer = value
        self._clean_tagged_cache("stack_clean")

    @property
    def clean_matrix(self):
        """Default linear frequency-axis cleaning matrix :math:`\\mathbb{M}` in native channel order."""
        return self._clean_matrix

    @clean_matrix.setter
    def clean_matrix(self, value):
        if value is not None:
            if getattr(self, "_radial_transfer", None) is not None:
                raise ValueError(
                    "Pass either clean_matrix or radial_transfer, not both; "
                    "clear radial_transfer=None first"
                )
            mat = np.asarray(value, dtype=float)
            if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
                raise ValueError("clean_matrix must be a square 2D array")
            self._clean_matrix = mat
        else:
            self._clean_matrix = None
        self._clean_tagged_cache("stack_clean")

    @property
    def aperture(self):
        """Default 2D angular aperture for :meth:`project_1d` and :meth:`model_1d_stack`."""
        return self._aperture

    @aperture.setter
    def aperture(self, value):
        mode = str(value).lower()
        if mode not in ("central", "tophat", "gaussian"):
            raise ValueError(
                f"aperture must be 'central', 'tophat', or 'gaussian', got {value!r}"
            )
        self._aperture = mode
        self._clean_tagged_cache("stack_aperture")

    @property
    def aperture_radius(self):
        """Default aperture radius / Gaussian :math:`\\sigma` in map pixels (``None`` = auto)."""
        return self._aperture_radius

    @aperture_radius.setter
    def aperture_radius(self, value):
        if value is not None:
            val = float(value)
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"aperture_radius must be finite and >= 0, got {value!r}"
                )
            self._aperture_radius = val
        else:
            self._aperture_radius = None
        self._clean_tagged_cache("stack_aperture")

    @property
    def aperture_weights(self):
        """Optional default custom 2D angular aperture weights."""
        return self._aperture_weights

    @aperture_weights.setter
    def aperture_weights(self, value):
        if value is not None:
            arr = np.asarray(value, dtype=float)
            side = 2 * int(self._stack_angular_num_nearby_pix) + 1
            if arr.shape != (side, side):
                raise ValueError(
                    f"aperture_weights must have shape {(side, side)}, got {arr.shape}"
                )
            self._aperture_weights = arr.copy()
        else:
            self._aperture_weights = None
        self._clean_tagged_cache("stack_aperture")

    @classmethod
    def from_power_spectrum(cls, ps, data=None, **kwargs):
        """Build a :class:`Stacking` worker from a :class:`PowerSpectrum`-like object.

        Copies the map geometry, frequency axis, weights, beam, cosmological
        model parameters, and any attached galaxy/random catalogues so the
        stacking measurement and forward model match ``ps``.

        Parameters
        ----------
        ps : object
            A :class:`~meer21cm.power.PowerSpectrum`,
            :class:`~meer21cm.mock.MockSimulation`, or compatible object.
        data : array_like, optional
            Map cube to attach. Defaults to ``ps.data``.
        **kwargs
            Constructor overrides forwarded to :class:`Stacking`.

        Returns
        -------
        Stacking
        """
        params = {
            "filter_map_los": False,
            "auto_set_radecnu_bounds": False,
            "init_box_from_map_data": False,
        }
        skymap = getattr(ps, "skymap", None)
        if skymap is not None:
            params["skymap"] = skymap
        for key in (
            "nu",
            "wproj",
            "num_pix_x",
            "num_pix_y",
            "weights_map_pixel",
            "W_HI",
            "sigma_beam_ch",
            "beam_model",
            "beam_unit",
            "ra_range",
            "dec_range",
            "precision",
            "batch_number",
            "mean_amp_1",
            "mean_amp_2",
            "sigma_v_1",
            "sigma_v_2",
            "tracer_bias_1",
            "tracer_bias_2",
            "omega_hi",
            "fog_profile",
            "cross_coeff",
            "kaiser_rsd",
            "ps_type",
            "fiducial_cosmology",
            "true_cosmology",
            "backend",
        ):
            if key in kwargs or (
                key in ("wproj", "num_pix_x", "num_pix_y") and "skymap" in params
            ):
                continue
            val = getattr(ps, key, None)
            if val is not None:
                params[key] = val
        # Copy catalogues only when complete (and not overridden)
        if all(k not in kwargs for k in ("ra_gal", "dec_gal", "z_gal")):
            if (
                getattr(ps, "_ra_gal", None) is not None
                and getattr(ps, "_dec_gal", None) is not None
                and getattr(ps, "_z_gal", None) is not None
            ):
                params["ra_gal"] = ps.ra_gal
                params["dec_gal"] = ps.dec_gal
                params["z_gal"] = ps.z_gal
                if (
                    "weights_gal" not in kwargs
                    and getattr(ps, "weights_gal", None) is not None
                ):
                    params["weights_gal"] = ps.weights_gal
        if all(k not in kwargs for k in ("ra_rand", "dec_rand", "z_rand")):
            if (
                getattr(ps, "ra_rand", None) is not None
                and getattr(ps, "dec_rand", None) is not None
                and getattr(ps, "z_rand", None) is not None
            ):
                params["ra_rand"] = ps.ra_rand
                params["dec_rand"] = ps.dec_rand
                params["z_rand"] = ps.z_rand
                if (
                    "weights_rand" not in kwargs
                    and getattr(ps, "weights_rand", None) is not None
                ):
                    params["weights_rand"] = ps.weights_rand
        if data is None:
            data = getattr(ps, "data", None)
        params.update(kwargs)
        return cls(data=data, **params)

    def read_rand_cat(
        self,
        rand_files,
        ra_col="RA",
        dec_col="DEC",
        z_col="Z",
        weight_col=None,
        trim=True,
    ):
        """Read one or more FITS random catalogues and attach them to the worker.

        Uses :func:`meer21cm.io.read_catalogue_fits` to concatenate multiple
        random files.

        Parameters
        ----------
        rand_files : path or sequence of path
            Single FITS file path or sequence of FITS file paths.
        ra_col, dec_col, z_col : str, default 'RA', 'DEC', 'Z'
            Coordinate column names in HDU 1.
        weight_col : str, optional
            Per-object weight column. ``None`` leaves :attr:`weights_rand`
            unset (unit weights).
        trim : bool, default True
            If True, trim the randoms to the worker's ``ra_range``,
            ``dec_range``, and frequency/redshift window.

        Returns
        -------
        n_rand : int
            Number of random objects stored after optional trimming.
        """
        if isinstance(rand_files, (str, Path)):
            paths = [Path(rand_files)]
        else:
            paths = [Path(p) for p in rand_files]
        if len(paths) == 0:
            raise ValueError("rand_files must contain at least one FITS path")
        ra_r, dec_r, z_r, w_r = read_catalogue_fits(
            paths,
            ra_col=ra_col,
            dec_col=dec_col,
            z_col=z_col,
            weight_col=weight_col,
        )
        if trim:
            keep = self._objects_in_survey(ra_r, dec_r, z_r)
            ra_r = ra_r[keep]
            dec_r = dec_r[keep]
            z_r = z_r[keep]
            w_r = w_r[keep]
        self.ra_rand = ra_r
        self.dec_rand = dec_r
        self.z_rand = z_r
        self.weights_rand = None if weight_col is None else w_r
        return int(ra_r.size)

    @property
    def stack_3d(self):
        """
        Number-count cubelet from the last :meth:`run_stack`.

        This is the average of the map around the galaxies. A run with
        randoms leaves this cubelet unchanged and stores the subtraction
        on :attr:`stack_fkp`. Returns ``None`` if :meth:`run_stack` has
        not been called.
        """
        if self._stack_3d is None:
            logger.warning("stack_3d is unset; call run_stack() first")
            return None
        return self._stack_3d

    @property
    def stack_weight(self):
        """
        Cubelet weight from the last :meth:`run_stack`.

        Conventional weighting stores :math:`\\sum_i w^{\\rm gal}_i w_L`
        at each lag. Returns ``None`` if :meth:`run_stack` has not been called.
        """
        if self._stack_weight is None:
            logger.warning("stack_weight is unset; call run_stack() first")
            return None
        return self._stack_weight

    @property
    def stack_fkp(self):
        """
        Random-subtracted cubelet from the last correlation run with randoms.

        Equals :math:`I_D - I_R` for ``stack_weighting='conventional'`` and
        :math:`[(w_L L)\\star(D - \\alpha R)] / Q_{0,D}` for
        ``stack_weighting='quadratic'``. ``None`` when the last run had no
        randoms.
        """
        return self._stack_fkp

    @property
    def stack_rand(self):
        """Random-position cubelet :math:`I_R` from the last correlation run, or ``None``."""
        return self._stack_rand

    @property
    def stack_rand_weight(self):
        """Random pair-count cubelet :math:`w_L \\star R` from the last correlation run, or ``None``."""
        return self._stack_rand_weight

    @property
    def stack_valid_mask(self):
        """Boolean mask of lags with valid data and random pairs, or ``None``."""
        return self._stack_valid_mask

    @property
    def bin_chi_edges(self):
        """Comoving LOS bin edges in Mpc from the last correlation run, or ``None``."""
        return self._bin_chi_edges

    @property
    def bin_chi_centres(self):
        """Comoving LOS bin centres in Mpc from the last correlation run, or ``None``."""
        return self._bin_chi_centres

    @property
    def bin_channel_which(self):
        """Bin assignment of sorted channels from the last correlation run, or ``None``."""
        return self._bin_channel_which

    @property
    def s_parallel_mpc(self):
        """Comoving LOS lag axis in Mpc for the last correlation run, or ``None``."""
        return self._s_parallel_mpc

    @property
    def delta_i(self):
        """Integer angular lag indices along axis 0 (``-n_nearby`` to ``+n_nearby``)."""
        n = int(self.stack_angular_num_nearby_pix)
        return np.arange(-n, n + 1, dtype=int)

    @property
    def delta_j(self):
        """Integer angular lag indices along axis 1 (``-n_nearby`` to ``+n_nearby``)."""
        n = int(self.stack_angular_num_nearby_pix)
        return np.arange(-n, n + 1, dtype=int)

    def channel_chi_mpc(self):
        """
        Comoving distance of each frequency channel, in Mpc.

        Uses the fiducial cosmology.
        """
        return channel_comoving_distances(self)

    def _clear_random_outputs(self):
        """Reset random-catalogue outputs so stale values never leak across runs."""
        self._stack_fkp = None
        self._stack_rand = None
        self._stack_rand_weight = None
        self._stack_valid_mask = None
        self.fkp_alpha = None
        self.n_ran_stacked = 0

    def _default_gaussian_aperture_pixels(self):
        """Band-median Gaussian beam width in map pixels, falling back to 1.0."""
        sigma_ch = getattr(self, "sigma_beam_ch", None)
        if sigma_ch is None:
            return 1.0
        sigma_arr = np.atleast_1d(np.asarray(sigma_ch, dtype=float))
        sigma_deg = float(np.nanmedian(np.abs(sigma_arr)))
        pix_deg = float(self.pix_resol)
        if not np.isfinite(sigma_deg) or sigma_deg <= 0.0 or pix_deg <= 0.0:
            return 1.0
        return sigma_deg / pix_deg

    def _resolve_aperture(
        self, n_nearby, aperture=_UNSET, radius=_UNSET, weights_2d=_UNSET
    ):
        """Resolve per-call aperture overrides against instance defaults."""
        explicit_ap = aperture is not _UNSET
        explicit_rad = radius is not _UNSET
        explicit_w2d = weights_2d is not _UNSET
        if explicit_w2d:
            w2d = weights_2d
            ap = self.aperture if not explicit_ap else aperture
            rad = self.aperture_radius if not explicit_rad else radius
        elif explicit_ap or explicit_rad:
            w2d = None
            ap = self.aperture if not explicit_ap else aperture
            rad = (
                None
                if (explicit_ap and not explicit_rad)
                else (self.aperture_radius if not explicit_rad else radius)
            )
        else:
            w2d = self.aperture_weights
            ap = self.aperture
            rad = self.aperture_radius
        if w2d is None and str(ap).lower() == "gaussian" and rad is None:
            rad = self._default_gaussian_aperture_pixels()
        return ap, rad, w2d

    def _resolve_cleaning(self, clean_matrix=_UNSET, radial_transfer=_UNSET):
        """Resolve per-call cleaning overrides against instance defaults."""
        cm_given = clean_matrix is not _UNSET
        rt_given = radial_transfer is not _UNSET
        if cm_given and rt_given:
            cm, rt = clean_matrix, radial_transfer
        elif cm_given:
            cm = clean_matrix
            rt = None if cm is not None else self.radial_transfer
        elif rt_given:
            rt = radial_transfer
            cm = None if rt is not None else self.clean_matrix
        else:
            cm, rt = self.clean_matrix, self.radial_transfer
        if cm is not None and rt is not None:
            raise ValueError("Pass either clean_matrix or radial_transfer, not both")
        return cm, rt

    def project_1d(
        self,
        cubelet=None,
        aperture=_UNSET,
        radius=_UNSET,
        weights_2d=_UNSET,
        normalize=True,
    ):
        """Project a 3D stacked cubelet onto a 1D line-of-sight spectrum.

        Parameters
        ----------
        cubelet : ndarray, optional
            3D array of shape ``(2*n_nearby+1, 2*n_nearby+1, n_los)``.
            Defaults to :attr:`stack_3d`.
        aperture : {'central', 'tophat', 'gaussian'}, optional
            Preset 2D angular aperture when ``weights_2d`` is omitted. Defaults
            to :attr:`aperture`.
        radius : float, optional
            Aperture radius / Gaussian :math:`\\sigma` in map pixels. Defaults
            to :attr:`aperture_radius` (for ``aperture='gaussian'`` with
            ``None``, uses the band-median ``sigma_beam_ch`` in pixel units
            when available, else ``1.0``).
        weights_2d : array_like, optional
            Custom 2D angular weight array overriding ``aperture``. Defaults to
            :attr:`aperture_weights` when neither ``aperture`` nor ``radius``
            is passed.
        normalize : bool, default True
            Normalise the 2D aperture weights to unit sum before contraction.

        Returns
        -------
        spectrum : ndarray
            1D projected spectrum of shape ``(n_los,)``.
        """
        if cubelet is None:
            cubelet = self.stack_3d
            if cubelet is None:
                raise ValueError(
                    "cubelet is None and stack_3d is unset; call run_stack() first"
                )
        cube = np.asarray(cubelet, dtype=float)
        if cube.ndim != 3 or cube.shape[0] != cube.shape[1] or cube.shape[0] % 2 == 0:
            raise ValueError(
                f"cubelet must have shape (2*n+1, 2*n+1, n_los), got {cube.shape}"
            )
        n_nearby = cube.shape[0] // 2
        ap, rad, w2d = self._resolve_aperture(
            n_nearby, aperture=aperture, radius=radius, weights_2d=weights_2d
        )
        kernel = aperture_weights_2d(
            n_nearby,
            aperture=ap,
            radius=rad,
            weights_2d=w2d,
            normalize=normalize,
        )
        return np.tensordot(kernel, cube, axes=([0, 1], [0, 1]))

    def run_stack(self):
        """
        Measure the cubelet with the selected estimator.

        The return value is the number-count stack and its pair-count
        weight. A correlation run with randoms also sets :attr:`stack_fkp`,
        :attr:`stack_rand`, :attr:`stack_rand_weight`,
        :attr:`stack_valid_mask`, and :attr:`fkp_alpha`.

        Returns
        -------
            stack_3d, stack_weight: arrays.
                Number-count cubelet and its pair-count weight.
        """
        if self.stack_weighting not in ("conventional", "quadratic"):
            raise ValueError(
                "stack_weighting must be 'conventional' or 'quadratic', "
                f"got {self.stack_weighting!r}"
            )
        if self.stack_estimator == "loop":
            if self.ra_rand is not None:
                raise ValueError("randoms are used by the correlation estimator")
            self._clear_random_outputs()
            self._bin_chi_edges = None
            self._bin_chi_centres = None
            self._bin_channel_which = None
            self._s_parallel_mpc = None
            cube, weight = stack(
                self,
                weights_gal=self.weights_gal,
                weighting=self.stack_weighting,
                stack_angular_num_nearby_pix=self.stack_angular_num_nearby_pix,
                symmetrize=self.symmetrize,
            )
            self.n_gal_stacked = int(np.size(self.ra_gal))
        elif self.stack_estimator == "correlation":
            cube, weight = self._correlation_stack()
        else:
            raise ValueError(
                "stack_estimator must be 'loop' or 'correlation', "
                f"got {self.stack_estimator!r}"
            )
        self._stack_3d = cube
        self._stack_weight = weight
        return cube, weight

    def _correlation_stack(self):
        """Paint, rebin, and correlate. The galaxy field is the weighted counts."""
        try:
            ra = self.ra_gal
            dec = self.dec_gal
            redshift = self.z_gal
        except AttributeError as err:
            raise ValueError("ra_gal, dec_gal and z_gal are required") from err
        gal_cat = _validate_catalogue_arrays("gal", ra, dec, redshift, self.weights_gal)
        if gal_cat is None:
            raise ValueError("ra_gal, dec_gal and z_gal are required")
        ra, dec, redshift, w_gal = gal_cat
        positions, inside = sky_mesh_positions(
            ra,
            dec,
            redshift,
            self.wproj,
            self.nu,
            self.data.shape,
            centre_pixels=self.centre_pixels,
        )
        if w_gal is None:
            mass = np.ones(ra.size, dtype=float)[inside]
        else:
            mass = w_gal[inside]
        self.n_gal_stacked = int(inside.sum())
        counts = paint_sky_counts(positions, self.data.shape, mass=mass)
        chi = self.channel_chi_mpc()
        _order, edges, centres, which = comoving_bin_indices(chi, self.dchi_mpc)
        self._bin_chi_edges = edges
        self._bin_chi_centres = centres
        self._bin_channel_which = which
        n_bin = centres.size
        self._s_parallel_mpc = (
            np.arange(-(n_bin - 1), n_bin, dtype=float) * self.dchi_mpc
        )
        weighted, weight, counts_b, _centres = rebin_sightlines(
            np.asarray(self.w_HI, dtype=float) * np.asarray(self.data, dtype=float),
            np.asarray(self.w_HI, dtype=float),
            counts,
            chi,
            self.dchi_mpc,
        )
        random_b = None
        self._clear_random_outputs()
        if (
            self.ra_rand is not None
            or self.dec_rand is not None
            or self.z_rand is not None
            or self.weights_rand is not None
        ):
            random_b, self.n_ran_stacked = self._rebinned_random_counts(chi)
        (
            data,
            fkp,
            denominator,
            alpha,
            rand_stack,
            rand_weight,
            valid_mask,
        ) = data_and_fkp_cubelets(
            weighted,
            weight,
            counts_b,
            self.stack_angular_num_nearby_pix,
            random_counts=random_b,
            weighting=self.stack_weighting,
            symmetrize=self.symmetrize,
            return_details=True,
        )
        self._stack_fkp = fkp
        self._stack_rand = rand_stack
        self._stack_rand_weight = rand_weight
        self._stack_valid_mask = valid_mask
        self.fkp_alpha = alpha
        return data, denominator

    def _rebinned_random_counts(self, chi):
        """Paint the random catalogue and sum it once onto the stack's LOS bins."""
        rand_cat = _validate_catalogue_arrays(
            "rand", self.ra_rand, self.dec_rand, self.z_rand, self.weights_rand
        )
        ra, dec, redshift, w_rand = rand_cat
        positions, inside = sky_mesh_positions(
            ra,
            dec,
            redshift,
            self.wproj,
            self.nu,
            self.data.shape,
            centre_pixels=self.centre_pixels,
        )
        if w_rand is None:
            mass = np.ones(ra.size, dtype=float)[inside]
        else:
            mass = w_rand[inside]
        painted = paint_sky_counts(positions, self.data.shape, mass=mass)
        counts, _centres = rebin_cube(painted, chi, self.dchi_mpc)
        return counts, int(inside.sum())

    # -- forward model -------------------------------------------------
    @property
    def _transverse_model(self):
        """Live :class:`~meer21cm.los_model.TransverseProjectionModel` bound to ``self``."""
        return TransverseProjectionModel(
            self,
            n_chi=self.n_chi,
            kperp_edges=self._kperp_edges,
            n_kperp=self.n_kperp,
            kperp_max=self.kperp_max,
            include_pixel_window=self.include_pixel_window,
            include_beam_window=self.include_beam_window,
            pixel_power=self.pixel_power,
            beam_power=1.0,
            beam_mode=self.beam_mode,
            power_kmu_func=self.power_kmu_func,
            enforce_first_zero=False,
        )

    @property
    @tagging("nu", "cosmo_fid")
    def chi_ch(self):
        """Comoving distance to each frequency channel centre, in Mpc."""
        if self._chi_ch is None:
            self._chi_ch = channel_comoving_distances(self)
        return self._chi_ch

    @property
    @tagging("nu", "cosmo_fid")
    def dchi_ch(self):
        """Comoving width of each frequency channel, in Mpc."""
        if self._dchi_ch is None:
            self._dchi_ch = channel_comoving_widths(self)
        return self._dchi_ch

    @property
    def kperp_edges(self):
        """Edges of the :math:`k_\\perp` integration bins, in Mpc^-1."""
        return self._transverse_model.kperp_edges

    @kperp_edges.setter
    def kperp_edges(self, value):
        if value is None:
            self._kperp_edges = None
        else:
            arr = np.asarray(value, dtype=float)
            if arr.ndim != 1 or arr.size < 2:
                raise ValueError(
                    "kperp_edges must be a 1-D array with at least two edges"
                )
            self._kperp_edges = arr
        self._clean_tagged_cache("los_grid")

    @property
    def kperp(self):
        """Centres of the :math:`k_\\perp` integration bins, in Mpc^-1."""
        return self._transverse_model.kperp

    @property
    def dk_perp(self):
        """Widths of the :math:`k_\\perp` integration bins, in Mpc^-1."""
        return self._transverse_model.dk_perp

    @property
    @tagging(
        "nu",
        "cosmo_fid",
        "skymap",
        "map_weights",
        "rand_cat",
        "gal_cat",
        "data_cube",
        "stack_geom",
    )
    def pair_weight_cubes_cache(self):
        """Cached ``(w_map_native, n_cube_native)`` cubes in native channel order."""
        if self._pair_weight_cubes_cache is None:
            self._pair_weight_cubes_cache = self._compute_pair_weight_cubes_native()
        return self._pair_weight_cubes_cache

    @property
    @tagging(
        "nu",
        "cosmo_fid",
        "skymap",
        "map_weights",
        "rand_cat",
        "gal_cat",
        "data_cube",
        "stack_geom",
    )
    def stack_pair_weight_cache(self):
        """Cached per-lag ``(n_ch, n_ch)`` pair-weight matrices."""
        if self._stack_pair_weight_cache is None:
            self._stack_pair_weight_cache = {}
        return self._stack_pair_weight_cache

    @property
    @tagging(
        "nu",
        "cosmo_fid",
        "skymap",
        "map_weights",
        "rand_cat",
        "gal_cat",
        "data_cube",
        "stack_geom",
        "los_grid",
    )
    def stack_pixel_window_cache(self):
        """Cached per-symmetric-lag pixel windows ``(nodes, weights, w_pix_nodes)``."""
        if self._stack_pixel_window_cache is None:
            self._stack_pixel_window_cache = {}
        return self._stack_pixel_window_cache

    @property
    @tagging("nu", "cosmo_fid", "cosmo_model", "skymap", "los_grid")
    def stack_matter_power_cache(self):
        """Cached real-space matter power ``(k_mesh, mu_mesh, pk_mm_r)`` on LOS grids."""
        if self._stack_matter_power_cache is None:
            self._stack_matter_power_cache = {}
        return self._stack_matter_power_cache

    @property
    @tagging(
        "nu",
        "cosmo_fid",
        "skymap",
        "map_weights",
        "rand_cat",
        "gal_cat",
        "data_cube",
        "stack_geom",
        "stack_clean",
        "stack_aperture",
        "los_grid",
    )
    def stack_1d_operator_cache(self):
        """Cached compiled sparse symmetric-key operators for :meth:`model_1d_stack`."""
        if self._stack_1d_operator_cache is None:
            self._stack_1d_operator_cache = {}
        return self._stack_1d_operator_cache

    def _compute_pair_weight_cubes_native(self):
        """Build ``(w_map, n_cube)`` in native channel order (expensive paint step)."""
        if self.data is not None:
            shape = tuple(int(n) for n in self.data.shape)
        else:
            shape = (int(self.num_pix_x), int(self.num_pix_y), int(np.size(self.nu)))
        w_hi = getattr(self, "w_HI", None)
        if w_hi is not None and tuple(w_hi.shape) == shape:
            w_map = np.asarray(w_hi, dtype=float)
        else:
            w_map = np.ones(shape, dtype=float)

        # Prefer randoms (smooth selection estimate), fall back to galaxies, else W_HI / uniform
        if (
            self.ra_rand is not None
            and self.dec_rand is not None
            and self.z_rand is not None
        ):
            positions, inside = sky_mesh_positions(
                self.ra_rand,
                self.dec_rand,
                self.z_rand,
                self.wproj,
                self.nu,
                shape,
                centre_pixels=self.centre_pixels,
            )
            mass = (
                np.ones(int(np.size(self.ra_rand)), dtype=float)[inside]
                if self.weights_rand is None
                else np.asarray(self.weights_rand, dtype=float)[inside]
            )
            n_cube = paint_sky_counts(positions, shape, mass=mass)
        elif (
            getattr(self, "_ra_gal", None) is not None
            and getattr(self, "_dec_gal", None) is not None
            and getattr(self, "_z_gal", None) is not None
        ):
            positions, inside = sky_mesh_positions(
                self.ra_gal,
                self.dec_gal,
                self.z_gal,
                self.wproj,
                self.nu,
                shape,
                centre_pixels=self.centre_pixels,
            )
            mass = (
                np.ones(int(np.size(self.ra_gal)), dtype=float)[inside]
                if self.weights_gal is None
                else np.asarray(self.weights_gal, dtype=float)[inside]
            )
            n_cube = paint_sky_counts(positions, shape, mass=mass)
        else:
            w_mask = getattr(self, "W_HI", None)
            if w_mask is not None and tuple(w_mask.shape) == shape:
                n_cube = np.asarray(w_mask, dtype=float)
            else:
                n_cube = np.ones(shape, dtype=float)
        return w_map, n_cube

    def _pair_weight_cubes(self, sort_chi=True):
        """Return cached ``(w_map, n_cube)`` cubes ordered by ascending chi or native channels."""
        w_map, n_cube = self.pair_weight_cubes_cache
        if sort_chi:
            order = np.argsort(self.chi_ch)
            return w_map[..., order], n_cube[..., order]
        return w_map, n_cube

    def _cached_pair_weight_matrix(
        self, w_map, n_cube, di, dj, *, separable=False, sort_chi=True
    ):
        """Retrieve or compute cached ``(n_ch, n_ch)`` pair-weight matrix for lag ``(di, dj)``."""
        cache = self.stack_pair_weight_cache
        key = (int(di), int(dj), bool(separable), bool(sort_chi))
        if key not in cache:
            cache[key] = self._pair_weight_matrix_for_lag(
                w_map, n_cube, di, dj, separable=separable
            )
        return cache[key]

    def _cached_matter_power(self, kpar_eval, kperp):
        """Retrieve or compute cached ``(k_mesh, mu_mesh, pk_mm_r)`` without mutating ``kmode``."""
        kpar_arr = np.atleast_1d(np.asarray(kpar_eval, dtype=float)).ravel()
        kperp_arr = np.atleast_1d(np.asarray(kperp, dtype=float)).ravel()
        cache = self.stack_matter_power_cache
        key = (kpar_arr.tobytes(), kperp_arr.tobytes())
        if key not in cache:
            k_mesh, mu_mesh = self._transverse_model.build_mesh(
                kpar_arr, kperp=kperp_arr
            )
            pk_mm_r = np.asarray(self.matter_power_spectrum_fnc(k_mesh), dtype=float)
            cache[key] = (k_mesh, mu_mesh, pk_mm_r)
        return cache[key]

    def _eval_power_3d(
        self,
        kpar_eval,
        kperp,
        *,
        which="cross",
        include_mean_amp=True,
        cross_shot_noise=0.0,
    ):
        """Evaluate 3D ``P(k, mu)`` using cached real-space matter power when analytic."""
        tm = self._transverse_model
        if self.power_kmu_func is not None:
            _km, _mm, power_3d = tm.eval_power_kmu(
                kpar_eval,
                which=which,
                include_mean_amp=include_mean_amp,
                cross_shot_noise=cross_shot_noise,
                preserve_cache=True,
                kperp=kperp,
            )
            return power_3d
        k_mesh, mu_mesh, pk_mm_r = self._cached_matter_power(kpar_eval, kperp)
        return tm.eval_power_kmu_from_matter(
            kpar_eval,
            pk_mm_r,
            which=which,
            include_mean_amp=include_mean_amp,
            cross_shot_noise=cross_shot_noise,
            k_mesh=k_mesh,
            mu_mesh=mu_mesh,
        )

    def _cached_transverse_window_sym(
        self,
        sym_key,
        chi_sorted,
        ch_weights,
        kperp,
        *,
        window_kwargs=None,
    ):
        """Evaluate band-averaged transverse window using cached pixel windows in continuous mode."""
        tm = self._transverse_model
        kw = {} if window_kwargs is None else dict(window_kwargs)
        kw.pop("channel_weights", None)
        b_mode = self.beam_mode if kw.get("beam_mode") is None else str(kw["beam_mode"])
        use_beam = (
            self.include_beam_window
            if kw.get("include_beam_window") is None
            else bool(kw["include_beam_window"])
        )
        if b_mode == "discrete" and use_beam and tm._sorted_beam_mpc() is not None:
            return tm.transverse_window(
                di=sym_key[0],
                dj=sym_key[1],
                chi_grid=chi_sorted,
                node_weights=ch_weights,
                kperp=kperp,
                **kw,
            )
        n_chi_eff = self.n_chi if kw.get("n_chi") is None else int(kw["n_chi"])
        n_phi_eff = int(kw.get("n_phi", 64))
        use_pix = (
            self.include_pixel_window
            if kw.get("include_pixel_window") is None
            else bool(kw["include_pixel_window"])
        )
        pix_pow = (
            self.pixel_power
            if kw.get("pixel_power") is None
            else float(kw["pixel_power"])
        )
        b_pow = 1.0 if kw.get("beam_power") is None else float(kw["beam_power"])
        ch_w_bytes = (
            None
            if ch_weights is None
            else np.asarray(ch_weights, dtype=float).tobytes()
        )
        cache = self.stack_pixel_window_cache
        cache_key = (
            int(sym_key[0]),
            int(sym_key[1]),
            n_chi_eff,
            n_phi_eff,
            use_pix,
            pix_pow,
            np.asarray(kperp, dtype=float).tobytes(),
            ch_w_bytes,
        )
        if cache_key not in cache:
            cache[cache_key] = tm.pixel_window_nodes(
                di=sym_key[0],
                dj=sym_key[1],
                chi_grid=chi_sorted,
                node_weights=ch_weights,
                n_chi=n_chi_eff,
                n_phi=n_phi_eff,
                include_pixel_window=use_pix,
                pixel_power=pix_pow,
                kperp=kperp,
            )
        nodes, weights, w_pix_nodes = cache[cache_key]
        beam_nodes = tm.beam_window_nodes(
            nodes,
            include_beam_window=use_beam,
            beam_power=b_pow,
            kperp=kperp,
        )
        return np.einsum("c,ck,ck->k", weights, w_pix_nodes, beam_nodes)

    @staticmethod
    def _pair_weight_matrix_for_lag(w_map, n_cube, di, dj, separable=False):
        """Build the ``(n_ch, n_ch)`` pair-weight matrix at angular lag ``(di, dj)``."""
        nx, ny, n_ch = w_map.shape
        if abs(int(di)) >= nx or abs(int(dj)) >= ny:
            return np.zeros((n_ch, n_ch), dtype=float)
        di_i, dj_i = int(di), int(dj)
        x_m = slice(max(0, di_i), nx + min(0, di_i))
        x_g = slice(max(0, -di_i), nx - max(0, di_i))
        y_m = slice(max(0, dj_i), ny + min(0, dj_i))
        y_g = slice(max(0, -dj_i), ny - max(0, dj_i))
        w_sub = w_map[x_m, y_m, :]
        n_sub = n_cube[x_g, y_g, :]
        if separable:
            return np.outer(w_sub.sum(axis=(0, 1)), n_sub.sum(axis=(0, 1)))
        w_flat = w_sub.reshape(-1, n_ch)
        n_flat = n_sub.reshape(-1, n_ch)
        return w_flat.T @ n_flat

    def _chi_nodes(self, n_chi=None, channel_weights=None):
        """Comoving distance nodes across the band and their pair weights."""
        return chi_nodes_and_weights(
            np.sort(self.chi_ch),
            n_chi=self.n_chi if n_chi is None else int(n_chi),
            weights=channel_weights,
        )

    def transverse_window(
        self,
        di=0,
        dj=0,
        n_chi=None,
        n_phi=64,
        include_pixel_window=None,
        include_beam_window=None,
        pixel_power=None,
        beam_mode=None,
        channel_weights=None,
    ):
        r"""Band-averaged transverse stacking window at angular lag :math:`(\Delta i, \Delta j)`.

        Delegates to :meth:`meer21cm.los_model.TransverseProjectionModel.transverse_window`
        with ``beam_power=1`` (linear map-leg dish beam) and default
        ``pixel_power=2`` (:math:`|W_{\rm pix}|^2`).

        Parameters
        ----------
        di, dj : int, default 0
            Integer angular lag offsets in map-pixel units.
        n_chi : int, optional
            Number of comoving distance nodes. Defaults to :attr:`n_chi`.
        n_phi : int, default 64
            Number of azimuthal angles for the square-pixel average.
        include_pixel_window : bool, optional
            Include the pixel top-hat window. Defaults to
            :attr:`include_pixel_window`.
        include_beam_window : bool, optional
            Include the dish beam window when :attr:`sigma_beam_ch` is set.
            Defaults to :attr:`include_beam_window`.
        pixel_power : int or float, optional
            Pixel-window exponent (default :attr:`pixel_power`, ``2``).
        beam_mode : {'continuous', 'discrete'}, optional
            ``'continuous'`` uses :func:`beam_window_amplitude` (continuous sky
            smoothing prior to pixelisation); ``'discrete'`` uses
            :func:`discrete_beam_window_amplitude` (pixel-grid Gaussian
            convolution). Defaults to :attr:`beam_mode`.
        channel_weights : array_like, optional
            Non-negative per-channel weights (in ascending :math:`\chi` order)
            used to weight the comoving distance nodes.

        Returns
        -------
        window : ndarray
            Band-averaged transverse window on :attr:`kperp`, shape
            ``(len(kperp),)``.
        """
        return self._transverse_model.transverse_window(
            di=di,
            dj=dj,
            chi_grid=np.sort(self.chi_ch),
            node_weights=channel_weights,
            n_chi=n_chi,
            n_phi=n_phi,
            include_pixel_window=include_pixel_window,
            include_beam_window=include_beam_window,
            pixel_power=pixel_power,
            beam_mode=beam_mode,
        )

    def model_1d_power(
        self,
        kpar,
        di=0,
        dj=0,
        which="cross",
        include_mean_amp=True,
        cross_shot_noise=0.0,
        **window_kwargs,
    ):
        r"""Transverse-projected 1D cross-power :math:`P_{1D}^{(\Delta i,\Delta j)}(k_\parallel)`.

        Evaluates

        .. math::
            P_{1D}^{(\Delta i, \Delta j)}(k_\parallel)
            = \frac{1}{2\pi} \int_0^{k_{\perp,\max}} k_\perp\,\mathrm{d}k_\perp\;
              \left[P_{Lg}(k, \mu) + P_{\rm SN}\right]\,
              \overline{W}_\times^{(\Delta i, \Delta j)}(k_\perp)

        with :math:`k = \sqrt{k_\perp^2 + k_\parallel^2}` and
        :math:`\mu = k_\parallel / k`, delegating to
        :meth:`meer21cm.los_model.TransverseProjectionModel.model_1d_power`.

        Parameters
        ----------
        kpar : array_like
            Line-of-sight wavenumbers in Mpc^-1.
        di, dj : int, default 0
            Integer angular lag offsets in map-pixel units.
        which : {'cross', 'auto_1', 'auto_2'}, default 'cross'
            Model power spectrum passed to :meth:`power_kmu`.
        include_mean_amp : bool, default True
            Multiply by ``mean_amp_1 * mean_amp_2`` (for ``'cross'``).
        cross_shot_noise : float or callable, default 0.0
            Optional cross shot noise added to :math:`P_{Lg}(k, \mu)`.
        **window_kwargs
            Forwarded to :meth:`transverse_window`.

        Returns
        -------
        p1d : ndarray
            Projected 1D power spectrum, shape ``(len(kpar),)``.
        """
        kw = dict(window_kwargs)
        ch_weights = kw.pop("channel_weights", None)
        tm = self._transverse_model
        edges = tm.kperp_edges
        kperp = 0.5 * (edges[:-1] + edges[1:])
        dk_perp = np.diff(edges)
        power = self._eval_power_3d(
            kpar,
            kperp,
            which=which,
            include_mean_amp=include_mean_amp,
            cross_shot_noise=cross_shot_noise,
        )
        w_perp = self._cached_transverse_window_sym(
            (int(di), int(dj)),
            np.sort(self.chi_ch),
            ch_weights,
            kperp,
            window_kwargs=kw,
        )
        measure = (kperp * dk_perp / (2.0 * np.pi))[:, None]
        return np.sum(measure * power * w_perp[:, None], axis=0)

    def _default_kpar_grids(self, chi_s, dchi_s, kpar_max=None, n_kpar_eval=256):
        """Build coarse P_1D evaluation grid and Nyquist-safe fine quadrature grid."""
        l_band = max(float(chi_s[-1] - chi_s[0]), float(np.sum(dchi_s)), 1.0)
        dchi_min = max(float(np.min(dchi_s)), 0.1)
        if kpar_max is None:
            kmax = max(4.0, min(16.0, 2.5 * np.pi / dchi_min))
        else:
            kmax = float(kpar_max)
            if not np.isfinite(kmax) or kmax <= 0.0:
                raise ValueError(f"kpar_max must be positive, got {kmax!r}")
        n_eval = max(32, int(n_kpar_eval))
        k_split = min(0.5, 0.25 * kmax)
        n_lin = n_eval // 2
        n_log = n_eval - n_lin
        k_lin = np.linspace(0.0, k_split, n_lin, endpoint=False)
        k_log = np.geomspace(k_split, kmax, n_log)
        kpar_eval = np.concatenate([k_lin, k_log])

        # Oversample pi / L_band by 4x so cos(k_par * Delta chi) has zero aliasing
        dk_quad = np.pi / (4.0 * l_band)
        n_quad = max(n_eval, int(np.ceil(kmax / dk_quad)) + 1)
        kpar_quad = np.linspace(0.0, kmax, n_quad)
        return kpar_eval, kpar_quad

    @staticmethod
    def _resolve_dchi_gal(dchi_gal, dchi_work, order=None):
        """Resolve ``dchi_gal`` specification into channel widths aligned with ``dchi_work``."""
        if isinstance(dchi_gal, str):
            if dchi_gal != "channel":
                raise ValueError(
                    "dchi_gal must be 'channel', None, a scalar, or an array; "
                    f"got {dchi_gal!r}"
                )
            return dchi_work
        if dchi_gal is None:
            return 0.0
        if np.ndim(dchi_gal) == 0:
            return float(dchi_gal)
        dchi_g_arr = np.asarray(dchi_gal, dtype=float).ravel()
        return dchi_g_arr[order] if order is not None else dchi_g_arr

    @staticmethod
    def _eval_radial_transfer(radial_transfer, kpar_quad):
        """Evaluate ``radial_transfer`` onto ``kpar_quad`` with strict validation."""
        if radial_transfer is None:
            return None
        if hasattr(radial_transfer, "cleaning_transfer"):
            tf_quad = np.asarray(
                radial_transfer.cleaning_transfer(kpar_quad, zero_dc=True),
                dtype=float,
            )
        elif callable(radial_transfer):
            tf_quad = np.asarray(radial_transfer(kpar_quad), dtype=float)
        else:
            raise TypeError(
                "radial_transfer must be a RadialTransferFunction or a callable "
                f"T_clean(kpar), got {type(radial_transfer).__name__}"
            )
        if tf_quad.shape != kpar_quad.shape:
            raise ValueError(
                f"radial_transfer returned shape {tf_quad.shape}, expected {kpar_quad.shape}"
            )
        if not np.all(np.isfinite(tf_quad)):
            raise ValueError("radial_transfer returned non-finite values on kpar_quad")
        return tf_quad

    def _model_geometry_context(
        self, clean_matrix, radial_transfer, dchi_gal, kpar_max, n_kpar_eval
    ):
        """Prepare cached channel geometry, pair-weight cubes, and k_par grids."""
        use_corr = self.stack_estimator == "correlation"
        chi_all = self.chi_ch
        dchi_all = self.dchi_ch
        sort_order = np.argsort(chi_all)
        chi_sorted = chi_all[sort_order]
        dchi_sorted = dchi_all[sort_order]
        if use_corr:
            order, edges, _centres, bin_which = comoving_bin_indices(
                chi_all, self.dchi_mpc
            )
            chi_work = chi_all[order]
            dchi_work = dchi_all[order]
            n_bin = int(edges.size - 1)
            m_clean = (
                None
                if clean_matrix is None
                else np.asarray(clean_matrix, dtype=float)[np.ix_(order, order)]
            )
        else:
            order = None
            chi_work = chi_all
            dchi_work = dchi_all
            bin_which = None
            n_bin = None
            m_clean = (
                None if clean_matrix is None else np.asarray(clean_matrix, dtype=float)
            )

        dchi_g_work = self._resolve_dchi_gal(dchi_gal, dchi_work, order=order)
        w_map, n_cube = self._pair_weight_cubes(sort_chi=use_corr)
        ch_weights = (w_map * n_cube).sum(axis=(0, 1))
        if not use_corr:
            ch_weights = ch_weights[sort_order]

        kpar_eval, kpar_quad = self._default_kpar_grids(
            chi_sorted,
            dchi_sorted,
            kpar_max=kpar_max,
            n_kpar_eval=n_kpar_eval,
        )
        tf_quad = self._eval_radial_transfer(radial_transfer, kpar_quad)
        return (
            use_corr,
            chi_sorted,
            chi_work,
            dchi_work,
            dchi_g_work,
            bin_which,
            n_bin,
            m_clean,
            w_map,
            n_cube,
            ch_weights,
            kpar_eval,
            kpar_quad,
            tf_quad,
        )

    def _compute_q0_global(
        self, w_map, n_cube, bin_which, n_bin, separable_weights, use_corr
    ):
        """Return scalar zero-lag normalisation ``Q_0`` for quadratic weighting."""
        if self.stack_weighting != "quadratic":
            return None
        pair_w0 = self._cached_pair_weight_matrix(
            w_map, n_cube, 0, 0, separable=separable_weights, sort_chi=use_corr
        )
        if bin_which is not None:
            s_mat = np.zeros((n_bin, pair_w0.shape[0]), dtype=float)
            s_mat[bin_which, np.arange(pair_w0.shape[0])] = 1.0
            return float(np.trace(s_mat @ pair_w0 @ s_mat.T))
        return float(np.trace(pair_w0))

    def _model_for_lags(
        self,
        lags,
        clean_matrix=_UNSET,
        radial_transfer=_UNSET,
        which="cross",
        include_mean_amp=True,
        cross_shot_noise=0.0,
        separable_weights=False,
        dchi_gal="channel",
        kpar_max=None,
        n_kpar_eval=256,
        **window_kwargs,
    ):
        """Compute exact channel-contracted model profiles for a list of ``(di, dj)`` lags."""
        cm, rt = self._resolve_cleaning(
            clean_matrix=clean_matrix, radial_transfer=radial_transfer
        )
        (
            use_corr,
            chi_sorted,
            chi_work,
            dchi_work,
            dchi_g_work,
            bin_which,
            n_bin,
            m_clean,
            w_map,
            n_cube,
            ch_weights,
            kpar_eval,
            kpar_quad,
            tf_quad,
        ) = self._model_geometry_context(cm, rt, dchi_gal, kpar_max, n_kpar_eval)

        tm = self._transverse_model
        edges_kp = tm.kperp_edges
        kperp = 0.5 * (edges_kp[:-1] + edges_kp[1:])
        dk_perp = np.diff(edges_kp)
        power_3d = self._eval_power_3d(
            kpar_eval,
            kperp,
            which=which,
            include_mean_amp=include_mean_amp,
            cross_shot_noise=cross_shot_noise,
        )
        measure = (kperp * dk_perp / (2.0 * np.pi))[:, None]
        q0_global = self._compute_q0_global(
            w_map, n_cube, bin_which, n_bin, separable_weights, use_corr
        )

        # Exploit 8-fold square symmetry for transverse window & channel covariance
        cov_cache = {}
        results = {}
        for di, dj in lags:
            sym_key = tuple(sorted((abs(int(di)), abs(int(dj)))))
            if sym_key not in cov_cache:
                w_perp = self._cached_transverse_window_sym(
                    sym_key,
                    chi_sorted,
                    ch_weights,
                    kperp,
                    window_kwargs=window_kwargs,
                )
                p1d_eval = np.sum(measure * power_3d * w_perp[:, None], axis=0)
                p1d_quad = CubicSpline(kpar_eval, p1d_eval)(kpar_quad)
                if tf_quad is not None:
                    p1d_quad = p1d_quad * tf_quad
                cov_cache[sym_key] = channel_cross_covariance(
                    chi_work,
                    dchi_work,
                    kpar_quad,
                    p1d_quad,
                    clean_matrix=m_clean,
                    dchi_gal=dchi_g_work,
                )
            pair_w = self._cached_pair_weight_matrix(
                w_map, n_cube, di, dj, separable=separable_weights, sort_chi=use_corr
            )
            profile, _denom = contract_channel_covariance(
                cov_cache[sym_key],
                pair_w,
                bin_which=bin_which,
                n_bin=n_bin,
                weighting=self.stack_weighting,
                symmetrize=self.symmetrize,
                q0=q0_global,
            )
            results[(int(di), int(dj))] = profile
        return results

    def model_3d_stack(
        self,
        clean_matrix=_UNSET,
        radial_transfer=_UNSET,
        which="cross",
        include_mean_amp=True,
        cross_shot_noise=0.0,
        separable_weights=False,
        dchi_gal="channel",
        kpar_max=None,
        n_kpar_eval=256,
        **window_kwargs,
    ):
        r"""Forward model of the full 3D stacked cubelet.

        Evaluates the exact channel-space covariance contraction matching
        :attr:`stack_estimator`, :attr:`stack_weighting`, :attr:`symmetrize`,
        :attr:`dchi_mpc`, map weights :attr:`w_HI`, galaxy/random selection,
        square-pixel window (:math:`|W_{\rm pix}|^2`), dish beam
        (:math:`W_{\rm beam}`), and either an optional linear cleaning matrix
        :math:`\mathbb{M}` (in the map's native channel order) or an empirical
        radial cleaning transfer function :math:`T_{\rm clean}(k_\parallel)`.

        Parameters
        ----------
        clean_matrix : array_like, optional
            Linear frequency-axis cleaning operator :math:`\mathbb{M}` of shape
            ``(n_ch, n_ch)`` in the map's native ``self.nu`` channel order.
            Defaults to :attr:`clean_matrix` when omitted. Mutually exclusive
            with ``radial_transfer``.
        radial_transfer : RadialTransferFunction or callable, optional
            Empirical radial foreground-cleaning transfer
            :math:`T_{\rm clean}(k_\parallel)` applied separably to
            :math:`P_{1D}(k_\parallel)` before the channel-covariance integral.
            Defaults to :attr:`radial_transfer` when omitted. When a
            :class:`~meer21cm.transfer.RadialTransferFunction` is passed, its
            :meth:`~meer21cm.transfer.RadialTransferFunction.cleaning_transfer`
            method is called with ``zero_dc=True`` (without :math:`T_{\rm geom}`,
            since channelisation is already integrated analytically). Mutually
            exclusive with ``clean_matrix``.
        which : {'cross', 'auto_1', 'auto_2'}, default 'cross'
            Model power spectrum passed to :meth:`power_kmu`.
        include_mean_amp : bool, default True
            Include ``mean_amp`` factors (e.g. :math:`\bar{T}_{\rm HI}`).
        cross_shot_noise : float or callable, default 0.0
            Optional cross shot noise added to :math:`P_{Lg}(k, \mu)`.
        separable_weights : bool, default False
            If True, approximate the per-lag pair-weight matrix by the outer
            product of sky-summed map and galaxy weights. ``False`` uses the
            exact 3D non-separable pair-weight matrix.
        dchi_gal : {'channel', None} or float or array_like, default 'channel'
            Radial window width on the galaxy leg.
        kpar_max : float, optional
            Upper limit of the :math:`k_\parallel` integral, in Mpc^-1.
        n_kpar_eval : int, default 256
            Number of coarse :math:`k_\parallel` nodes at which ``power_kmu``
            is evaluated before interpolating onto the fine quadrature grid.
        **window_kwargs
            Forwarded to :meth:`transverse_window`.

        Returns
        -------
        cubelet : ndarray
            Model 3D cubelet of shape
            ``(2 * n_nearby + 1, 2 * n_nearby + 1, n_los)`` matching
            :attr:`stack_3d`.
        """
        n_nearby = int(self.stack_angular_num_nearby_pix)
        lag_vals = np.arange(-n_nearby, n_nearby + 1, dtype=int)
        lags = [(int(di), int(dj)) for di in lag_vals for dj in lag_vals]
        profiles = self._model_for_lags(
            lags,
            clean_matrix=clean_matrix,
            radial_transfer=radial_transfer,
            which=which,
            include_mean_amp=include_mean_amp,
            cross_shot_noise=cross_shot_noise,
            separable_weights=separable_weights,
            dchi_gal=dchi_gal,
            kpar_max=kpar_max,
            n_kpar_eval=n_kpar_eval,
            **window_kwargs,
        )
        n_los = next(iter(profiles.values())).size
        side = 2 * n_nearby + 1
        cube = np.zeros((side, side, n_los), dtype=float)
        for di, dj in lags:
            cube[di + n_nearby, dj + n_nearby, :] = profiles[(di, dj)]
        return cube

    def model_1d_stack(
        self,
        aperture=_UNSET,
        radius=_UNSET,
        weights_2d=_UNSET,
        normalize=True,
        clean_matrix=_UNSET,
        radial_transfer=_UNSET,
        which="cross",
        include_mean_amp=True,
        cross_shot_noise=0.0,
        separable_weights=False,
        dchi_gal="channel",
        kpar_max=None,
        n_kpar_eval=256,
        **window_kwargs,
    ):
        r"""Forward model of a 1D aperture-projected stacked spectrum.

        Compiles and caches the exact sparse symmetric-key channel contraction
        operators in :attr:`stack_1d_operator_cache` (alongside cached pair
        weights, pixel windows, and real-space matter power) so repeated calls
        varying tracer bias, :math:`\Omega_{\rm HI}`, velocity dispersion, or
        beam width run in sub-millisecond to millisecond time while matching
        :meth:`model_3d_stack` projected with :meth:`project_1d` to machine
        precision.

        Parameters
        ----------
        aperture : {'central', 'tophat', 'gaussian'}, optional
            Preset 2D angular aperture when ``weights_2d`` is omitted. Defaults
            to :attr:`aperture`.
        radius : float, optional
            Aperture radius / Gaussian :math:`\sigma` in map pixels. Defaults
            to :attr:`aperture_radius` (for ``aperture='gaussian'`` with
            ``None``, uses the band-median ``sigma_beam_ch`` in pixel units
            when available, else ``1.0``).
        weights_2d : array_like, optional
            Custom 2D angular weight array overriding ``aperture``. Defaults to
            :attr:`aperture_weights` when neither ``aperture`` nor ``radius``
            is passed.
        normalize : bool, default True
            Normalise the 2D aperture weights to unit sum before contraction.
        clean_matrix, radial_transfer, which, include_mean_amp, cross_shot_noise, separable_weights, dchi_gal, kpar_max, n_kpar_eval, **window_kwargs
            Forwarded to the channel-space model (see :meth:`model_3d_stack`).

        Returns
        -------
        spectrum : ndarray
            Model 1D stacked spectrum of shape ``(n_los,)`` matching
            ``self.project_1d(self.stack_3d, ...)``.
        """
        cm, rt = self._resolve_cleaning(
            clean_matrix=clean_matrix, radial_transfer=radial_transfer
        )
        n_nearby = int(self.stack_angular_num_nearby_pix)
        ap, rad, w2d = self._resolve_aperture(
            n_nearby, aperture=aperture, radius=radius, weights_2d=weights_2d
        )
        kernel = aperture_weights_2d(
            n_nearby,
            aperture=ap,
            radius=rad,
            weights_2d=w2d,
            normalize=normalize,
        )
        (
            use_corr,
            chi_sorted,
            chi_work,
            dchi_work,
            dchi_g_work,
            bin_which,
            n_bin,
            m_clean,
            w_map,
            n_cube,
            ch_weights,
            kpar_eval,
            kpar_quad,
            tf_quad,
        ) = self._model_geometry_context(cm, rt, dchi_gal, kpar_max, n_kpar_eval)

        nb_eff = int(n_bin) if bin_which is not None else int(chi_work.size)
        n_los = 2 * nb_eff - 1
        active_idx = np.argwhere(kernel != 0.0)
        if active_idx.size == 0:
            return np.zeros(n_los, dtype=float)

        dchi_g_key = (
            ("scalar", float(dchi_g_work))
            if np.ndim(dchi_g_work) == 0
            else ("array", np.asarray(dchi_g_work, dtype=float).tobytes())
        )
        op_key = (
            kernel.tobytes(),
            bool(separable_weights),
            dchi_g_key,
            None if kpar_max is None else float(kpar_max),
            int(n_kpar_eval),
            None if tf_quad is None else tf_quad.tobytes(),
            None if m_clean is None else m_clean.tobytes(),
        )
        op_cache = self.stack_1d_operator_cache
        if op_key not in op_cache:
            active_lags = [
                (int(ix - n_nearby), int(iy - n_nearby)) for ix, iy in active_idx
            ]
            sym_keys = sorted(
                {tuple(sorted((abs(di), abs(dj)))) for di, dj in active_lags}
            )
            sym_to_idx = {sk: idx for idx, sk in enumerate(sym_keys)}
            sym_pair_weights = [[] for _ in sym_keys]
            for (di, dj), (ix, iy) in zip(active_lags, active_idx):
                sk = tuple(sorted((abs(di), abs(dj))))
                pair_w = self._cached_pair_weight_matrix(
                    w_map,
                    n_cube,
                    di,
                    dj,
                    separable=separable_weights,
                    sort_chi=use_corr,
                )
                sym_pair_weights[sym_to_idx[sk]].append((float(kernel[ix, iy]), pair_w))
            q0_global = self._compute_q0_global(
                w_map, n_cube, bin_which, n_bin, separable_weights, use_corr
            )
            m_op_sym = build_sym_lag_operators(
                chi_work,
                dchi_work,
                dchi_g_work,
                kpar_eval,
                kpar_quad,
                sym_pair_weights,
                tf_quad=tf_quad,
                clean_matrix=m_clean,
                bin_which=bin_which,
                n_bin=n_bin,
                lag_indices=None,
                weighting=self.stack_weighting,
                symmetrize=self.symmetrize,
                q0_global=q0_global,
            )
            op_cache[op_key] = (sym_keys, m_op_sym)

        sym_keys, m_op_sym = op_cache[op_key]
        tm = self._transverse_model
        edges_kp = tm.kperp_edges
        kperp = 0.5 * (edges_kp[:-1] + edges_kp[1:])
        dk_perp = np.diff(edges_kp)
        measure = kperp * dk_perp / (2.0 * np.pi)
        power_3d = self._eval_power_3d(
            kpar_eval,
            kperp,
            which=which,
            include_mean_amp=include_mean_amp,
            cross_shot_noise=cross_shot_noise,
        )
        w_perp_sym = np.array(
            [
                self._cached_transverse_window_sym(
                    sk,
                    chi_sorted,
                    ch_weights,
                    kperp,
                    window_kwargs=window_kwargs,
                )
                for sk in sym_keys
            ],
            dtype=float,
        )
        p1d_sym = (w_perp_sym * measure[None, :]) @ power_3d
        return np.einsum("sli,si->l", m_op_sym, p1d_sym)

    def compile_1d_model(
        self,
        *,
        max_lag_mpc=None,
        lag_indices=None,
        aperture=_UNSET,
        radius=_UNSET,
        weights_2d=_UNSET,
        normalize=True,
        clean_matrix=_UNSET,
        radial_transfer=_UNSET,
        which="cross",
        include_mean_amp=True,
        cross_shot_noise=0.0,
        separable_weights=False,
        dchi_gal="channel",
        kpar_max=None,
        n_kpar_eval=256,
        n_phi=64,
    ):
        """Compile a standalone, pickle-safe vectorized evaluator for 1D stacking inference.

        Convenience wrapper around :meth:`CompiledStackingModel.from_stacking`.
        Defaults ``aperture``, ``radius``, ``weights_2d``, ``clean_matrix``,
        and ``radial_transfer`` to the attributes stored on ``self``.

        Returns
        -------
        compiled : CompiledStackingModel
            Standalone fast evaluator returning spectra in native **Kelvin**,
            matching :meth:`model_1d_stack` to machine precision.
        """
        return CompiledStackingModel.from_stacking(
            self,
            max_lag_mpc=max_lag_mpc,
            lag_indices=lag_indices,
            aperture=aperture,
            radius=radius,
            weights_2d=weights_2d,
            normalize=normalize,
            clean_matrix=clean_matrix,
            radial_transfer=radial_transfer,
            which=which,
            include_mean_amp=include_mean_amp,
            cross_shot_noise=cross_shot_noise,
            separable_weights=separable_weights,
            dchi_gal=dchi_gal,
            kpar_max=kpar_max,
            n_kpar_eval=n_kpar_eval,
            n_phi=n_phi,
        )


class CompiledStackingModel:
    r"""Standalone, pickle-safe vectorized evaluator for 1D stacked spectra.

    Precomputes all survey-geometry, pair-weight, pixel-window, real-space
    matter power, foreground-transfer/cleaning, spline, and sparse
    channel-contraction arrays from a configured :class:`Stacking` worker.
    Evaluates :meth:`predict` and :meth:`predict_batch` in native **Kelvin**
    (identical to :meth:`Stacking.model_1d_stack`) with zero references to
    ``astropy`` or ``CAMB`` objects, making it directly pickleable for
    ``multiprocessing`` / ``MPI`` / ``nautilus`` / MCMC samplers.

    Supports varying ``omega_hi``, ``tracer_bias_1``, ``tracer_bias_2``,
    ``cross_coeff``, ``beam_scale``, ``sigma_v_1``, and ``sigma_v_2`` (all
    defaulting to the compiled fiducial values when omitted), across both
    ``beam_mode='continuous'`` and ``'discrete'``, ``which='cross'`` /
    ``'auto_1'`` / ``'auto_2'``, ``stack_weighting='conventional'`` /
    ``'quadratic'``, ``symmetrize=False`` / ``True``, ``radial_transfer`` /
    ``clean_matrix``, and optional ``max_lag_mpc`` / ``lag_indices`` slicing.
    """

    def __init__(
        self,
        *,
        s_parallel_mpc,
        lag_indices,
        kperp,
        measure,
        kpar_eval,
        pm_0,
        pm_2,
        pm_4,
        shot_noise_kpar,
        which,
        include_mean_amp,
        amp_fid,
        omega_hi_fid,
        omega_hi_power,
        tracer_bias_1,
        tracer_bias_2,
        cross_coeff,
        sigma_v_1,
        sigma_v_2,
        f_growth,
        kaiser_rsd,
        fog_profile,
        dv_to_dr,
        include_beam_window,
        beam_mode,
        beam_power,
        pixel_power,
        include_pixel_window,
        pix_resol,
        n_phi,
        sym_keys,
        nodes,
        node_weights,
        sigma_b_nodes_mpc,
        w_pix_sym,
        w_perp_fid_discrete,
        m_op_sym,
        aperture_kernel,
        n_kpar_eval,
        kpar_max,
        separable_weights,
        dchi_gal_spec,
    ):
        self.s_parallel_mpc = np.asarray(s_parallel_mpc, dtype=float)
        self.lag_indices = np.asarray(lag_indices, dtype=int)
        self.kperp = np.asarray(kperp, dtype=float)
        self.kperp_sq = self.kperp * self.kperp
        self.measure = np.asarray(measure, dtype=float).ravel()
        self.kpar_eval = np.asarray(kpar_eval, dtype=float)
        self.kpar_eval_sq = self.kpar_eval * self.kpar_eval
        self.pm_0 = np.asarray(pm_0, dtype=float)
        self.pm_2 = None if pm_2 is None else np.asarray(pm_2, dtype=float)
        self.pm_4 = None if pm_4 is None else np.asarray(pm_4, dtype=float)
        self.shot_noise_kpar = (
            None
            if shot_noise_kpar is None
            else np.asarray(shot_noise_kpar, dtype=float).ravel()
        )
        self.which = str(which).lower()
        self.include_mean_amp = bool(include_mean_amp)
        self.amp_fid = float(amp_fid)
        self.omega_hi_fid = float(omega_hi_fid)
        self.omega_hi = self.omega_hi_fid
        self.omega_hi_power = int(omega_hi_power)
        self.tracer_bias_1 = float(tracer_bias_1)
        self.tracer_bias_2 = None if tracer_bias_2 is None else float(tracer_bias_2)
        self.cross_coeff = float(cross_coeff)
        self.sigma_v_1 = float(sigma_v_1)
        self.sigma_v_2 = float(sigma_v_2)
        self.f_growth = float(f_growth)
        self.kaiser_rsd = bool(kaiser_rsd)
        self.fog_profile = str(fog_profile)
        self.dv_to_dr = float(dv_to_dr)
        self.include_beam_window = bool(include_beam_window)
        self.beam_mode = str(beam_mode)
        self.beam_power = float(beam_power)
        self.pixel_power = float(pixel_power)
        self.include_pixel_window = bool(include_pixel_window)
        self.pix_resol = float(pix_resol)
        self.n_phi = int(n_phi)
        self.sym_keys = tuple((int(a), int(b)) for a, b in sym_keys)
        self.nodes = np.asarray(nodes, dtype=float)
        self.node_weights = np.asarray(node_weights, dtype=float)
        self.sigma_b_nodes_mpc = np.asarray(sigma_b_nodes_mpc, dtype=float)
        self.w_pix_sym = np.asarray(w_pix_sym, dtype=float)
        self.w_pix_weighted = (
            self.w_pix_sym
            * self.node_weights[None, :, None]
            * self.measure[None, None, :]
        )
        self.w_perp_fid_discrete = (
            None
            if w_perp_fid_discrete is None
            else np.asarray(w_perp_fid_discrete, dtype=float)
        )
        self.m_op_sym = np.asarray(m_op_sym, dtype=float)
        self.aperture_kernel = np.asarray(aperture_kernel, dtype=float)
        self.n_kpar_eval = int(n_kpar_eval)
        self.kpar_max = None if kpar_max is None else float(kpar_max)
        self.separable_weights = bool(separable_weights)
        self.dchi_gal_spec = dchi_gal_spec

        self._beam_active = (
            self.include_beam_window
            and self.beam_power > 0.0
            and bool(np.any(self.sigma_b_nodes_mpc > 0.0))
        )
        if not self._beam_active:
            self._w_perp_const = np.einsum("sck->sk", self.w_pix_weighted)
        elif self.beam_mode == "discrete":
            self._w_perp_const = self.w_perp_fid_discrete
        else:
            self._w_perp_const = None

    @classmethod
    def from_stacking(
        cls,
        worker,
        *,
        max_lag_mpc=None,
        lag_indices=None,
        aperture=_UNSET,
        radius=_UNSET,
        weights_2d=_UNSET,
        normalize=True,
        clean_matrix=_UNSET,
        radial_transfer=_UNSET,
        which="cross",
        include_mean_amp=True,
        cross_shot_noise=0.0,
        separable_weights=False,
        dchi_gal="channel",
        kpar_max=None,
        n_kpar_eval=256,
        n_phi=64,
    ):
        r"""Compile a :class:`CompiledStackingModel` from a configured :class:`Stacking` worker.

        Parameters
        ----------
        worker : Stacking
            Configured :class:`Stacking` worker providing map geometry, weights,
            galaxy/random catalogues, beam, and fiducial cosmology.
        max_lag_mpc : float, optional
            Keep only lags satisfying ``|s_parallel_mpc| <= max_lag_mpc``.
            Mutually exclusive with ``lag_indices``. ``None`` keeps all lags.
        lag_indices : array_like of int, optional
            Explicit subset of integer lag indices into the full ``2*n_los-1``
            lag axis. Mutually exclusive with ``max_lag_mpc``.
        aperture, radius, weights_2d, normalize
            2D angular aperture specification; defaults to ``worker.aperture``,
            ``worker.aperture_radius``, and ``worker.aperture_weights``.
        clean_matrix, radial_transfer
            Foreground-cleaning operator or transfer function; defaults to
            ``worker.clean_matrix`` / ``worker.radial_transfer``.
        which : {'cross', 'auto_1', 'auto_2'}, default 'cross'
            Power spectrum component to model.
        include_mean_amp : bool, default True
            Multiply by ``mean_amp`` factors (scaling with ``omega_hi`` when
            ``mean_amp_i`` references an HI brightness temperature attribute).
        cross_shot_noise : float or callable, default 0.0
            Optional additive shot noise on ``P(k, mu)``.
        separable_weights : bool, default False
            Passed through to the pair-weight contraction.
        dchi_gal : {'channel', None} or float or array_like, default 'channel'
            Radial window width on the galaxy leg.
        kpar_max : float, optional
            Upper limit of the :math:`k_\parallel` integral, in Mpc^-1.
        n_kpar_eval : int, default 256
            Number of coarse :math:`k_\parallel` evaluation nodes.
        n_phi : int, default 64
            Number of azimuthal quadrature angles for the square-pixel window.

        Returns
        -------
        CompiledStackingModel
        """
        if worker.power_kmu_func is not None:
            raise ValueError(
                "CompiledStackingModel requires the analytic ModelPowerSpectrum "
                "(worker.power_kmu_func must be None)"
            )
        if max_lag_mpc is not None and lag_indices is not None:
            raise ValueError("Pass either max_lag_mpc or lag_indices, not both")
        which_s = str(which).lower()
        if which_s not in ("auto_1", "auto_2", "cross"):
            raise ValueError("which must be 'auto_1', 'auto_2', or 'cross'")
        if which_s in ("auto_2", "cross") and worker.tracer_bias_2 is None:
            raise ValueError(
                "tracer_bias_2 is not set, so the theoretical power spectrum for "
                "tracer_2 (and any cross-correlation involving tracer_2) cannot be "
                "computed."
            )

        cm, rt = worker._resolve_cleaning(
            clean_matrix=clean_matrix, radial_transfer=radial_transfer
        )
        n_nearby = int(worker.stack_angular_num_nearby_pix)
        ap, rad, w2d = worker._resolve_aperture(
            n_nearby, aperture=aperture, radius=radius, weights_2d=weights_2d
        )
        kernel = aperture_weights_2d(
            n_nearby,
            aperture=ap,
            radius=rad,
            weights_2d=w2d,
            normalize=normalize,
        )
        (
            use_corr,
            chi_sorted,
            chi_work,
            dchi_work,
            dchi_g_work,
            bin_which,
            n_bin,
            m_clean,
            w_map,
            n_cube,
            ch_weights,
            kpar_eval,
            kpar_quad,
            tf_quad,
        ) = worker._model_geometry_context(cm, rt, dchi_gal, kpar_max, n_kpar_eval)

        nb_eff = int(n_bin) if bin_which is not None else int(chi_work.size)
        n_los = 2 * nb_eff - 1
        dchi_step = float(worker.dchi_mpc) if use_corr else float(np.median(dchi_work))
        s_par_all = (np.arange(n_los, dtype=float) - (nb_eff - 1)) * dchi_step
        if lag_indices is not None:
            lag_idx_arr = np.asarray(lag_indices, dtype=int).ravel()
            if lag_idx_arr.size == 0 or np.any(
                (lag_idx_arr < 0) | (lag_idx_arr >= n_los)
            ):
                raise ValueError(
                    f"lag_indices must be non-empty indices in [0, {n_los - 1}]"
                )
        elif max_lag_mpc is not None:
            mlag = float(max_lag_mpc)
            if not np.isfinite(mlag) or mlag < 0.0:
                raise ValueError(
                    f"max_lag_mpc must be finite and >= 0, got {max_lag_mpc!r}"
                )
            lag_idx_arr = np.where(np.abs(s_par_all) <= mlag + 1e-9)[0]
        else:
            lag_idx_arr = np.arange(n_los, dtype=int)
        s_par_fit = s_par_all[lag_idx_arr]

        active_idx = np.argwhere(kernel != 0.0)
        if active_idx.size == 0:
            raise ValueError("Aperture kernel has no nonzero weights")
        active_lags = [
            (int(ix - n_nearby), int(iy - n_nearby)) for ix, iy in active_idx
        ]
        sym_keys = sorted({tuple(sorted((abs(di), abs(dj)))) for di, dj in active_lags})
        sym_to_idx = {sk: idx for idx, sk in enumerate(sym_keys)}

        tm = worker._transverse_model
        edges_kp = tm.kperp_edges
        kperp = 0.5 * (edges_kp[:-1] + edges_kp[1:])
        dk_perp = np.diff(edges_kp)
        measure = kperp * dk_perp / (2.0 * np.pi)

        k_mesh, mu_mesh, pk_mm_r = worker._cached_matter_power(kpar_eval, kperp)
        kaiser_rsd = bool(worker.kaiser_rsd)
        if kaiser_rsd:
            z1 = np.asarray(
                worker.fog_gaussian(
                    worker.deltaz_to_deltar(worker.sigma_z_1),
                    kmode=k_mesh,
                    mumode=mu_mesh,
                ),
                dtype=float,
            )
            z2 = np.asarray(
                worker.fog_gaussian(
                    worker.deltaz_to_deltar(worker.sigma_z_2),
                    kmode=k_mesh,
                    mumode=mu_mesh,
                ),
                dtype=float,
            )
            if which_s == "auto_1":
                pk_base = pk_mm_r * (z1 * z1)
            elif which_s == "auto_2":
                pk_base = pk_mm_r * (z2 * z2)
            else:
                pk_base = pk_mm_r * (z1 * z2)
            mu_sq = mu_mesh * mu_mesh
            pm_0 = pk_base
            pm_2 = pk_base * mu_sq
            pm_4 = pm_2 * mu_sq
        else:
            pm_0 = pk_mm_r.copy()
            pm_2 = None
            pm_4 = None

        if callable(cross_shot_noise):
            sn_arr = np.asarray(cross_shot_noise(kpar_eval), dtype=float).ravel()
            if sn_arr.shape != kpar_eval.shape:
                raise ValueError(
                    f"cross_shot_noise returned shape {sn_arr.shape}, expected {kpar_eval.shape}"
                )
            shot_noise_kpar = sn_arr if np.any(sn_arr != 0.0) else None
        elif float(cross_shot_noise) != 0.0:
            shot_noise_kpar = np.full(
                kpar_eval.size, float(cross_shot_noise), dtype=float
            )
        else:
            shot_noise_kpar = None

        # Mean amplitude & omega_hi scaling exponent
        omega_hi_fid = float(worker.omega_hi_z_mean)
        if not include_mean_amp:
            amp_fid = 1.0
            omega_hi_power = 0
        else:
            m1_hi = (
                isinstance(worker.mean_amp_1, str)
                and "hi_temp" in worker.mean_amp_1.lower()
                and omega_hi_fid != 0.0
            )
            m2_hi = (
                isinstance(worker.mean_amp_2, str)
                and "hi_temp" in worker.mean_amp_2.lower()
                and omega_hi_fid != 0.0
            )
            if which_s == "auto_1":
                amp_fid = float(worker.mean_amp_value(1) ** 2)
                omega_hi_power = 2 * int(m1_hi)
            elif which_s == "auto_2":
                amp_fid = float(worker.mean_amp_value(2) ** 2)
                omega_hi_power = 2 * int(m2_hi)
            else:
                amp_fid = float(worker.mean_amp_value(1) * worker.mean_amp_value(2))
                omega_hi_power = int(m1_hi) + int(m2_hi)

        # Transverse windows per symmetric lag
        nodes, node_weights = tm.chi_nodes(chi_grid=chi_sorted, weights=ch_weights)
        beam_info = tm._sorted_beam_mpc()
        if beam_info is not None:
            chi_for_beam, sigma_b_sorted = beam_info
            sigma_b_nodes = np.interp(nodes, chi_for_beam, sigma_b_sorted)
        else:
            sigma_b_nodes = np.zeros_like(nodes)

        n_sym = len(sym_keys)
        w_pix_sym = np.empty((n_sym, nodes.size, kperp.size), dtype=float)
        for s_i, (sdi, sdj) in enumerate(sym_keys):
            _n, _w, w_pix_nodes = tm.pixel_window_nodes(
                di=sdi,
                dj=sdj,
                chi_grid=chi_sorted,
                node_weights=ch_weights,
                n_phi=int(n_phi),
                kperp=kperp,
            )
            w_pix_sym[s_i] = w_pix_nodes

        if (
            worker.beam_mode == "discrete"
            and worker.include_beam_window
            and beam_info is not None
        ):
            w_perp_fid_discrete = np.empty((n_sym, kperp.size), dtype=float)
            for s_i, (sdi, sdj) in enumerate(sym_keys):
                w_perp_fid_discrete[s_i] = (
                    tm.transverse_window(
                        di=sdi,
                        dj=sdj,
                        chi_grid=chi_sorted,
                        node_weights=ch_weights,
                        n_phi=int(n_phi),
                        kperp=kperp,
                    )
                    * measure
                )
        else:
            w_perp_fid_discrete = None

        # Compile sparse channel-contraction operator on lag_idx_arr
        sym_pair_weights = [[] for _ in sym_keys]
        for (di, dj), (ix, iy) in zip(active_lags, active_idx):
            sk = tuple(sorted((abs(di), abs(dj))))
            pair_w = worker._cached_pair_weight_matrix(
                w_map,
                n_cube,
                di,
                dj,
                separable=separable_weights,
                sort_chi=use_corr,
            )
            sym_pair_weights[sym_to_idx[sk]].append((float(kernel[ix, iy]), pair_w))
        q0_global = worker._compute_q0_global(
            w_map, n_cube, bin_which, n_bin, separable_weights, use_corr
        )
        m_op_sym = build_sym_lag_operators(
            chi_work,
            dchi_work,
            dchi_g_work,
            kpar_eval,
            kpar_quad,
            sym_pair_weights,
            tf_quad=tf_quad,
            clean_matrix=m_clean,
            bin_which=bin_which,
            n_bin=n_bin,
            lag_indices=lag_idx_arr,
            weighting=worker.stack_weighting,
            symmetrize=worker.symmetrize,
            q0_global=q0_global,
        )

        if isinstance(dchi_gal, str) or dchi_gal is None or np.ndim(dchi_gal) == 0:
            dchi_gal_spec = dchi_gal
        else:
            dchi_gal_spec = np.asarray(dchi_gal, dtype=float).copy()

        return cls(
            s_parallel_mpc=s_par_fit,
            lag_indices=lag_idx_arr,
            kperp=kperp,
            measure=measure,
            kpar_eval=kpar_eval,
            pm_0=pm_0,
            pm_2=pm_2,
            pm_4=pm_4,
            shot_noise_kpar=shot_noise_kpar,
            which=which_s,
            include_mean_amp=include_mean_amp,
            amp_fid=amp_fid,
            omega_hi_fid=omega_hi_fid,
            omega_hi_power=omega_hi_power,
            tracer_bias_1=float(worker.tracer_bias_1),
            tracer_bias_2=(
                None if worker.tracer_bias_2 is None else float(worker.tracer_bias_2)
            ),
            cross_coeff=float(worker.cross_coeff),
            sigma_v_1=float(worker.sigma_v_1),
            sigma_v_2=float(worker.sigma_v_2),
            f_growth=float(worker.f_growth_true),
            kaiser_rsd=kaiser_rsd,
            fog_profile=str(worker.fog_profile),
            dv_to_dr=float(worker.deltav_to_deltar(1.0)),
            include_beam_window=bool(worker.include_beam_window),
            beam_mode=str(worker.beam_mode),
            beam_power=1.0,
            pixel_power=float(worker.pixel_power),
            include_pixel_window=bool(worker.include_pixel_window),
            pix_resol=float(worker.pix_resol),
            n_phi=int(n_phi),
            sym_keys=sym_keys,
            nodes=nodes,
            node_weights=node_weights,
            sigma_b_nodes_mpc=sigma_b_nodes,
            w_pix_sym=w_pix_sym,
            w_perp_fid_discrete=w_perp_fid_discrete,
            m_op_sym=m_op_sym,
            aperture_kernel=kernel,
            n_kpar_eval=int(n_kpar_eval),
            kpar_max=kpar_max,
            separable_weights=bool(separable_weights),
            dchi_gal_spec=dchi_gal_spec,
        )

    def _amp_scale(self, omega_hi):
        if self.omega_hi_power == 0:
            return np.full_like(omega_hi, self.amp_fid, dtype=float)
        ratio = omega_hi / self.omega_hi_fid
        if self.omega_hi_power == 1:
            return self.amp_fid * ratio
        return self.amp_fid * (ratio * ratio)

    def _fog_1d(self, sigma_v):
        sr2 = (self.dv_to_dr * sigma_v) ** 2
        if np.ndim(sr2) == 0:
            arg = sr2 * self.kpar_eval_sq
        else:
            arg = sr2[:, None] * self.kpar_eval_sq[None, :]
        if self.fog_profile == "lorentz":
            return 1.0 / np.sqrt(1.0 + arg)
        return np.exp(-0.5 * arg)

    def _kaiser_coeffs(self, b1, b2, r_c):
        if self.which == "auto_1":
            c0 = b1 * b1
            c2 = (2.0 * self.f_growth) * b1 if self.kaiser_rsd else 0.0 * b1
            c4 = np.full_like(
                b1, self.f_growth**2 if self.kaiser_rsd else 0.0, dtype=float
            )
        elif self.which == "auto_2":
            c0 = b2 * b2
            c2 = (2.0 * self.f_growth) * b2 if self.kaiser_rsd else 0.0 * b2
            c4 = np.full_like(
                b2, self.f_growth**2 if self.kaiser_rsd else 0.0, dtype=float
            )
        else:
            c0 = b1 * b2 * r_c
            c2 = self.f_growth * (b1 + b2) if self.kaiser_rsd else 0.0 * b1
            c4 = np.full_like(
                b1, self.f_growth**2 if self.kaiser_rsd else 0.0, dtype=float
            )
        return c0, c2, c4

    def _w_perp_scalar(self, beam_scale):
        bs = float(beam_scale)
        if not np.isfinite(bs) or bs < 0.0:
            raise ValueError(f"beam_scale must be finite and >= 0, got {beam_scale!r}")
        if not self._beam_active:
            return self._w_perp_const
        if self.beam_mode == "continuous":
            sb2 = (self.sigma_b_nodes_mpc * bs) ** 2
            beam_fac = np.exp(
                -0.5 * self.beam_power * sb2[:, None] * self.kperp_sq[None, :]
            )
            return np.einsum("sck,ck->sk", self.w_pix_weighted, beam_fac)
        if bs == 1.0 and self._w_perp_const is not None:
            return self._w_perp_const
        theta_pix = np.deg2rad(self.pix_resol)
        eff_pix_pow = self.pixel_power if self.include_pixel_window else 0.0
        n_sym = len(self.sym_keys)
        out = np.zeros((n_sym, self.kperp.size), dtype=float)
        for s_i, (sdi, sdj) in enumerate(self.sym_keys):
            acc = np.zeros_like(self.kperp)
            for node, wt, sb in zip(
                self.nodes, self.node_weights, self.sigma_b_nodes_mpc
            ):
                acc += float(wt) * discrete_beam_window(
                    self.kperp,
                    theta_pix * float(node),
                    float(sb) * bs,
                    di=sdi,
                    dj=sdj,
                    n_phi=self.n_phi,
                    pixel_power=eff_pix_pow,
                    beam_power=self.beam_power,
                )
            out[s_i] = acc * self.measure
        return out

    def predict(
        self,
        *,
        omega_hi=None,
        tracer_bias_1=None,
        tracer_bias_2=None,
        cross_coeff=None,
        beam_scale=1.0,
        sigma_v_1=None,
        sigma_v_2=None,
    ):
        """Evaluate the 1D stacked spectrum in Kelvin for a single parameter point.

        Omitted parameters default to the compiled fiducial values.

        Returns
        -------
        spectrum : ndarray
            1D stacked spectrum of shape ``(len(lag_indices),)`` in Kelvin.
        """
        om = self.omega_hi_fid if omega_hi is None else float(omega_hi)
        b1 = self.tracer_bias_1 if tracer_bias_1 is None else float(tracer_bias_1)
        b2_default = 0.0 if self.tracer_bias_2 is None else self.tracer_bias_2
        b2 = b2_default if tracer_bias_2 is None else float(tracer_bias_2)
        rc = self.cross_coeff if cross_coeff is None else float(cross_coeff)
        sv1 = self.sigma_v_1 if sigma_v_1 is None else float(sigma_v_1)
        sv2 = self.sigma_v_2 if sigma_v_2 is None else float(sigma_v_2)

        w_perp = self._w_perp_scalar(beam_scale)
        amp = float(self._amp_scale(np.asarray(om, dtype=float)))
        c0, c2, c4 = self._kaiser_coeffs(
            np.asarray(b1, dtype=float),
            np.asarray(b2, dtype=float),
            np.asarray(rc, dtype=float),
        )
        if self.kaiser_rsd:
            if self.which == "auto_1":
                fog = self._fog_1d(sv1) ** 2
            elif self.which == "auto_2":
                fog = self._fog_1d(sv2) ** 2
            else:
                fog = self._fog_1d(sv1) * self._fog_1d(sv2)
            p1d = (
                float(c0) * (w_perp @ self.pm_0)
                + float(c2) * (w_perp @ self.pm_2)
                + float(c4) * (w_perp @ self.pm_4)
            ) * (amp * fog)[None, :]
        else:
            p1d = (amp * float(c0)) * (w_perp @ self.pm_0)
        if self.shot_noise_kpar is not None:
            p1d = p1d + w_perp.sum(axis=-1)[:, None] * self.shot_noise_kpar[None, :]
        return np.einsum("sli,si->l", self.m_op_sym, p1d)

    def predict_batch(
        self,
        *,
        omega_hi=None,
        tracer_bias_1=None,
        tracer_bias_2=None,
        cross_coeff=None,
        beam_scale=None,
        sigma_v_1=None,
        sigma_v_2=None,
    ):
        """Vectorized evaluation for a batch of parameter points, returning Kelvin.

        Each parameter may be ``None`` (compiled fiducial), a scalar float, or
        a 1D array of common length ``N``.

        Returns
        -------
        spectra : ndarray
            Array of shape ``(N, len(lag_indices))`` in Kelvin.
        """
        b2_default = 0.0 if self.tracer_bias_2 is None else self.tracer_bias_2
        raw = {
            "omega_hi": self.omega_hi_fid if omega_hi is None else omega_hi,
            "tracer_bias_1": (
                self.tracer_bias_1 if tracer_bias_1 is None else tracer_bias_1
            ),
            "tracer_bias_2": b2_default if tracer_bias_2 is None else tracer_bias_2,
            "cross_coeff": self.cross_coeff if cross_coeff is None else cross_coeff,
            "beam_scale": 1.0 if beam_scale is None else beam_scale,
            "sigma_v_1": self.sigma_v_1 if sigma_v_1 is None else sigma_v_1,
            "sigma_v_2": self.sigma_v_2 if sigma_v_2 is None else sigma_v_2,
        }
        batch_n = None
        arrs = {}
        for name, val in raw.items():
            a = np.asarray(val, dtype=float)
            if a.ndim > 1:
                raise ValueError(
                    f"{name} must be a scalar or 1D array, got shape {a.shape}"
                )
            if a.ndim == 1:
                if batch_n is None:
                    batch_n = int(a.size)
                elif a.size != batch_n:
                    raise ValueError(
                        f"{name} length ({a.size}) does not match batch size ({batch_n})"
                    )
            arrs[name] = a
        if batch_n is None:
            batch_n = 1
        if batch_n == 0:
            return np.zeros((0, self.lag_indices.size), dtype=float)

        bcast = {
            name: np.broadcast_to(a, (batch_n,)).astype(float, copy=False)
            for name, a in arrs.items()
        }
        bs_arr = bcast["beam_scale"]
        if not np.all(np.isfinite(bs_arr)) or np.any(bs_arr < 0.0):
            raise ValueError("beam_scale values must be finite and >= 0")

        amp = self._amp_scale(bcast["omega_hi"])
        c0, c2, c4 = self._kaiser_coeffs(
            bcast["tracer_bias_1"], bcast["tracer_bias_2"], bcast["cross_coeff"]
        )
        if self.kaiser_rsd:
            if self.which == "auto_1":
                fog = self._fog_1d(bcast["sigma_v_1"]) ** 2
            elif self.which == "auto_2":
                fog = self._fog_1d(bcast["sigma_v_2"]) ** 2
            else:
                fog = self._fog_1d(bcast["sigma_v_1"]) * self._fog_1d(
                    bcast["sigma_v_2"]
                )
            scale = amp[:, None] * fog
        else:
            scale = amp[:, None]

        beam_uniform = (not self._beam_active) or bool(np.all(bs_arr == bs_arr[0]))
        n_sym = len(self.sym_keys)
        n_eval = self.kpar_eval.size
        if beam_uniform:
            w_perp = self._w_perp_scalar(float(bs_arr[0]))
            p0 = w_perp @ self.pm_0
            if self.kaiser_rsd:
                p2 = w_perp @ self.pm_2
                p4 = w_perp @ self.pm_4
                p1d = (
                    c0[:, None, None] * p0[None, :, :]
                    + c2[:, None, None] * p2[None, :, :]
                    + c4[:, None, None] * p4[None, :, :]
                ) * scale[:, None, :]
            else:
                p1d = (c0 * amp)[:, None, None] * p0[None, :, :]
            if self.shot_noise_kpar is not None:
                sn_term = w_perp.sum(axis=-1)[:, None] * self.shot_noise_kpar[None, :]
                p1d = p1d + sn_term[None, :, :]
        else:
            if self.beam_mode == "continuous":
                sb2 = (bs_arr[:, None] * self.sigma_b_nodes_mpc[None, :]) ** 2
                beam_fac = np.exp(
                    -0.5
                    * self.beam_power
                    * sb2[:, :, None]
                    * self.kperp_sq[None, None, :]
                )
                w_perp = np.einsum("sck,nck->nsk", self.w_pix_weighted, beam_fac)
            else:
                w_perp = np.empty((batch_n, n_sym, self.kperp.size), dtype=float)
                uniq_vals, inv_idx = np.unique(bs_arr, return_inverse=True)
                uniq_w = np.array(
                    [self._w_perp_scalar(float(v)) for v in uniq_vals],
                    dtype=float,
                )
                w_perp[...] = uniq_w[inv_idx]
            w_flat = w_perp.reshape(-1, self.kperp.size)
            p0 = (w_flat @ self.pm_0).reshape(batch_n, n_sym, n_eval)
            if self.kaiser_rsd:
                p2 = (w_flat @ self.pm_2).reshape(batch_n, n_sym, n_eval)
                p4 = (w_flat @ self.pm_4).reshape(batch_n, n_sym, n_eval)
                p1d = (
                    c0[:, None, None] * p0
                    + c2[:, None, None] * p2
                    + c4[:, None, None] * p4
                ) * scale[:, None, :]
            else:
                p1d = (c0 * amp)[:, None, None] * p0
            if self.shot_noise_kpar is not None:
                p1d = (
                    p1d
                    + w_perp.sum(axis=-1)[:, :, None]
                    * self.shot_noise_kpar[None, None, :]
                )
        return np.einsum("sli,nsi->nl", self.m_op_sym, p1d)

    def to_dict(self):
        """Serialize all compiled arrays and metadata to a plain Python dict."""
        return {
            "s_parallel_mpc": self.s_parallel_mpc.copy(),
            "lag_indices": self.lag_indices.copy(),
            "kperp": self.kperp.copy(),
            "measure": self.measure.copy(),
            "kpar_eval": self.kpar_eval.copy(),
            "pm_0": self.pm_0.copy(),
            "pm_2": None if self.pm_2 is None else self.pm_2.copy(),
            "pm_4": None if self.pm_4 is None else self.pm_4.copy(),
            "shot_noise_kpar": (
                None if self.shot_noise_kpar is None else self.shot_noise_kpar.copy()
            ),
            "which": self.which,
            "include_mean_amp": self.include_mean_amp,
            "amp_fid": self.amp_fid,
            "omega_hi_fid": self.omega_hi_fid,
            "omega_hi_power": self.omega_hi_power,
            "tracer_bias_1": self.tracer_bias_1,
            "tracer_bias_2": self.tracer_bias_2,
            "cross_coeff": self.cross_coeff,
            "sigma_v_1": self.sigma_v_1,
            "sigma_v_2": self.sigma_v_2,
            "f_growth": self.f_growth,
            "kaiser_rsd": self.kaiser_rsd,
            "fog_profile": self.fog_profile,
            "dv_to_dr": self.dv_to_dr,
            "include_beam_window": self.include_beam_window,
            "beam_mode": self.beam_mode,
            "beam_power": self.beam_power,
            "pixel_power": self.pixel_power,
            "include_pixel_window": self.include_pixel_window,
            "pix_resol": self.pix_resol,
            "n_phi": self.n_phi,
            "sym_keys": self.sym_keys,
            "nodes": self.nodes.copy(),
            "node_weights": self.node_weights.copy(),
            "sigma_b_nodes_mpc": self.sigma_b_nodes_mpc.copy(),
            "w_pix_sym": self.w_pix_sym.copy(),
            "w_perp_fid_discrete": (
                None
                if self.w_perp_fid_discrete is None
                else self.w_perp_fid_discrete.copy()
            ),
            "m_op_sym": self.m_op_sym.copy(),
            "aperture_kernel": self.aperture_kernel.copy(),
            "n_kpar_eval": self.n_kpar_eval,
            "kpar_max": self.kpar_max,
            "separable_weights": self.separable_weights,
            "dchi_gal_spec": (
                self.dchi_gal_spec.copy()
                if isinstance(self.dchi_gal_spec, np.ndarray)
                else self.dchi_gal_spec
            ),
        }

    @classmethod
    def from_dict(cls, payload):
        """Reconstruct a :class:`CompiledStackingModel` from :meth:`to_dict`."""
        return cls(**payload)

    def verify_against_stacking(
        self,
        worker,
        *,
        test_points=None,
        clean_matrix=_UNSET,
        radial_transfer=_UNSET,
        rtol=1e-11,
        atol=1e-15,
    ):
        """Verify compiled predictions against ``worker.model_1d_stack`` at several points.

        Temporarily perturbs ``worker`` parameters (restoring all state in a
        ``finally`` block) and checks that :meth:`predict` agrees with
        ``worker.model_1d_stack(...)[self.lag_indices]`` within ``rtol`` / ``atol``.

        Parameters
        ----------
        worker : Stacking
            The :class:`Stacking` instance this model was compiled from.
        test_points : sequence of dict, optional
            List of keyword dicts passed to :meth:`predict`. Defaults to the
            fiducial point plus perturbations of ``omega_hi``, ``tracer_bias_1``,
            ``sigma_v_1``, and ``beam_scale``.
        clean_matrix, radial_transfer : optional
            Passed to ``worker.model_1d_stack`` if the compiled model used
            per-call overrides rather than ``worker``'s stored attributes.
        rtol : float, default 1e-11
            Maximum allowed relative discrepancy (normalised by peak magnitude).
        atol : float, default 1e-15
            Absolute tolerance floor for near-zero spectra.

        Returns
        -------
        max_rel_err : float
            Maximum relative discrepancy observed across ``test_points``.
        """
        if test_points is None:
            pts = [
                {},
                {
                    "omega_hi": self.omega_hi_fid * 1.35,
                    "tracer_bias_1": self.tracer_bias_1 * 1.25,
                    "sigma_v_1": self.sigma_v_1 + 120.0,
                    "beam_scale": 1.15 if self._beam_active else 1.0,
                },
            ]
            if self.tracer_bias_2 is not None:
                pts.append(
                    {
                        "omega_hi": self.omega_hi_fid * 0.7,
                        "tracer_bias_2": self.tracer_bias_2 * 0.85,
                        "cross_coeff": max(0.2, self.cross_coeff * 0.8),
                        "sigma_v_2": self.sigma_v_2 + 80.0,
                        "beam_scale": 0.9 if self._beam_active else 1.0,
                    }
                )
            test_points = pts

        saved = (
            np.array(worker.omega_hi, copy=True)
            if isinstance(worker.omega_hi, np.ndarray)
            else worker.omega_hi,
            worker.tracer_bias_1,
            worker.tracer_bias_2,
            worker.cross_coeff,
            worker.sigma_v_1,
            worker.sigma_v_2,
            None
            if worker.sigma_beam_ch is None
            else np.array(worker.sigma_beam_ch, copy=True),
        )
        base_beam = saved[6]
        sn_arg = (
            0.0 if self.shot_noise_kpar is None else (lambda _k: self.shot_noise_kpar)
        )
        max_rel_err = 0.0
        try:
            for pt in test_points:
                pred = self.predict(**pt)
                worker.omega_hi = pt.get("omega_hi", self.omega_hi_fid)
                worker.tracer_bias_1 = pt.get("tracer_bias_1", self.tracer_bias_1)
                if "tracer_bias_2" in pt or self.tracer_bias_2 is not None:
                    worker.tracer_bias_2 = pt.get("tracer_bias_2", self.tracer_bias_2)
                worker.cross_coeff = pt.get("cross_coeff", self.cross_coeff)
                worker.sigma_v_1 = pt.get("sigma_v_1", self.sigma_v_1)
                worker.sigma_v_2 = pt.get("sigma_v_2", self.sigma_v_2)
                if base_beam is not None:
                    worker.sigma_beam_ch = base_beam * float(pt.get("beam_scale", 1.0))
                ref = worker.model_1d_stack(
                    weights_2d=self.aperture_kernel,
                    normalize=False,
                    clean_matrix=clean_matrix,
                    radial_transfer=radial_transfer,
                    which=self.which,
                    include_mean_amp=self.include_mean_amp,
                    cross_shot_noise=sn_arg,
                    separable_weights=self.separable_weights,
                    dchi_gal=self.dchi_gal_spec,
                    kpar_max=self.kpar_max,
                    n_kpar_eval=self.n_kpar_eval,
                    n_phi=self.n_phi,
                )[self.lag_indices]
                diff = float(np.max(np.abs(pred - ref)))
                scale = max(float(np.max(np.abs(ref))), atol)
                rel = diff / scale
                max_rel_err = max(max_rel_err, rel)
                if diff > atol + rtol * scale:
                    raise AssertionError(
                        f"CompiledStackingModel mismatch at {pt!r}: "
                        f"max abs diff {diff:.3e}, rel {rel:.3e} > {rtol:.3e}"
                    )
        finally:
            (
                worker.omega_hi,
                worker.tracer_bias_1,
                worker.tracer_bias_2,
                worker.cross_coeff,
                worker.sigma_v_1,
                worker.sigma_v_2,
                orig_beam,
            ) = saved
            worker.sigma_beam_ch = orig_beam
        return max_rel_err
