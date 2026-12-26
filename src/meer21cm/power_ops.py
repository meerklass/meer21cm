"""
Pure helper functions for power spectrum estimation and modelling.

Used by :mod:`meer21cm.estimator`, :mod:`meer21cm.model`, and
:mod:`meer21cm.power`. Kept free of survey I/O and cosmology state.
"""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix

from .util import real_dtype_from_array


def get_renormed_field(
    real_field,
    weights=None,
    mean_center=False,
    unitless=False,
    field_mean=None,
):
    """
    Mean center the field and renormalise it by dividing the mean.

    Parameters
    ----------
    real_field: np.ndarray
        The real-space field.
    weights: np.ndarray, default None
        The weights of the field.
    mean_center: bool, default False
        Whether to mean center the field.
    unitless: bool, default False
        Whether to make the field unitless.
    field_mean: float, default None
        If given, use this mean instead of the weighted mean of ``real_field``.
        Ignored when both ``mean_center`` and ``unitless`` are False.

    Returns
    -------
    field: np.ndarray
        The renormalized field.
    """
    field = np.asarray(real_field)
    real_dtype = real_dtype_from_array(field)
    field = field.astype(real_dtype, copy=True)
    if weights is None:
        weights = np.ones_like(field, dtype=real_dtype)
    weights = np.asarray(weights, dtype=real_dtype)
    if mean_center or unitless:
        if field_mean is None:
            field_mean = np.sum(weights * field) / np.sum(weights)
        else:
            field_mean = np.asarray(field_mean, dtype=real_dtype)
    else:
        return real_field
    if mean_center:
        field -= field_mean
    if unitless:
        field /= field_mean
    return field


def get_fourier_density(
    real_field,
    weights=None,
    mean_center=False,
    unitless=False,
    norm="forward",
    field_mean=None,
):
    """
    Perform Fourier transform of a density field in real space. Note that
    this is deliberately written in a way that is not dimension specific.
    It can be used to calculate power spectrum of arbitrary dimension.

    Note that, the field is multiplied by the weights
    and then Fourier-transformed, and is **not weight normalised**.

    Parameters
    ----------
    real_field: np.ndarray
        The real-space field.
    weights: np.ndarray, default None
        The weights of the field.
    mean_center: bool, default False
        Whether to mean center the field.
    unitless: bool, default False
        Whether to make the field unitless.
    norm: str, default "forward"
        The normalization of the Fourier transform. Naming is the same as np.fft.
    field_mean: float, default None
        If given, forwarded to :func:`get_renormed_field` so the mean used
        for centering / unitless conversion is not recomputed from the field.

    Returns
    -------
    fourier_field: np.ndarray
        The Fourier transform of the field.
    """
    field = get_renormed_field(
        real_field,
        weights=weights,
        mean_center=mean_center,
        unitless=unitless,
        field_mean=field_mean,
    )
    if weights is None:
        weights = np.ones_like(field, dtype=real_dtype_from_array(field))
    weights = np.asarray(weights, dtype=real_dtype_from_array(field))
    fourier_field = np.fft.rfftn(field * weights, norm=norm)
    return fourier_field


def get_x_vector(box_ndim, box_resol):
    """
    Get the position vector along each direction for a given box.

    Parameters
    ----------
    box_ndim: int
        The number of dimensions of the box.
    box_resol: float
        The resolution of the box.

    Returns
    -------
    xvecarr: tuple
        The position vector along each direction.
    """
    xvecarr = tuple(
        box_resol[i] * (np.arange(box_ndim[i]) + 0.5) for i in range(len(box_ndim))
    )
    return xvecarr


def get_k_vector(box_ndim, box_resol):
    """
    Get the wavenumber vector along each direction
    for a given box.

    Parameters
    ----------
    box_ndim: int
        The number of dimensions of the box.
    box_resol: float
        The resolution of the box.

    Returns
    -------
    kvecarr: tuple
        The wavenumber vector along each direction.
    """
    kvecarr = [
        2
        * np.pi
        * np.fft.fftfreq(
            box_ndim[i],
            d=box_resol[i],
        )
        for i in range(len(box_ndim))
    ]
    kvecarr[-1] = np.abs(kvecarr[-1][: box_ndim[-1] // 2 + 1])
    return kvecarr


def get_vec_mode(vecarr):
    """
    Calculate the mode of the n-dimensional vectors on the grids

    Parameters
    ----------
    vecarr: tuple
        The vectors.

    Returns
    -------
    mode: np.ndarray
        The mode of the vectors.
    """
    result = np.sqrt(
        np.sum(
            (np.meshgrid(*([(vec) ** 2 for vec in vecarr]), indexing="ij")),
            0,
        )
    )
    return result


def fkp_count_field(data_counts, random_counts):
    """
    Count field :math:`F = D - \\alpha R` with :math:`\\alpha = \\sum D / \\sum R`.

    :math:`D` and :math:`R` are painted catalogue counts. For unit weights,
    :math:`\\alpha` is the ratio of the two painted totals.

    Parameters
    ----------
    data_counts : array
        Painted data counts :math:`D`.
    random_counts : array
        Painted random counts :math:`R`, same shape as ``data_counts``.

    Returns
    -------
    field : ndarray
        :math:`F = D - \\alpha R`.
    alpha : float
        :math:`\\sum D / \\sum R`.

    Raises
    ------
    ValueError
        If ``random_counts`` sums to zero.
    """
    data_counts = np.asarray(data_counts, dtype=float)
    random_counts = np.asarray(random_counts, dtype=float)
    random_sum = float(random_counts.sum())
    if random_sum == 0.0:
        raise ValueError("random counts sum to zero")
    alpha = float(data_counts.sum()) / random_sum
    return data_counts - alpha * random_counts, alpha


def get_shot_noise_counts(
    data_counts,
    box_len,
    weights_grid=None,
    weights_field=None,
    random_counts=None,
    alpha=0.0,
    unitless=False,
    data_counts_sq=None,
    random_counts_sq=None,
):
    """
    Poisson shot-noise amplitude of a painted count field.

    .. math::

        P_{\\rm shot}
        = \\frac{V}{N}
        \\frac{\\sum_c g_c^2 (D^{(2)}_c + \\alpha^2 R^{(2)}_c)}{\\sum_c W_c^2}
        \\left(\\frac{\\bar\\mu_g^2}{m^2}\\right)^{u}

    with :math:`W = g w_f`, :math:`m = \\sum g D / \\sum g`,
    :math:`\\bar\\mu_g = \\sum W / \\sum g`, and :math:`u = 1` when
    ``unitless`` is true. :math:`u = 0` leaves the amplitude matched to a
    field that is not divided by its mean, including :math:`F = D - \\alpha R`
    with :math:`w_f = \\alpha R`. The mass-assignment factor
    :math:`C_{\\rm MAS}(\\mathbf{k})` is not included.

    :math:`D^{(2)}` and :math:`R^{(2)}` are the paint of the squared
    per-object weights, the Poisson variance of a field of weighted objects.
    They default to :math:`D` and :math:`R`, which is exact for unit weights
    only.

    Parameters
    ----------
    data_counts : array
        Painted data counts :math:`D`.
    box_len : array
        Comoving box lengths. Their product is :math:`V`.
    weights_grid : array, optional
        Grid weight :math:`g`. ``None`` is 1.
    weights_field : array, optional
        Field weight :math:`w_f`. ``None`` is 1.
    random_counts : array, optional
        Painted random counts :math:`R`. ``None`` contributes 0.
    alpha : float, default 0
        :math:`\\alpha = \\sum D / \\sum R`.
    unitless : bool, default False
        True applies the factor from dividing the counts by their mean.
    data_counts_sq : array, optional
        Paint of the squared data weights :math:`D^{(2)}`. ``None`` uses
        ``data_counts``.
    random_counts_sq : array, optional
        Paint of the squared random weights :math:`R^{(2)}`. ``None`` uses
        ``random_counts``.

    Returns
    -------
    amplitude : float
        The scalar :math:`P_{\\rm shot}` before :math:`C_{\\rm MAS}(\\mathbf{k})`.
    """
    data_counts = np.asarray(data_counts)
    real_dtype = real_dtype_from_array(data_counts)
    data_counts = data_counts.astype(real_dtype, copy=False)
    if weights_grid is None:
        weights_grid = np.ones(data_counts.shape, dtype=real_dtype)
    if weights_field is None:
        weights_field = np.ones(data_counts.shape, dtype=real_dtype)
    weights_grid = np.asarray(weights_grid, dtype=real_dtype)
    weights_field = np.asarray(weights_field, dtype=real_dtype)
    if random_counts is None:
        random_counts = np.zeros((), dtype=real_dtype)
    else:
        random_counts = np.asarray(random_counts, dtype=real_dtype)
    if data_counts_sq is None:
        data_counts_sq = data_counts
    else:
        data_counts_sq = np.asarray(data_counts_sq, dtype=real_dtype)
    if random_counts_sq is None:
        random_counts_sq = random_counts
    else:
        random_counts_sq = np.asarray(random_counts_sq, dtype=real_dtype)
    alpha = np.asarray(alpha, dtype=real_dtype)
    window = weights_grid * weights_field
    poisson = data_counts_sq + (alpha**2) * random_counts_sq
    numer = np.sum(weights_grid**2 * poisson)
    denom = np.sum(window**2)
    amplitude = (
        np.prod(np.asarray(box_len, dtype=real_dtype))
        / data_counts.size
        * numer
        / denom
    )
    if unitless:
        grid_sum = np.sum(weights_grid)
        mean_count = np.sum(weights_grid * data_counts) / grid_sum
        mean_window = np.sum(window) / grid_sum
        amplitude = amplitude * (mean_window**2) / (mean_count**2)
    return amplitude


def get_shot_noise_galaxy(
    gal_count,
    box_len,
    weights_grid=None,
    weights_field=None,
    gal_count_sq=None,
):
    """
    Shot-noise amplitude of a mean-divided galaxy count field.

    This is :func:`get_shot_noise_counts` with ``unitless=True``,
    ``alpha=0`` and no random catalogue. It does not include
    :math:`C_{\\rm MAS}(\\mathbf{k})`.

    Parameters
    ----------
    gal_count : array
        Painted galaxy counts :math:`D`.
    box_len : array
        Comoving box lengths.
    weights_grid : array, optional
        Grid weight :math:`g`. ``None`` is 1.
    weights_field : array, optional
        Field weight :math:`w_f`. ``None`` is 1.
    gal_count_sq : array, optional
        Paint of the squared galaxy weights. ``None`` uses ``gal_count``.

    Returns
    -------
    amplitude : float
        Scalar :math:`P_{\\rm shot}` of the unitless count estimator.
    """
    return get_shot_noise_counts(
        gal_count,
        box_len,
        weights_grid=weights_grid,
        weights_field=weights_field,
        random_counts=None,
        alpha=0.0,
        unitless=True,
        data_counts_sq=gal_count_sq,
    )


def get_shot_noise(
    real_field,
    box_len,
    weights=None,
):
    """
    Calculate the shot noise of a field.

    Parameters
    ----------
    real_field: np.ndarray
        The real-space field.
    box_len: tuple
        The length of the box along each direction.
    weights: np.ndarray, default None
        The weights of the field.

    Returns
    -------
    shot_noise: float
        The shot noise of the field.
    """
    real_dtype = real_dtype_from_array(real_field)
    box_len = np.asarray(box_len, dtype=real_dtype)
    box_volume = np.prod(box_len)
    if weights is None:
        weights = np.ones(real_field.shape, dtype=real_dtype)
    weights = np.asarray(weights, dtype=real_dtype)
    weights_renorm = power_weights_renorm(weights, weights)
    shot_noise = (
        box_volume
        * np.sum((weights * real_field) ** 2)
        / np.sum(weights * real_field) ** 2
        * weights_renorm
        * np.mean(weights) ** 2
    )
    return shot_noise


def precompute_window_conv_kernel(weights1_in_real=None, weights2=None, renorm=True):
    """Precompute the real-space window autocorrelation kernel for :func:`get_modelpk_conv`.

    Returns ``None`` when both weight cubes are absent or identically uniform ones
    (meaning convolution is the identity operator). Otherwise returns the real-space
    array ``W_real`` of shape ``weights1.shape`` such that

    .. math::

        \\texttt{get\\_modelpk\\_conv}(P, w_1, w_2, \\texttt{renorm})
        = \\operatorname{Re}\\big(\\operatorname{rfftn}(W_{\\rm real}\\cdot
          \\operatorname{irfftn}(P))\\big).
    """
    if weights1_in_real is None and weights2 is None:
        return None
    if weights1_in_real is None:
        weights1_in_real = np.ones_like(weights2)
    if weights2 is None:
        weights2 = np.ones_like(weights1_in_real)
    assert np.allclose(weights1_in_real.shape, weights2.shape)
    if np.allclose(weights1_in_real, 1) and np.allclose(weights2, 1):
        return None
    weights_fourier = np.fft.rfftn(weights1_in_real)
    weights_fourier *= np.conj(np.fft.rfftn(weights2))
    scale = (1.0 / weights1_in_real.size) * (
        (weights2.shape[-1] // 2 * 2) / weights2.shape[-1]
    )
    if renorm:
        scale = scale * float(power_weights_renorm(weights1_in_real, weights2=weights2))
    w_real = np.fft.irfftn(weights_fourier, axes=[0, 1, 2], s=weights2.shape) * scale
    return np.asarray(w_real, dtype=float)


def adjoint_window_conv_kernel(target_k, w_real_kernel, box_ndim):
    r"""Exact Parseval adjoint of :func:`get_modelpk_conv` in ``rfftn`` space.

    Given a real target weight array ``target_k`` on the 3D ``rfftn`` half-grid
    (e.g. a single 1D/multipole/cylindrical bin's normalised mode weights
    :math:`u_b(\mathbf{k})`), returns :math:`K_b(\mathbf{k})` such that

    .. math::

        \sum_{\mathbf{k}} u_b(\mathbf{k})\,
            \texttt{get\_modelpk\_conv}(P, w_1, w_2)[\mathbf{k}]
        = \sum_{\mathbf{k}} K_b(\mathbf{k})\, P(\mathbf{k})

    to machine precision (``< 1e-14``) for arbitrary real ``P`` and ``target_k``,
    and for both even and odd ``box_ndim``.
    """
    target_arr = np.asarray(target_k, dtype=float)
    if w_real_kernel is None:
        return target_arr.copy()
    shape = tuple(int(n) for n in box_ndim)
    n_grid = int(np.prod(shape))
    nz_rfft = shape[-1] // 2 + 1
    mult = np.full(nz_rfft, 2.0, dtype=float)
    mult[0] = 1.0
    if shape[-1] % 2 == 0:
        mult[-1] = 1.0
    u_tilde = n_grid * np.fft.irfftn(
        target_arr / mult[None, None, :], axes=[0, 1, 2], s=shape
    )
    k_adj = (mult[None, None, :] / n_grid) * np.fft.rfftn(
        w_real_kernel * u_tilde, axes=[0, 1, 2]
    ).real
    return np.asarray(k_adj, dtype=float)


def get_modelpk_conv(psmod, weights1_in_real=None, weights2=None, renorm=True):
    """
    Convolve a model power spectrum with real-space weights.

    Parameters
    ----------
    psmod: np.ndarray
        The model power spectrum.
    weights1_in_real: np.ndarray, default None
        The real-space weights for the first field. Default is None, which means no weights.
    weights2: np.ndarray, default None
        The real-space weights for the second field. Default is None, which means no weights.
    renorm: bool, default True
        Whether to renormalize the power spectrum.

    Returns
    -------
    power_conv: np.ndarray
        The convolved power spectrum.
    """
    w_real = precompute_window_conv_kernel(
        weights1_in_real=weights1_in_real,
        weights2=weights2,
        renorm=renorm,
    )
    if w_real is None:
        return psmod
    shape = w_real.shape
    power_conv = np.fft.rfftn(np.fft.irfftn(psmod, axes=[0, 1, 2], s=shape) * w_real)
    return power_conv.real


def power_weights_renorm(weights1_in_real=None, weights2=None):
    r"""
    Calculate the renormalization coefficient based on the weights
    on the density field when calculating power spectrum.
    The renormalization is defined as

    .. math::
        \frac{{N_{\rm grid}}} {\sum_{i} w_1(x_i) w_2(x_i)},

    where :math:`N_{\rm grid}` is the number of grids in the box and
    :math:`i` loops over all the grids.

    Note that this renormaliszation corresponds to the diagonal
    renormalisation matrix that does not change the window function convolution,
    but only renormalises the sum of each row of the window function matrix.
    See Chen (2025) [1] for more details.

    Parameters
    ----------
        weights1_in_real: array, default None.
            The weights of the density field in real space.
            Must be in the shape of the regular grid field.
        weights2: array, default None.
            If cross-correlation, the weights for the second field.

    Returns
    -------
        weights_norm: float.
           The renormalization coefficient.

    References
    ----------
        [1] Chen, Z., 2025, "A quadratic estimator view of the transfer function correction in intensity mapping surveys",
        https://ui.adsabs.harvard.edu/abs/2025MNRAS.542L...1C/abstract.
    """
    if weights1_in_real is None and weights2 is None:
        return 1.0
    if weights1_in_real is None:
        weights1_in_real = np.ones_like(weights2)
    if weights2 is None:
        weights2 = np.ones_like(weights1_in_real)
    weights_norm = weights1_in_real.size / np.sum(weights1_in_real * weights2)
    return weights_norm


def get_power_spectrum(
    fourier_field,
    box_len,
    weights=None,
    field_2=None,
    weights_2=None,
    renorm=True,
):
    """
    Calculate the power spectrum for one/two given Fourier fields.

    Parameters
    ----------
    fourier_field: np.ndarray
        The Fourier field of the first tracer.
    box_len: tuple
        The length of the box along each direction.
    weights: np.ndarray, default None
        The weights of the first tracer **in real space**.
    field_2: np.ndarray, default None
        The Fourier field of the second tracer. If None, it is set to be the same as the first field.
    weights_2: np.ndarray, default None
        The weights of the second tracer **in real space**. **Must be provided if field_2 is provided.**
    renorm: bool, default True
        Whether to renormalize the power spectrum by the weights.

    Returns
    -------
    power: np.ndarray
        The power spectrum.
    """
    box_len = np.array(box_len)
    box_volume = np.prod(box_len)
    if field_2 is None:
        field_2 = fourier_field
    fourier_field = np.array(fourier_field)
    field_2 = np.array(field_2)
    power = np.real(fourier_field * np.conj(field_2))
    if weights is None and weights_2 is None:
        return power * box_volume
    if weights is None:
        weights = np.ones(weights_2.shape)
    if weights_2 is None:
        weights_2 = weights
    # if weights_2 is None, the renormalisation sets it to weights
    weights_norm = power_weights_renorm(weights, weights_2)
    if renorm:
        power *= weights_norm
    return power * box_volume


def get_gaussian_noise_floor(
    sigma_n,
    box_ndim,
    box_volume=1.0,
    counts=None,
):
    """
    Calculate the Gaussian noise floor for a given field.

    Parameters
    ----------
    sigma_n: float
        The standard deviation of the noise before being averaged down by the sampling.
    box_ndim: tuple
        The number of grids of the box along each direction.
    box_volume: float, default 1.0
        The volume of the box.
    counts: np.ndarray, default None
        The number of sampling in the box. If None, it is set to be 1.0.

    Returns
    -------
    noise_floor: float
        The noise floor.
    """
    box_ndim = np.array(box_ndim)
    if counts is None:
        counts = np.ones(box_ndim.tolist())
    counts = np.array(counts)
    box_std = sigma_n / np.sqrt(counts)
    fourier_var = np.sum(box_std**2) / np.prod(box_ndim) ** 2
    return fourier_var * box_volume


def bin_3d_to_1d(
    ps3d,
    kfield,
    k1dedges,
    weights=None,
    error=False,
    vectorize=False,
):
    r"""
    Bin a 3d distribution, e.g. power spectrum :math:`P_{3D}(\vec{k})`, into 1D average.

    Note that, the distribution is unraveled to a 1D array, so essentially an array of any
    dimension would do, as long as ``ps3d``, ``kfield``, and ``weights`` have the same size.

    The mean of the 1D average is calculated as

    .. math::
        \hat{P}_{\rm 1D}^{i} = \big(\sum_j P_{\rm 3D}^{ j} w_{ j} \big)/\big(\sum_j w_{ j}\big),

    where j loops over all the modess that fall into the :math:`i^{\rm th}` bin
    and :math:`w_{ j}` is the weights.

    If ``error`` is set to ``True``, a sampling error is calculated and returned so that

    .. math::
        (\Delta P_{\rm 1D}^{\rm i})^2 = \big(\sum_j (P_{\rm 3D}^{\rm j}-\hat{P}_{\rm 1D}^{\rm i})^2 w_{\rm j}^2 \big) \Big/ \big(\sum_j w_{\rm j}\big)^2.

    Parameters
    ----------
    ps3d: np.ndarray
        The 3D distribution to be binned.
    kfield: np.ndarray
        The k-field of the 3D distribution.
    k1dedges: np.ndarray
        The bin edges for the 1D power spectrum.
    weights: np.ndarray, default None
        The weights for each 3D k-mode of the power spectrum.
    error: bool, default False
        Whether to calculate the sampling error.
    vectorize: bool, default False
        Whether to vectorize the calculation, assuming the first axis is independent realisations.

    Returns
    -------
    ps1d: np.ndarray
        The 1D power spectrum.
    ps1derr: np.ndarray
        The sampling error for the 1D power spectrum. Returned only if ``error`` is ``True``.
    k1deff: np.ndarray
        The effective k-mode for each bin.
    nmodes: np.ndarray
        The number of modes in each bin.
    """
    if not vectorize:
        ps3d = np.array(ps3d)[None, ...]
    if weights is None:
        weights = np.ones_like(ps3d[0])
    ps3d = np.array(ps3d).reshape(len(ps3d), -1)
    kfield = np.array(kfield).ravel()
    weights = np.array(weights).ravel()

    indx = (kfield[:, None] >= k1dedges[None, :-1]) * (
        kfield[:, None] < k1dedges[None, 1:]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ps1d = np.sum(
            ps3d[:, :, None] * indx[None, :, :] * weights[None, :, None], 1
        ) / np.sum(indx[None, :, :] * weights[None, :, None], 1)
        k1deff = np.sum(kfield[:, None] * indx * weights[:, None], 0) / np.sum(
            indx * weights[:, None], 0
        )
    if error is True:
        with np.errstate(divide="ignore", invalid="ignore"):
            ps1derr = np.sqrt(
                np.sum(
                    (ps3d[:, :, None] - ps1d[:, None, :]) ** 2
                    * (indx[None, :, :] * weights[None, :, None]) ** 2,
                    1,
                )
                / np.sum((indx[None, :, :] * weights[None, :, None]), 1) ** 2
            )
        if not vectorize:
            ps1derr = ps1derr[0]
    if not vectorize:
        ps1d = ps1d[0]
    nmodes = np.sum(indx * (weights[:, None] > 0), 0)

    if error is True:
        return ps1d, ps1derr, k1deff, nmodes
    else:
        return ps1d, k1deff, nmodes


def bin_3d_to_cy(
    ps3d,
    kperp_i,
    kperpedges,
    weights=None,
    average=True,
    vectorize=False,
):
    """
    Function to bin a 3D distribution (e.g. power spectrum) into cylindrical average.
    The arrays are unravelled to 2D before binning by keeping the last axis.
    The 2D array is then binned along the first axis.

    The output is flipped so that the first axis is the original last axis.
    Therefore, to bin a 3D power spectrum to a cylindrical average,
    one can simply run ``bin_3d_to_cy`` twice
    (see ``PowerSpectrum.get_cy_power``).

    Parameters
    ----------
    ps3d: array.
        The 3D distribution to be binned.
    kperp_i: array.
        The perpendicular k-mode corresponding to the first axis.
    kperpedges: array.
        The bin edges for the perpendicular k-mode.
    weights: array, None.
        The weights for each 3D k-mode of the power spectrum.
    average: bool, default True.
        If ``True``, calculate the weighted average of the power spectrum
        in each bin. Else, calculate the weighted sum.
    vectorize: bool, default False
        Whether to vectorize the calculation, assuming the first axis is independent realisations.

    Returns
    -------
    pscy: np.ndarray
        The cylindrical average of the 3D distribution.
    """
    ps3d = np.array(ps3d)
    if not vectorize:
        ps3d = ps3d[None, ...]
    kperpedges = np.array(kperpedges)
    kperp_i = np.array(kperp_i).ravel()
    ps3d = ps3d.reshape((len(ps3d), len(kperp_i), -1))
    if weights is None:
        weights = np.ones_like(ps3d[0])
    weights = np.array(weights).reshape((len(kperp_i), -1))
    indx = (kperp_i[:, None] >= kperpedges[None, :-1]) * (
        kperp_i[:, None] < kperpedges[None, 1:]
    )
    weights = indx[:, None, :] * weights[:, :, None]
    pscy = np.sum(ps3d[:, :, :, None] * weights[None], 1)
    if average:
        pscy = pscy / np.sum(weights, 0)[None]
    if not vectorize:
        pscy = pscy[0]
    return pscy


def gaussian_beam_attenuation(k_perp, beam_sigma_in_mpc):
    """
    The beam attenuation term to be multiplied to model power
    spectrum assuming a Gaussian beam.

    Parameter
    ---------
    k_perp: np.ndarray.
        The transverse k-scale in Mpc^-1
    beam_sigma_in_mpc: float.
        The sigma of the Gaussian beam in Mpc.

    Returns
    -------
    beam_attenuation: np.ndarray.
        The beam attenuation factor.
    """
    return np.exp(-(k_perp**2) * beam_sigma_in_mpc**2 / 2)


def step_window_attenuation(k_dir, step_size_in_mpc, p=1):
    """
    The beam attenuation term to be multiplied to model power
    spectrum assuming a Gaussian beam.

    Parameter
    ---------
    k_perp: float.
        The transverse k-scale in Mpc^-1
    beam_sigma_in_mpc: float.
        The sigma of the Gaussian beam in Mpc.
    p: int, default 1
        The index of assignment scheme.

    Returns
    -------
    window_attenuation: np.ndarray.
        The window attenuation factor.
    """
    # note np.sinc is sin(pi x)/(pi x)
    return np.sinc(k_dir * step_size_in_mpc / np.pi / 2) ** p


@dataclass
class BinningOperator:
    """Cached sparse matrix operator mapping a 3D Fourier grid to 1D or cylindrical bins.

    Stores the normalised linear averaging weights in a ``scipy.sparse.csr_matrix``
    ``matrix`` of shape ``(n_bins_flat, n_modes)`` so repeated power-spectrum
    binning performs only a sparse matrix-vector multiply with zero index
    recomputation.

    Attributes
    ----------
    matrix : scipy.sparse.csr_matrix
        Normalised per-mode weights (including any ``multipole_factor``), shape
        ``(n_bins_flat, n_modes)``.
    k_eff : ndarray
        Effective wavenumber per bin (shape ``bin_shape`` for 1D, or empty
        array for cylindrical operators).
    nmodes : ndarray
        Number of modes with strictly positive weight per bin.
    weight_sum : ndarray
        Total bin weight per bin (``weightscy`` for cylindrical operators),
        shape ``bin_shape``.
    bin_shape : tuple of int
        Output shape of a single binned spectrum (``(n_bins,)`` or
        ``(n_kperp, n_kpara)``).
    input_shape : tuple of int
        Expected shape of each 3D Fourier power cube.
    norm_weights_csr : scipy.sparse.csr_matrix or None
        Normalised base weights ``w_j / sum_w`` (without ``multipole_factor``)
        used for exact sampling error computation when ``error=True``.
    multipole_flat : ndarray or None
        Flattened ``multipole_factor`` array when ``error=True`` needs
        per-mode weighted residuals.
    """

    matrix: csr_matrix
    k_eff: np.ndarray
    nmodes: np.ndarray
    weight_sum: np.ndarray
    bin_shape: tuple[int, ...]
    input_shape: tuple[int, ...]
    norm_weights_csr: csr_matrix | None = None
    multipole_flat: np.ndarray | None = None

    def apply(self, ps3d, error=False):
        """Bin a single 3D power cube via sparse matrix-vector multiplication."""
        arr = np.asarray(ps3d, dtype=float)
        if arr.size != self.matrix.shape[1]:
            raise ValueError(
                f"ps3d size ({arr.size}) does not match operator input size "
                f"({self.matrix.shape[1]})"
            )
        p_flat = arr.ravel()
        out = np.asarray(self.matrix @ p_flat, dtype=float)
        empty = self.weight_sum.ravel() == 0.0
        if np.any(empty):
            out[empty] = np.nan
        if not error:
            return out.reshape(self.bin_shape)

        p_eff = (
            p_flat if self.multipole_flat is None else (p_flat * self.multipole_flat)
        )
        nw = self.matrix if self.norm_weights_csr is None else self.norm_weights_csr
        row_ids = np.repeat(np.arange(nw.shape[0], dtype=int), np.diff(nw.indptr))
        resid = p_eff[nw.indices] - out[row_ids]
        var = np.bincount(
            row_ids,
            weights=(resid * nw.data) ** 2,
            minlength=nw.shape[0],
        )
        err = np.sqrt(var)
        if np.any(empty):
            err[empty] = np.nan
        return out.reshape(self.bin_shape), err.reshape(self.bin_shape)

    def apply_batch(self, ps3d_batch, error=False):
        """Vectorised binning for a batch of 3D cubes, shape ``(N, *input_shape)``."""
        arr = np.asarray(ps3d_batch, dtype=float)
        if arr.ndim < 2:
            raise ValueError(
                f"ps3d_batch must have at least 2 dimensions (N, ...), got shape {arr.shape}"
            )
        n_batch = int(arr.shape[0])
        p_mat = arr.reshape(n_batch, -1)
        if p_mat.shape[1] != self.matrix.shape[1]:
            raise ValueError(
                f"ps3d_batch trailing size ({p_mat.shape[1]}) does not match "
                f"operator input size ({self.matrix.shape[1]})"
            )
        out = np.asarray(p_mat @ self.matrix.T, dtype=float)
        empty = self.weight_sum.ravel() == 0.0
        if np.any(empty):
            out[:, empty] = np.nan
        out_shaped = out.reshape((n_batch,) + self.bin_shape)
        if not error:
            return out_shaped

        err_out = np.empty((n_batch,) + self.bin_shape, dtype=float)
        for i in range(n_batch):
            _, err_out[i] = self.apply(p_mat[i], error=True)
        return out_shaped, err_out


def build_1d_binning_matrix(
    kfield,
    k1dedges,
    weights=None,
    multipole_factor=None,
) -> BinningOperator:
    """Build a cached sparse 3D-to-1D binning operator matching :func:`bin_3d_to_1d`.

    Avoids allocating a dense ``(n_modes, n_bins)`` boolean mask by binning
    modes in :math:`O(N_{\\rm modes})` with ``np.searchsorted`` and storing
    normalised per-mode weights in a CSR matrix.
    """
    k_arr = np.asarray(kfield, dtype=float)
    edges = np.asarray(k1dedges, dtype=float).ravel()
    if edges.size < 2:
        raise ValueError("k1dedges must contain at least two bin edges")
    n_bins = int(edges.size - 1)
    k_flat = k_arr.ravel()
    n_modes_tot = int(k_flat.size)

    if weights is None:
        w_flat = np.ones(n_modes_tot, dtype=float)
    else:
        w_flat = np.asarray(weights, dtype=float).ravel()
        if w_flat.size != n_modes_tot:
            raise ValueError(
                f"weights size ({w_flat.size}) does not match kfield size ({n_modes_tot})"
            )

    if multipole_factor is None:
        m_flat = None
    else:
        m_flat = np.asarray(multipole_factor, dtype=float).ravel()
        if m_flat.size != n_modes_tot:
            raise ValueError(
                f"multipole_factor size ({m_flat.size}) does not match kfield size ({n_modes_tot})"
            )

    if np.all(np.diff(edges) > 0.0):
        bin_id = np.searchsorted(edges, k_flat, side="right") - 1
        in_range = (bin_id >= 0) & (bin_id < n_bins)
        valid_cols = np.flatnonzero(in_range)
        valid_rows = bin_id[valid_cols]
    else:
        # Fallback for non-monotonic or overlapping custom edges
        row_list, col_list = [], []
        for b_i in range(n_bins):
            cols = np.flatnonzero((k_flat >= edges[b_i]) & (k_flat < edges[b_i + 1]))
            if cols.size:
                row_list.append(np.full(cols.size, b_i, dtype=int))
                col_list.append(cols)
        if row_list:
            valid_rows = np.concatenate(row_list)
            valid_cols = np.concatenate(col_list)
        else:
            valid_rows = np.empty(0, dtype=int)
            valid_cols = np.empty(0, dtype=int)

    w_sel = w_flat[valid_cols]
    w_sum = np.bincount(valid_rows, weights=w_sel, minlength=n_bins).astype(float)
    nmodes = np.bincount(
        valid_rows, weights=(w_sel > 0.0).astype(int), minlength=n_bins
    ).astype(int)
    kw_sum = np.bincount(
        valid_rows, weights=k_flat[valid_cols] * w_sel, minlength=n_bins
    ).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        k_eff = np.where(w_sum != 0.0, kw_sum / w_sum, np.nan)

    keep = (w_sel != 0.0) & (w_sum[valid_rows] != 0.0)
    rows_nz = valid_rows[keep]
    cols_nz = valid_cols[keep]
    norm_w = w_sel[keep] / w_sum[rows_nz]
    if m_flat is None:
        mat_data = norm_w
        nw_csr = None
    else:
        mat_data = norm_w * m_flat[cols_nz]
        nw_csr = csr_matrix(
            (norm_w, (rows_nz, cols_nz)), shape=(n_bins, n_modes_tot), dtype=float
        )
    mat = csr_matrix(
        (mat_data, (rows_nz, cols_nz)), shape=(n_bins, n_modes_tot), dtype=float
    )
    return BinningOperator(
        matrix=mat,
        k_eff=k_eff,
        nmodes=nmodes,
        weight_sum=w_sum,
        bin_shape=(n_bins,),
        input_shape=k_arr.shape,
        norm_weights_csr=nw_csr,
        multipole_flat=m_flat,
    )


def build_cy_binning_matrix(
    k_perp,
    k_para,
    kperpbins,
    kparabins,
    weights=None,
    multipole_factor=None,
) -> BinningOperator:
    """Build a cached sparse 3D-to-cylindrical binning operator matching :meth:`PowerSpectrum.get_cy_power`.

    Reproduces the exact two-stage cylindrical binning convention of
    :func:`bin_3d_to_cy` (first averaging over :math:`k_\\perp`, then over
    :math:`|k_\\parallel|` weighted by the first-stage squared weights) as a
    single sparse CSR matrix of shape ``(n_kperp * n_kpara, nx * ny * nz_rfft)``.
    """
    kp_2d = np.asarray(k_perp, dtype=float)
    kz_1d = np.abs(np.asarray(k_para, dtype=float).ravel())
    kp_edges = np.asarray(kperpbins, dtype=float).ravel()
    kz_edges = np.asarray(kparabins, dtype=float).ravel()
    if kp_edges.size < 2 or kz_edges.size < 2:
        raise ValueError("kperpbins and kparabins must each have at least two edges")

    n_kp_bins = int(kp_edges.size - 1)
    n_kz_bins = int(kz_edges.size - 1)
    input_shape = tuple(kp_2d.shape) + (int(kz_1d.size),)
    n_xy = int(kp_2d.size)
    n_z = int(kz_1d.size)
    n_modes_tot = n_xy * n_z

    if weights is None:
        w_3d = np.ones(input_shape, dtype=float)
    else:
        w_3d = np.asarray(weights, dtype=float)
        if w_3d.shape != input_shape:
            raise ValueError(
                f"weights shape {w_3d.shape} does not match expected {input_shape}"
            )
    w_2d = w_3d.reshape(n_xy, n_z)

    if multipole_factor is None:
        m_2d = None
    else:
        m_3d = np.asarray(multipole_factor, dtype=float)
        if m_3d.shape != input_shape:
            raise ValueError(
                f"multipole_factor shape {m_3d.shape} does not match expected {input_shape}"
            )
        m_2d = m_3d.reshape(n_xy, n_z)

    kp_flat = kp_2d.ravel()
    if np.all(np.diff(kp_edges) > 0.0):
        bp_xy = np.searchsorted(kp_edges, kp_flat, side="right") - 1
    else:
        bp_xy = np.full(n_xy, -1, dtype=int)
        for i in range(n_kp_bins):
            bp_xy[(kp_flat >= kp_edges[i]) & (kp_flat < kp_edges[i + 1])] = i

    if np.all(np.diff(kz_edges) > 0.0):
        bz_z = np.searchsorted(kz_edges, kz_1d, side="right") - 1
    else:
        bz_z = np.full(n_z, -1, dtype=int)
        for j in range(n_kz_bins):
            bz_z[(kz_1d >= kz_edges[j]) & (kz_1d < kz_edges[j + 1])] = j

    # Stage 1: per (ip, iz) sums of w (denom1) and w^2 (w1_sq) matching bin_3d_to_cy
    denom1 = np.zeros((n_kp_bins, n_z), dtype=float)
    w1_sq = np.zeros((n_kp_bins, n_z), dtype=float)
    nmodes_2d = np.zeros((n_kp_bins, n_kz_bins), dtype=int)
    for ip in range(n_kp_bins):
        xy_sel = np.flatnonzero(bp_xy == ip)
        if xy_sel.size == 0:
            continue
        w_sub = w_2d[xy_sel, :]
        denom1[ip] = np.sum(w_sub, axis=0)
        w1_sq[ip] = np.sum(w_sub * w_sub, axis=0)

    # Stage 2: per (ip, iz_bin) sums of w1_sq (denom2) and w1_sq^2 (weightscy)
    denom2 = np.zeros((n_kp_bins, n_kz_bins), dtype=float)
    weightscy = np.zeros((n_kp_bins, n_kz_bins), dtype=float)
    rows_list, cols_list, data_list = [], [], []
    for ip in range(n_kp_bins):
        xy_sel = np.flatnonzero(bp_xy == ip)
        if xy_sel.size == 0:
            continue
        for iz_b in range(n_kz_bins):
            z_sel = np.flatnonzero(bz_z == iz_b)
            if z_sel.size == 0:
                continue
            w1_sub = w1_sq[ip, z_sel]
            d1_sub = denom1[ip, z_sel]
            d2_val = float(np.sum(w1_sub))
            denom2[ip, iz_b] = d2_val
            weightscy[ip, iz_b] = float(np.sum(w1_sub * w1_sub))
            w_block = w_2d[np.ix_(xy_sel, z_sel)]
            nmodes_2d[ip, iz_b] = int(np.count_nonzero(w_block > 0.0))
            if d2_val == 0.0:
                continue
            # Effective linear weight for each (xy, z) entry in (ip, iz_b)
            z_fac = (
                np.divide(
                    w1_sub, d1_sub, out=np.zeros_like(w1_sub), where=(d1_sub != 0.0)
                )
                / d2_val
            )
            eff = w_block * z_fac[None, :]
            if m_2d is not None:
                eff = eff * m_2d[np.ix_(xy_sel, z_sel)]
            nz_xy, nz_z = np.nonzero(eff != 0.0)
            if nz_xy.size == 0:
                continue
            row_idx = ip * n_kz_bins + iz_b
            col_idx = xy_sel[nz_xy] * n_z + z_sel[nz_z]
            rows_list.append(np.full(col_idx.size, row_idx, dtype=int))
            cols_list.append(col_idx)
            data_list.append(eff[nz_xy, nz_z])

    n_bins_flat = n_kp_bins * n_kz_bins
    if rows_list:
        mat = csr_matrix(
            (
                np.concatenate(data_list),
                (np.concatenate(rows_list), np.concatenate(cols_list)),
            ),
            shape=(n_bins_flat, n_modes_tot),
            dtype=float,
        )
    else:
        mat = csr_matrix((n_bins_flat, n_modes_tot), dtype=float)

    return BinningOperator(
        matrix=mat,
        k_eff=np.empty((n_kp_bins, n_kz_bins), dtype=float),
        nmodes=nmodes_2d,
        weight_sum=weightscy,
        bin_shape=(n_kp_bins, n_kz_bins),
        input_shape=input_shape,
    )
