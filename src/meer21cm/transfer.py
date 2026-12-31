"""
This module contains the transfer function analysis class and related functions.

In data analysis, you should have already used :class:`meer21cm.power.PowerSpectrum`
to calculate the power spectrum of the data,
or :class:`meer21cm.mock.MockSimulation` to generate the mock data for power spectrum estimation.
In that case, you can pass the :class:`meer21cm.power.PowerSpectrum` or :class:`meer21cm.mock.MockSimulation`
instance as an input to :class:`meer21cm.transfer.TransferFunction`.
The transfer function class then takes into account of the settings of the power spectrum instance,
and perform mock simulations to estimate the numerical transfer function,
keeping the consistency of the gridding, beam, and other settings.

Finally note that, the transfer function calculation supports parallelisation using MPI,
by using :class:`mpi4py.futures.MPIPoolExecutor`.
The default installation of meer21cm does not include ``mpi4py``,
and you need to configure MPI first (usually with openmpi or mpich), and then install ``mpi4py`` manually.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from .util import pca_clean, dft_matrix, inv_dft_matrix, taper_values
from .mock import MockSimulation
from multiprocessing import Pool
from .power import PowerSpectrum
from typing import Callable
from scipy.interpolate import interp1d
import pickle


def fft_matrix(mat, norm="backward"):
    r"""
    Perform the Fourier transform of a matrix.

    .. math::
        \tilde{M} = \mathcal{F} M \mathcal{F}^{-1}

    where :math:`\mathcal{F}` is the Fourier transform matrix.
    See also :func:`meer21cm.util.dft_matrix`.

    Parameters
    ----------
        mat: np.ndarray
            The matrix to be transformed.
        norm: str, default "backward"
            The normalization of the Fourier transform.

    Returns
    -------
        mat_fft: np.ndarray
            The Fourier transformed matrix.
    """

    return (
        dft_matrix(mat.shape[0], norm=norm)
        @ mat
        @ inv_dft_matrix(mat.shape[0], norm=norm)
    )


def get_pca_matrix(map, N_fg, weights, mean_center_map):
    r"""
    Get the PCA matrix that operates on the map data.

    The eigendecomposition of the map data gives the eigenvectors :math:`v_{i}`,
    which can be used to form the source mixing matrix A so that

    .. math::
        A = \{v_1, v_2, ..., v_{N_fg}\}

    The PCA matrix is then

    .. math::
        R = I - A A^T

    The residual data vector after cleaning is then

    .. math::
        r_{ija} = \sum_{b} R_{ab} m_{ijb}

    where :math:`R_{ab}` is the PCA matrix, and :math:`m_{ijb}` is the uncleaned map data.

    Parameters
    ----------
        map: np.ndarray
            The map data.
        N_fg: int
            The number of foreground components.
        weights: np.ndarray
            The weights of the map data.
        mean_center_map: bool
            Whether to mean center the map data.

    Returns
    -------

    """
    _, A_mat = pca_clean(
        map,
        N_fg,
        weights=weights,
        mean_center=mean_center_map,
        return_A=True,
        ignore_nan=True,
    )
    R_mat = np.eye(map.shape[-1]) - A_mat @ A_mat.T
    return np.nan_to_num(R_mat)


def analytic_transfer_function(clean_mat_1, clean_mat_2=None):
    r"""
    Calculate the analytic transfer function of a clean matrix.
    See Chen 2025 [1] for derivations.

    For a foreground cleaning matrix :math:`R_{ab}`,
    the residual data vector for power spectrum estimation is :math:`r_{ija} = \sum_b R_{ab} m_{ijb}`,
    where i,j are the pixel indices, and a,b are the frequency indices.

    Under the flat sky approximation, the signal loss, as well as the mode-mixing,
    is along the line-of-sight (k_para) direction.
    With :math:`\tilde{R} = \mathcal{F} R \mathcal{F}^{-1}`, the unnormalised
    coupling is

    .. math::
        H_{ab} = \mathrm{Re}\!\left(\tilde{R}^1_{ab} (\tilde{R}^2_{ab})^*\right).

    A real field has :math:`P(-k_\parallel) = P(k_\parallel)`, and a cleaning
    matrix mixes positive and negative :math:`k_\parallel`. The retained
    fraction at output mode :math:`a` is therefore :math:`\sum_b H_{ab}` over
    every input frequency, including negative :math:`k_\parallel`. The
    transfer function is the inverse of that sum. Both are returned on the
    real-FFT grid, :math:`a = 0, \ldots, N/2`.

    The window is the same coupling with each negative-frequency column added
    onto its positive partner (:math:`H_{ab} + H_{a,-b}` for
    :math:`0 < b < N/2`; the Nyquist mode, when present, has no distinct
    partner). For a real-FFT spectrum,

    .. math::
        P^{\mathrm{out}}_a = \sum_{b=0}^{N/2} H^{\mathrm{fold}}_{ab}\, P_b.

    Each row of ``Wab`` is that folded row divided by the retained fraction.

    Parameters
    ----------
        clean_mat_1: np.ndarray
            The clean matrix that applies to the data vector.
        clean_mat_2: np.ndarray, optional
            The clean matrix that applies to the second data vector for cross-correlation.
            If not provided, it is assumed to be the same as clean_mat_1 for auto-correlation.

    Returns
    -------
        transfer_func: np.ndarray
            Inverse of the retained fraction on the real-FFT grid.
            Shape ``(N // 2 + 1,)``.
        Wab: np.ndarray
            Normalised folded window on the real-FFT grid.
            Shape ``(N // 2 + 1, N // 2 + 1)``.

    References
    ----------
    .. [1] Chen, Z.,, "A quadratic estimator view of the transfer function correction in intensity mapping surveys", https://ui.adsabs.harvard.edu/abs/2025MNRAS.542L...1C/abstract.
    """
    assert (clean_mat_1.ndim == 2) and (clean_mat_1.shape[0] == clean_mat_1.shape[1])
    if clean_mat_2 is None:
        clean_mat_2 = clean_mat_1
    assert np.allclose(clean_mat_1.shape, clean_mat_2.shape)
    n_chan = clean_mat_1.shape[0]
    num_k = n_chan // 2 + 1
    R_mat_fourier_1 = fft_matrix(clean_mat_1)
    R_mat_fourier_2 = fft_matrix(clean_mat_2)
    # Rows of the real-FFT output modes; columns still run over all N frequencies.
    Hab_full = (np.conj(R_mat_fourier_1) * R_mat_fourier_2).real
    retained = Hab_full[:num_k].sum(axis=1)
    # P(-k) = P(k), so add each negative-frequency column onto its partner.
    # For even N the Nyquist column is its own partner and is not added twice.
    Hab = Hab_full[:num_k, :num_k].copy()
    n_pair = (n_chan - 1) // 2
    if n_pair:
        Hab[:, 1 : 1 + n_pair] += Hab_full[
            :num_k, n_chan - 1 : n_chan - 1 - n_pair : -1
        ]
    transfer = 1.0 / retained
    Wab = transfer[:, None] * Hab
    return transfer, Wab


required_attrs = [
    "wproj",
    "num_pix_x",
    "num_pix_y",
    "nu",
    "data",
    "map_has_sampling",
    "weights_map_pixel",
    "true_cosmology",
    "fiducial_cosmology",
    "sigma_beam_ch",
    "ps_type",
    "cold",
    "backend",
    "omega_hi",
    "tracer_bias_1",
    "tracer_bias_2",
    "sigma_v_1",
    "sigma_v_2",
    "include_beam",
    "fog_profile",
    "weights_field_1",
    "weights_field_2",
    "weights_grid_1",
    "weights_grid_2",
    "mean_amp_1",
    "mean_amp_2",
    "kaiser_rsd",
    "sigma_z_1",
    "sigma_z_2",
    "sampling_resol",
    "box_buffkick",
    "num_particle_per_pixel",
    "mean_center_1",
    "mean_center_2",
    "unitless_1",
    "unitless_2",
    "compensate",
    "taper_func",
    "grid_scheme",
    "interlace_shift",
    "flat_sky",
    "flat_sky_padding",
    "kperpbins",
    "kparabins",
    "k1dbins",
    "include_sky_sampling",
    "k1dweights",
    "batch_number",
]


class TransferFunction:
    """
    A class to perform transfer function analysis.

    By default, the transfer function is calculated by generating mock HI signal,
    and perform PCA cleaning by injecting the mock HI signal into the data (unless
    ``R_mat`` is provided, in which case no PCA is performed and R_mat is used to clean the injected data).
    The transfer function is then calculated by dividing the 1D power spectrum of the cleaned data
    by the 1D power spectrum of the mock data. A minimum example running 10 realizations:

    .. code-block:: python

        >>> tf = TransferFunction(ps, N_fg=3)
        >>> tf1d_arr = tf.run(range(10), type="auto") # gives you the 1D transfer function with 10 realizations

    If ``type`` is ``"auto"``, the numerator is the **cross-correlation between cleaned HI mock and
    the original HI mock** (and therefore the result is based on HI "auto" power),
    and the denominator is the auto power of the original HI mock.
    If ``type`` is ``"cross"``, the numerator is the cross-correlation between cleaned HI mock
    and galaxy mock, and the denominator is the cross power of the original HI mock and galaxy mock.

    Additionally, if ``type`` is ``"null"``, instead of running transfer function calculation,
    no HI mock is generated, and only mock galaxy data is used to cross-correlate with the map
    data as a null test.

    Parameters
    ----------
        ps: :class:`meer21cm.power.PowerSpectrum`
            The power spectrum instance.
        N_fg: int
            The number of eigenmodes for PCA cleaning.
        R_mat: np.ndarray, default None
            The PCA matrix. If not provided, it will be calculated by injecting
            the mock into ``uncleaned_data`` and running PCA. If provided, no
            PCA eigendecomposition is performed and this matrix is applied
            directly (still to ``uncleaned_data + mock`` when
            ``project_combined=True``, with ``R_mat``-cleaned ``uncleaned_data``
            subtracted when ``subtract_cleaned_data=True``).
        uncleaned_data: np.ndarray, default None
            The uncleaned data, which the mock HI signal is to be injected into.
            If not provided, defaults to an all-zero array with the shape of
            ``ps.data`` (so no data is injected or subtracted; pass the
            original uncleaned map explicitly to inject mocks into real data).
        highres_sim: int, default Nones
            The mock field will be gridded to a high resolution sky map,
            with the resolution specified by this integer times the pixel resolution, and then
            down-sampled to the pixel resolution.
        upres_transverse: float, default 4
            The mock field is first generated in a rectangular box.
            This is the up-sampling factor of the box comparing to the pixel resolution in the transverse direction.
        upres_radial: float, default 4
            The up-sampling factor in the radial direction comparing to the frequency resolution.
        mean_center_map: bool, default True
            Whether to mean center the map data for PCA cleaning.
        pca_map_weights: np.ndarray, default None
            If mean centering is performed, this is the weights for the mean calculation.
            Also used to weight the data for covariance calculation for PCA eigendecomposition.
        parallel_plane: bool, default True
            Whether to simulate the mock field in the parallel-plane limit (i.e. k_z = k_parallel).
            Only used if ``rsd_from_field`` is True, otherwise parallel-plane is hard-coded to True.
        rsd_from_field: bool, default False
            Whether to generate the RSD effect at field level. If False, the RSD effect is generated at power spectrum level.
        discrete_source_dndz: list or function, default np.ones_like
            The redshift distribution of the discrete tracer sources.
            Must be a function of redshift.
            Note that the overall number of discrete sources is set to ``ps.ra_gal.size``
            or ``ps.num_discrete_source``, so
            only the shape of the dndz is used, not the normalization.
            If a list is provided, the first element is the redshift array, and the second element is the dndz array,
            and a 1D linear interpolation is used to get the dndz function.
        pool: str, default "multiprocessing"
            The pool to use for parallelisation. Can be "multiprocessing" or "mpi".
        num_process: int, default None
            The number of processes to use for parallelisation.
            If not provided, the number of processes is set to the number of cores available.
        unmask_during_mock: bool, default False
            Whether to unmask the wcs during the mock simulation.
            If True, the survey area will be unmasked during the mock simulation, and then masked again after mock HI is generated.
            This is useful for mitigating edge effects and when box buffer is small.
            For a large patch with a wide z-range, it is recommended to set this to True,
            otherwise the mock HI map may contain nan and cause errors.
        mock_directory: string, default None
            Path prefix for precomputed mocks. The workers concatenate
            ``{hi_stem}{seed}.pkl`` and ``{gal_stem}{seed}.fits`` onto this
            string. A directory path must end with the path separator.
            ``None`` generates each mock inside the worker.
        project_combined: bool, default True
            If True, the PCA matrix (found from ``uncleaned_data + mock``) is
            applied to ``uncleaned_data + mock``. If False it is applied to the
            mock only. The two differ by the cross-power between the mock tracer
            and ``uncleaned_data`` cleaned with that matrix. Because the matrix
            depends on the injected mock, this term does not average to zero:
            it is extra signal loss that the real measurement also contains, so
            ``False`` underestimates the signal loss. ``False`` is kept for
            comparison and is expected to be removed. With mean-centering on,
            the weighted frequency mean is removed from the cube that is
            projected.
        subtract_cleaned_data: bool, default True
            Has no effect with ``project_combined=False``. If True, ``uncleaned_data``
            cleaned with its own PCA matrix (found from ``uncleaned_data``
            alone, or ``R_mat`` when that is given) is subtracted from each
            cleaned ``uncleaned_data + mock`` map before the power spectrum is
            taken. That map does not depend on the mock, so the mean transfer
            function is unchanged and its mock-to-mock scatter is reduced. The
            scatter then no longer contains the data's own contribution, so it
            is not an error estimate for the data; set this to False to use the
            scatter as an error. ``mock_dilution`` is divided out of the
            difference.
        convolve_loaded_mock: bool, default False
            If True, convolve a cube loaded from ``mock_directory`` with a
            Gaussian primary beam using ``sigma_beam_ch``. Has no effect when
            the mock is generated inside the worker.
        construct_fkp_mock: bool, default False
            If True, the ``type="cross"`` worker builds an FKP field for the
            mock galaxies instead of painting raw counts: ``F_mock = D_mock -
            alpha_mock * R``, with ``alpha_mock = sum(D_mock) / sum(R)``
            recomputed per mock from that mock's own painted counts, and
            ``R`` taken from ``ps.field_2_R`` (the real survey's randoms,
            already painted once by ``ps.grid_gal_to_field(construct_fkp=
            True)`` -- not repainted per mock). Requires
            ``ps.field_2_has_random`` to be True (i.e. the real data side was
            itself built with ``construct_fkp=True``), otherwise
            ``ps.field_2_R`` is undefined and this raises. ``ps.weights_grid_2``
            is read as a pure taper/footprint template with no FKP amplitude
            in it -- true for the standard real-data sequence, where
            ``construct_fkp=True`` sets it to all-ones and any taper applied
            afterwards multiplies it directly, never by ``alpha * R``. The
            mock's weights are then ``weights_field_2 = alpha_mock * R *
            template``, ``weights_grid_2 = template``. Without this, the
            worker always stamps the parent's ``weights_field_2``/
            ``weights_grid_2`` onto the mock's raw painted counts, which is
            not an FKP field for that mock (see the ``tf_wmocks`` handoff
            notes).
        mock_dilution: np.ndarray, default None
            Optional multiplicative array, same shape as the gridded HI
            field, applied to the mock HI signal *after* beam convolution
            (``convolve_loaded_mock``) but before it is injected into
            ``uncleaned_data``. Intended for ``hit / hit_nomask`` (<=1):
            this applies that same dilution to the mock signal,
            so the injection step sees what a real HI signal would
            have looked like after block combination. The transfer function
            denominator (the mock's own, "original" power) is taken
            *before* this dilution, so the TF still measures recovery of
            the true, undiluted signal. After PCA cleaning (and subtracting
            ``cleaned_data`` when ``subtract_cleaned_data=True``), the cleaned
            output is divided back by ``mock_dilution`` (i.e. multiplied by
            ``hit_nomask / hit``), with zero or non-finite entries mapped to
            zero, mirroring the rescale applied to the real cleaned data.
            ``None`` (default) leaves the mock undiluted, unchanged from prior
            behaviour.
        gal_cat: str, default None
            Tracer name, for example ``"LRG"``. The galaxy file is then
            ``{mock_directory}gal_{gal_cat}_mock_{seed}.fits``. ``None`` uses
            ``gal_stem``. Has no effect when the mock is generated inside the
            worker (``mock_directory=None``).
        hi_stem: str, default "HI_mock_"
            Filename text between ``mock_directory`` and the seed for the HI pickle.
        gal_stem: str, default "gal_mock_"
            Filename text between ``mock_directory`` and the seed for the galaxy
            FITS table when ``gal_cat`` is ``None``. The auto-power worker does
            not read that table.

    """

    def __init__(
        self,
        ps: PowerSpectrum,
        N_fg: int,
        R_mat: np.ndarray | None = None,
        uncleaned_data: np.ndarray | None = None,
        highres_sim: int | None = None,
        upres_transverse: float = 4,
        upres_radial: float = 4,
        mean_center_map: bool = True,
        pca_map_weights: np.ndarray | None = None,
        parallel_plane: bool = True,
        rsd_from_field: bool = False,
        discrete_source_dndz: list | Callable = np.ones_like,
        pool: str = "multiprocessing",
        num_process: int | None = None,
        unmask_during_mock: bool = False,
        mock_directory: str | None = None,
        project_combined: bool = True,
        convolve_loaded_mock: bool = False,
        construct_fkp_mock: bool = False,
        mock_dilution: np.ndarray | None = None,
        gal_cat: str | None = None,
        hi_stem: str = "HI_mock_",
        gal_stem: str = "gal_mock_",
        subtract_cleaned_data: bool = True,
    ):
        self.ps = ps
        self.N_fg = N_fg
        self.highres_sim = highres_sim
        self.upres_transverse = upres_transverse
        self.upres_radial = upres_radial
        self.mean_center_map = mean_center_map
        if pca_map_weights is None:
            pca_map_weights = self.ps.weights_map_pixel
        self.pca_map_weights = pca_map_weights
        self.parallel_plane = parallel_plane
        self.rsd_from_field = rsd_from_field
        self.discrete_source_dndz = discrete_source_dndz
        if uncleaned_data is None:
            uncleaned_data = np.zeros_like(ps.data)
        self.uncleaned_data = uncleaned_data
        self.pool = pool
        self.num_process = num_process
        self.R_mat = R_mat
        self.unmask_during_mock = unmask_during_mock
        self.mock_directory = mock_directory
        self.project_combined = project_combined
        self.convolve_loaded_mock = convolve_loaded_mock
        self.construct_fkp_mock = construct_fkp_mock
        self.mock_dilution = mock_dilution
        self.gal_cat = gal_cat
        self.hi_stem = hi_stem
        self.gal_stem = gal_stem
        self.subtract_cleaned_data = subtract_cleaned_data

    def get_cleaned_data(self):
        """
        ``uncleaned_data`` cleaned with its own PCA matrix, for
        ``subtract_cleaned_data``.

        The matrix is ``R_mat`` when that is given, otherwise it is found from
        ``uncleaned_data`` alone with the same ``N_fg``, weights and
        mean-centering as the transfer function. No rescaling by
        ``mock_dilution`` is applied here.

        Returns
        -------
            cleaned_data: np.ndarray or None
                The cleaned cube. ``None`` when nothing is to be subtracted:
                ``subtract_cleaned_data`` or ``project_combined`` is False, or
                ``uncleaned_data`` is zero everywhere.
        """
        if not (self.subtract_cleaned_data and self.project_combined):
            return None
        return _compute_cleaned_data(
            self.uncleaned_data,
            self.N_fg,
            self.pca_map_weights,
            self.mean_center_map,
            self.R_mat,
        )

    def get_mock_instance_attr_dict(self, seed):
        """
        Generate the attribute dictionary for the mock instance.
        It reads the attributes from the input power spectrum instance,
        and then sets a few mock-specific attributes specified in the input parameters
        of :class:`meer21cm.transfer.TransferFunction`.
        The seed attribute is given at the input of this function.

        Parameters
        ----------
            seed: int
                The seed for the mock instance.

        Returns
        -------
            attr_dict: dict
                The attribute dictionary for the mock instance.
        """
        attr_dict = {}
        for attr in required_attrs:
            attr_dict[attr] = getattr(self.ps, attr)
        attr_dict["seed"] = seed
        attr_dict["nu_min"] = self.ps.nu_min
        attr_dict["nu_max"] = self.ps.nu_max
        if hasattr(self.ps, "ra_gal"):
            attr_dict["num_discrete_source"] = self.ps.ra_gal.size
        # if it is a mock itself then overrides with its own attribute
        if hasattr(self.ps, "num_discrete_source"):
            attr_dict["num_discrete_source"] = self.ps.num_discrete_source
        attr_dict["highres_sim"] = self.highres_sim
        attr_dict["parallel_plane"] = self.parallel_plane
        attr_dict["rsd_from_field"] = self.rsd_from_field
        # attr_dict["discrete_source_dndz"] = self.discrete_source_dndz
        attr_dict["downres_factor_radial"] = 1 / self.upres_radial
        attr_dict["downres_factor_transverse"] = 1 / self.upres_transverse
        highres_sim = self.highres_sim if self.highres_sim is not None else 1
        attr_dict["kmax"] = self.ps.kmax * highres_sim
        attr_dict["num_kpoints"] = self.ps.num_kpoints * highres_sim
        return attr_dict

    def get_arg_list_for_parallel_null(
        self,
        seed_list,
        return_power_3d=False,
        return_power_1d=False,
        multipole_ells=None,
    ):
        """
        Generate a list of arguments for parallelisation of the null test runs.
        This list is then used for ``pool.starmap``.

        Parameters
        ----------
            seed_list: list
                The list of seeds for the mock instances.
            return_power_3d: bool, default False
                Whether to return the 3D power spectrum of the null test.
            return_power_1d: bool, default False
                Whether to return the 1D power spectrum of the null test.
                Note that for null test, the result itself is the 1D power, so this
                is a dummy argument to keep consistency with
                ``cross`` and ``auto`` runs.
            multipole_ells: list, default None
                Accepted for the same call signature as the auto and cross
                argument lists. The null test does not use it.

        Returns
        -------
            arg_list: list
                The list of arguments for the parallelisation.
        """
        arg_list = []
        for seed in seed_list:
            mock_attr_dict = self.get_mock_instance_attr_dict(seed)
            arg_list.append(
                (
                    mock_attr_dict,
                    self.ps.field_1,
                    self.ps.downres_factor_radial,
                    self.ps.downres_factor_transverse,
                    self.ps.weights_field_1,
                    self.ps.weights_grid_1,
                    self.ps.weights_field_2,
                    self.ps.weights_grid_2,
                    self.ps.k1dweights,
                    return_power_3d,
                    self.unmask_during_mock,
                    self.ps.ra_range,
                    self.ps.dec_range,
                    self.discrete_source_dndz,
                )
            )
        return arg_list

    def get_arg_list_for_parallel_cross(
        self,
        seed_list,
        return_power_3d=False,
        return_power_1d=False,
        multipole_ells=None,
    ):
        """
        Generate a list of arguments for parallelisation of the cross-correlation runs
        (i.e. the transfer function is calculated between mock HI and mock galaxy).
        This list is then used for ``pool.starmap``.

        Parameters
        ----------
            seed_list: list
                The list of seeds for the mock instances.
            return_power_3d: bool, default False
                Whether to return the 3D power spectrum of the cross-correlation.
            return_power_1d: bool, default False
                Whether to return the 1D power spectrum of the cross-correlation.
            multipole_ells: list, default None
                Multipoles passed through to the worker. ``None`` is the monopole.

        Returns
        -------
            arg_list: list
                The list of arguments for the parallelisation.
        """
        if self.construct_fkp_mock and not getattr(
            self.ps, "field_2_has_random", False
        ):
            raise ValueError(
                "construct_fkp_mock=True requires ps.field_2_has_random (i.e. "
                "ps.grid_gal_to_field(construct_fkp=True) was already called "
                "on the real data) so ps.field_2_R is defined."
            )
        cleaned_data = self.get_cleaned_data()
        arg_list = []
        for seed in seed_list:
            mock_attr_dict = self.get_mock_instance_attr_dict(seed)
            arg_list.append(
                (
                    mock_attr_dict,
                    self.ps.downres_factor_radial,
                    self.ps.downres_factor_transverse,
                    self.ps.weights_field_1,
                    self.ps.weights_grid_1,
                    self.ps.weights_field_2,
                    self.ps.weights_grid_2,
                    self.ps.k1dweights,
                    self.N_fg,
                    self.pca_map_weights,
                    self.mean_center_map,
                    self.R_mat,
                    self.uncleaned_data,
                    return_power_3d,
                    return_power_1d,
                    self.unmask_during_mock,
                    self.ps.ra_range,
                    self.ps.dec_range,
                    self.discrete_source_dndz,
                    self.project_combined,
                    multipole_ells,
                    self.mock_directory,
                    self.convolve_loaded_mock,
                    self.construct_fkp_mock,
                    (
                        getattr(self.ps, "field_2_R", None)
                        if self.construct_fkp_mock
                        else None
                    ),
                    self.mock_dilution,
                    self.gal_cat,
                    self.hi_stem,
                    self.gal_stem,
                    cleaned_data,
                )
            )
        return arg_list

    def get_arg_list_for_parallel_auto(
        self,
        seed_list,
        return_power_3d=False,
        return_power_1d=False,
        multipole_ells=None,
    ):
        """
        Generate a list of arguments for parallelisation of the auto-correlation runs
        (i.e. the transfer function is calculated between cleaned mock HI and original mock HI).
        This list is then used for ``pool.starmap``.

        Parameters
        ----------
            seed_list: list
                The list of seeds for the mock instances.
            return_power_3d: bool, default False
                Whether to return the 3D power spectrum of the auto-correlation.
            return_power_1d: bool, default False
                Whether to return the 1D power spectrum of the auto-correlation.
            multipole_ells: list, default None
                Multipoles passed through to the worker. ``None`` is the monopole.

        Returns
        -------
            arg_list: list
                The list of arguments for the parallelisation.
        """
        cleaned_data = self.get_cleaned_data()
        arg_list = []
        for seed in seed_list:
            mock_attr_dict = self.get_mock_instance_attr_dict(seed)
            arg_list.append(
                (
                    mock_attr_dict,
                    self.ps.downres_factor_radial,
                    self.ps.downres_factor_transverse,
                    self.ps.weights_field_1,
                    self.ps.weights_grid_1,
                    self.ps.k1dweights,
                    self.N_fg,
                    self.pca_map_weights,
                    self.mean_center_map,
                    self.R_mat,
                    self.uncleaned_data,
                    return_power_3d,
                    return_power_1d,
                    self.unmask_during_mock,
                    self.ps.ra_range,
                    self.ps.dec_range,
                    self.project_combined,
                    multipole_ells,
                    self.mock_directory,
                    self.convolve_loaded_mock,
                    self.hi_stem,
                    self.gal_stem,
                    cleaned_data,
                )
            )
        return arg_list

    def run(
        self,
        seed_list,
        type="cross",
        return_power_3d=False,
        return_power_1d=False,
        multipole_ells=None,
    ):
        """
        Run the transfer function calculation.

        Note that, ``run`` automatically uses a parallel pool to loop over the ``seed_list``.
        If you believe the parallel behaviour is not as expected,
        you can manually extract the argument list and map the function yourself.
        For example:
        .. code-block:: python

        >>> tf = TransferFunction(ps, N_fg=3)
        >>> tf1d_arr = tf.run(range(10), type="auto")

        is the same as:
        .. code-block:: python

        >>> tf = TransferFunction(ps, N_fg=3)
        >>> arg_list = tf.get_arg_list_for_parallel_auto(range(10))
        >>> tf1d_arr = []
        >>> with Pool(tf.num_process) as pool:
        >>>     for result_i in pool.starmap(run_tf_calculation_auto, arg_list):
        >>>         tf1d_arr.append(result_i)



        Parameters
        ----------
            seed_list: list
                The list of seeds for the mock instances.
            type: str, default "cross"
                The type of transfer function calculation to run.
                Can be "cross", "auto", or "null".
            return_power_3d: bool, default False
                Whether to return the 3D power spectrum of the transfer function.
            return_power_1d: bool, default False
                Whether to return the 1D power spectrum of the transfer function.
            multipole_ells: list, default None
                Multipoles to compute. ``None`` is the monopole. A single
                multipole is returned as a 1D array. Several multipoles are
                stacked on the first axis.

        Returns
        -------
            results_arr: list
                The list of results for the transfer function calculation, with
                each element being a sublist for the result of one seed.
                The first element of each sublist is the transfer function.
                If ``return_power_3d`` is True, the second element is the 3D power spectrum of the original mock data,
                and the third element is the 3D power spectrum of the cleaned mock data.
                If ``return_power_1d`` is True, the next element is the 1D power spectrum of the original mock data,
                and the next element after that is the 1D power spectrum of the cleaned mock data.
        """
        if type == "cross":
            run_func = run_tf_calculation_cross
        elif type == "auto":
            run_func = run_tf_calculation_auto
        elif type == "null":
            run_func = run_null_test
        else:
            raise ValueError(f"Invalid type: {type}")
        if self.pool == "multiprocessing":
            pool_func = Pool
        elif self.pool == "mpi":
            from mpi4py.futures import MPIPoolExecutor

            pool_func = MPIPoolExecutor
        else:
            raise ValueError(f"Invalid pool: {self.pool}")
        seed_list = list(seed_list)
        if len(seed_list) == 0:
            return []
        arg_func = getattr(self, f"get_arg_list_for_parallel_{type}")
        shared_args = arg_func(
            [seed_list[0]], return_power_3d, return_power_1d, multipole_ells
        )[0]
        with pool_func(
            self.num_process,
            initializer=_init_tf_worker,
            initargs=(run_func, shared_args),
        ) as pool:
            return list(pool.map(_run_tf_worker_for_seed, seed_list))


_WORKER_STATE = {}


def _init_tf_worker(run_func, shared_args):
    """Store seed-independent worker arguments once per worker process."""
    _WORKER_STATE["run_func"] = run_func
    _WORKER_STATE["shared_args"] = shared_args


def _run_tf_worker_for_seed(seed):
    """Run the initialized transfer worker for a single seed."""
    run_func = _WORKER_STATE["run_func"]
    shared_args = _WORKER_STATE["shared_args"]
    mock_attr_dict = dict(shared_args[0])
    mock_attr_dict["seed"] = seed
    return run_func(mock_attr_dict, *shared_args[1:])


def _multipole_ells(multipole_ells):
    """Return the multipoles to bin. ``None`` is the monopole."""
    if multipole_ells is None:
        return (0,)
    ells = tuple(multipole_ells)
    if len(ells) == 0:
        raise ValueError("multipole_ells must contain at least one multipole")
    return ells


def multipole_power_1d(mock, power3d, k1dweights, multipole_ells):
    """
    Bin a 3D power spectrum into one or more multipoles.

    A single multipole is the 1D array returned by ``get_1d_power``.
    Several multipoles are stacked on the first axis.
    """
    ells = _multipole_ells(multipole_ells)
    spectra = []
    for ell in ells:
        power_1d, _, _ = mock.get_1d_power(
            power3d, k1dweights=k1dweights, multipole_ell=ell
        )
        spectra.append(power_1d)
    if len(spectra) == 1:
        return spectra[0]
    return np.stack(spectra, axis=0)


def _compute_cleaned_data(
    uncleaned_data, N_fg, pca_map_weights, mean_center_map, R_mat=None
):
    """Clean ``uncleaned_data`` with ``R_mat`` or its own PCA matrix."""
    if not np.any(uncleaned_data):
        return None
    if R_mat is None:
        return pca_clean(
            np.asarray(uncleaned_data, dtype=float),
            N_fg,
            weights=pca_map_weights,
            mean_center=mean_center_map,
            ignore_nan=True,
        )
    return apply_cleaning_matrix(
        0.0,
        uncleaned_data,
        R_mat,
        pca_map_weights,
        mean_center_map,
        True,
    )


def _resolve_cleaned_data(
    cleaned_data,
    project_combined,
    uncleaned_data,
    N_fg,
    pca_map_weights,
    mean_center_map,
    R_mat,
):
    """Resolve worker ``cleaned_data`` (``"auto"``, array, or ``None``)."""
    if isinstance(cleaned_data, str):
        if cleaned_data != "auto":
            raise ValueError("cleaned_data must be an array, None, or 'auto'")
        if not project_combined:
            return None
        return _compute_cleaned_data(
            uncleaned_data, N_fg, pca_map_weights, mean_center_map, R_mat
        )
    if cleaned_data is not None and not project_combined:
        raise ValueError("cleaned_data requires project_combined=True")
    return cleaned_data


def _weighted_channel_mean(cube, map_weights):
    """Per-channel weighted sky mean, zero for channels with zero total weight.

    Supports both 3D WCS ``(nx, ny, n_freq)`` and 2D HEALPix
    ``(n_pix, n_freq)`` cubes with the frequency axis last.
    """
    cube_arr = np.asarray(cube, dtype=float)
    weights = np.asarray(map_weights, dtype=float)
    spatial_axes = tuple(range(cube_arr.ndim - 1))
    weight_sum = np.sum(weights, axis=spatial_axes)
    weighted_sum = np.sum(weights * cube_arr, axis=spatial_axes)
    return np.divide(
        weighted_sum,
        weight_sum,
        out=np.zeros_like(weight_sum, dtype=float),
        where=weight_sum != 0,
    )


def apply_cleaning_matrix(
    mock_data,
    uncleaned_data,
    cleaning_matrix,
    map_weights,
    mean_center_map,
    project_combined,
):
    """
    Apply a frequency cleaning matrix to a sky cube.

    ``cleaning_matrix`` is applied to the mock cube, or to
    ``uncleaned_data + mock_data`` when ``project_combined`` is True.
    When ``mean_center_map`` is True, the frequency mean of that chosen cube,
    weighted by ``map_weights``, is removed before the matrix is applied.
    Channels with zero total weight are left unshifted (zero mean), and
    ``NaN`` entries are zeroed before projection so flagged channels do not
    propagate ``NaN`` across the cube.

    Supports both 3D WCS ``(nx, ny, n_freq)`` and 2D HEALPix
    ``(n_pix, n_freq)`` cubes.

    Parameters
    ----------
    mock_data: np.ndarray
        Mock sky cube, shape ``(nx, ny, n_freq)`` or ``(n_pix, n_freq)``.
    uncleaned_data: np.ndarray
        Data cube added to the mock when ``project_combined`` is True.
    cleaning_matrix: np.ndarray
        Frequency matrix with shape ``(n_freq, n_freq)``.
    map_weights: np.ndarray
        Weights for the frequency mean, same sky shape as the cube.
    mean_center_map: bool
        Whether to subtract the weighted frequency mean.
    project_combined: bool
        Whether to project the sum of the data and the mock.

    Returns
    -------
    np.ndarray
        Cleaned cube, same shape as input cube.
    """
    array_to_clean = (
        np.asarray(uncleaned_data, dtype=float) + np.asarray(mock_data, dtype=float)
        if project_combined
        else np.asarray(mock_data, dtype=float)
    )
    if np.isnan(array_to_clean).any():
        array_to_clean = np.where(np.isnan(array_to_clean), 0.0, array_to_clean)
    if mean_center_map:
        data_mean = _weighted_channel_mean(array_to_clean, map_weights)
        broadcast = (None,) * (array_to_clean.ndim - 1) + (slice(None),)
        array_to_clean = array_to_clean - data_mean[broadcast]
    return array_to_clean @ np.asarray(cleaning_matrix).T


def _align_loaded_cube_masks(mock):
    """Broadcast the spatial mask and pixel weights onto the loaded cube."""
    shape = mock.data.shape
    sampling = np.asarray(mock.map_has_sampling)
    if sampling.shape != shape:
        if sampling.ndim == 3 and sampling.shape[:2] == shape[:2]:
            spatial = np.any(sampling, axis=-1)
        elif sampling.shape == shape[:2]:
            spatial = np.asarray(sampling, dtype=bool)
        else:
            spatial = np.ones(shape[:2], dtype=bool)
        mock.map_has_sampling = np.broadcast_to(spatial[..., None], shape).copy()
    weights = np.asarray(mock.weights_map_pixel)
    if weights.shape != shape:
        if weights.ndim == 3 and weights.shape[:2] == shape[:2]:
            spatial_weights = np.mean(weights, axis=-1)
        else:
            spatial_weights = np.ones(shape[:2], dtype=float)
        mock.weights_map_pixel = np.broadcast_to(
            spatial_weights[..., None], shape
        ).copy()


def _convolve_loaded_cube(mock):
    """Convolve a loaded HI cube with a per-channel Gaussian primary beam."""
    from .telescope import gaussian_beam, isotropic_beam_profile, weighted_convolution

    sigma = None if mock.sigma_beam_ch is None else np.asarray(mock.sigma_beam_ch)
    n_freq = mock.data.shape[-1]
    if sigma is None or sigma.shape != (n_freq,):
        raise ValueError(
            "sigma_beam_ch must have one value for each loaded frequency channel"
        )
    beam = np.zeros(mock.data.shape, dtype=float)
    for channel, sigma_channel in enumerate(sigma):
        beam[:, :, channel] = isotropic_beam_profile(
            mock.num_pix_x,
            mock.num_pix_y,
            mock.wproj,
            gaussian_beam(float(sigma_channel)),
        )
    weights = np.ones(mock.data.shape, dtype=float)
    convolved, _ = weighted_convolution(mock.data, beam, weights)
    mock.data = convolved


def _galaxy_file_stem(gal_stem="gal_mock_", gal_cat=None):
    """Galaxy filename text between the path prefix and the seed.

    ``gal_cat`` selects ``gal_{gal_cat}_mock_``. With ``gal_cat`` left as
    ``None``, the text is ``gal_stem``. Supplying both with different values
    raises ``ValueError``.
    """
    if gal_cat is None:
        return gal_stem
    tracer_stem = f"gal_{gal_cat}_mock_"
    if gal_stem not in ("gal_mock_", tracer_stem):
        raise ValueError(
            f"gal_cat={gal_cat!r} selects galaxy stem {tracer_stem!r}, "
            f"but gal_stem is {gal_stem!r}"
        )
    return tracer_stem


def load_precomputed_mock(
    mock,
    prefix,
    read_galaxies=True,
    convolve_loaded_mock=False,
    gal_cat=None,
    hi_stem="HI_mock_",
    gal_stem="gal_mock_",
):
    """
    Replace a mock's sky cube with a saved HI map and, optionally, its galaxies.

    The pickle is ``{prefix}{hi_stem}{seed}.pkl`` with ``HImap`` and ``freq``
    in MHz. Channels outside ``mock.nu_min < freq < mock.nu_max`` are dropped,
    ``mock.nu`` is set to the kept frequencies, and the sky mask is rebuilt to
    the cube shape. When ``read_galaxies`` is True, the galaxy file is
    ``{prefix}{stem}{seed}.fits``, where ``stem`` is ``gal_{gal_cat}_mock_``
    when ``gal_cat`` is set and ``gal_stem`` otherwise.
    ``convolve_loaded_mock`` applies the Gaussian primary beam.

    Parameters
    ----------
    mock: MockSimulation
        Mock whose ``seed``, frequency window, and beam width are already set.
    prefix: str
        Path prefix concatenated onto the file names.
    read_galaxies: bool, default True
        Whether to read the galaxy FITS table.
    convolve_loaded_mock: bool, default False
        Whether to convolve the loaded cube with ``sigma_beam_ch``.
    gal_cat: str, default None
        Tracer name. The galaxy file stem is then ``gal_{gal_cat}_mock_``.
    hi_stem: str, default "HI_mock_"
        Filename text between ``prefix`` and the seed for the HI pickle.
    gal_stem: str, default "gal_mock_"
        Filename text between ``prefix`` and the seed for the galaxy FITS table
        when ``gal_cat`` is ``None``.

    Returns
    -------
    MockSimulation
        The same mock, updated in place.
    """
    hi_path = f"{prefix}{hi_stem}{mock.seed}.pkl"
    with open(hi_path, "rb") as handle:
        payload = pickle.load(handle)
    hi_map = np.asarray(payload["HImap"])
    freq_hz = np.asarray(payload["freq"], dtype=float) * 1e6
    keep = (freq_hz > mock.nu_min) & (freq_hz < mock.nu_max)
    if not np.any(keep):
        raise ValueError(
            f"no channels in {hi_path} lie in " f"{mock.nu_min} < freq < {mock.nu_max}"
        )
    mock.data = hi_map[:, :, keep]
    mock.nu = freq_hz[keep]
    _align_loaded_cube_masks(mock)
    if convolve_loaded_mock:
        _convolve_loaded_cube(mock)
    if read_galaxies:
        stem = _galaxy_file_stem(gal_stem, gal_cat)
        mock.gal_file = f"{prefix}{stem}{mock.seed}.fits"
        mock.read_gal_cat()
    return mock


# this must be pickleable inputs for multiprocessing
def run_tf_calculation_cross(
    mock_attr_dict,
    downres_factor_radial,
    downres_factor_transverse,
    weights_field_1,
    weights_grid_1,
    weights_field_2,
    weights_grid_2,
    k_sel_3d_to_1d,
    N_fg,
    pca_map_weights,
    mean_center_map,
    R_mat=None,
    uncleaned_data=0.0,
    return_power_3d=False,
    return_power_1d=False,
    unmask_during_mock=False,
    ra_range=None,
    dec_range=None,
    discrete_source_dndz=None,
    project_combined=True,
    multipole_ells=None,
    mock_directory=None,
    convolve_loaded_mock=False,
    construct_fkp_mock=False,
    random_counts_2=None,
    mock_dilution=None,
    gal_cat=None,
    hi_stem="HI_mock_",
    gal_stem="gal_mock_",
    cleaned_data="auto",
    *,
    projection_matrix=None,
    gridding_matrix=None,
    beam_fft=None,
    lognormal_kernel=None,
):
    """
    Run the transfer function calculation by calculating the ratio of the 1D cross-power spectrum of
    the cleaned mock HI data x mock galaxy data to the 1D cross-power spectrum of the original mock HI data x mock galaxy data.

    Parameters
    ----------
        mock_attr_dict: dict
            The attribute dictionary to initialize the mock instance.
        downres_factor_radial: float
            The downres factor for the radial direction for gridding the map data.
        downres_factor_transverse: float
            The downres factor for the transverse direction for gridding the map data.
        weights_field_1: np.ndarray
            The field-level weights for the field 1.
        weights_grid_1: np.ndarray
            The grid-level weights for the field 1.
        weights_field_2: np.ndarray
            The field-level weights for the field 2.
        weights_grid_2: np.ndarray
            The grid-level weights for the field 2.
        k_sel_3d_to_1d: np.ndarray
            The weights for averaging the 3D power spectrum k-modes to 1D power spectrum.
        N_fg: int
            The number of foreground components to clean.
        pca_map_weights: np.ndarray
            The weights for the mean centering and covariance matrix calculation during PCA.
        mean_center_map: bool
            Whether to mean-center the map before PCA cleaning.
        R_mat: np.ndarray, default None
            The PCA matrix to clean the map.
            If not provided, it will be calculated by injecting the original mock HI data into the data map.
            If provided, no PCA eigendecomposition is performed and this matrix is applied directly
            (still to ``uncleaned_data + mock`` when ``project_combined=True``).
        uncleaned_data: np.ndarray, default 0.0
            The uncleaned data map.
        return_power_3d: bool, default False
            Whether to return the 3D power spectrum of the mock results, including the uncleaned and cleaned data.
        return_power_1d: bool, default False
            Whether to return the 1D power spectrum of the mock results, including the uncleaned and cleaned data.
        unmask_during_mock: bool, default False
            Whether to unmask the wcs during the mock simulation.
            If True, the survey area will be unmasked during the mock simulation, and then masked again after mock HI is generated.
            This is useful for mitigating edge effects and when box buffer is small.
            For a large patch with a wide z-range, it is recommended to set this to True,
            otherwise the mock HI map may contain nan and cause errors.
        ra_range: tuple, default None
            The range of the RA in the sky map. Map and galaxy will be trimmed to this range.
        dec_range: tuple, default None
            The range of the Dec in the sky map. Map and galaxy will be trimmed to this range.
        discrete_source_dndz: list or function, default None
            The redshift distribution of the discrete tracer sources.
            Must be a function of redshift.
            Note that the overall number of discrete sources is set to ``ps.ra_gal.size``
            or ``ps.num_discrete_source``, so
            only the shape of the dndz is used, not the normalization.
            If a list is provided, the first element is the redshift array, and the second element is the dndz array,
            and a 1D linear interpolation is used to get the dndz function.
        project_combined: bool, default True
            If True, apply the cleaning matrix to ``uncleaned_data + mock``.
            See :class:`meer21cm.transfer.TransferFunction`.
        multipole_ells: sequence, default None
            Multipoles to bin. ``None`` is the monopole. One multipole is a 1D
            array. Several are stacked on the first axis.
        mock_directory: str, default None
            Prefix for ``{hi_stem}{seed}.pkl`` and ``{gal_stem}{seed}.fits``.
            ``None`` generates the mock in this function.
        convolve_loaded_mock: bool, default False
            Convolve a loaded HI cube with the Gaussian primary beam.
        construct_fkp_mock: bool, default False
            Build ``F_mock = D_mock - alpha_mock * R`` for the mock galaxies
            instead of stamping ``weights_field_2``/``weights_grid_2``
            unchanged onto the mock's raw painted counts. See
            :class:`meer21cm.transfer.TransferFunction`.
        random_counts_2: np.ndarray, default None
            Painted random counts ``R`` (``ps.field_2_R``), reused for every
            mock. Required when ``construct_fkp_mock`` is True.
        mock_dilution: np.ndarray, default None
            See :class:`meer21cm.transfer.TransferFunction`. Applied to the
            mock HI field after beam convolution, before injection into
            ``uncleaned_data``; divided back out of the cleaned mock before
            the transfer function ratio is taken. ``None`` is a no-op.
        gal_cat: str, default None
            Tracer name. The galaxy file stem is then ``gal_{gal_cat}_mock_``.
            See :class:`meer21cm.transfer.TransferFunction`.
        hi_stem: str, default "HI_mock_"
            Filename text between ``mock_directory`` and the seed for the HI pickle.
        gal_stem: str, default "gal_mock_"
            Filename text between ``mock_directory`` and the seed for the galaxy
            table when ``gal_cat`` is ``None``.
        cleaned_data: np.ndarray, "auto", or None, default "auto"
            ``uncleaned_data`` cleaned with its own PCA matrix (or ``R_mat``).
            When ``"auto"`` (default, matching ``TransferFunction``), it is
            computed from ``uncleaned_data`` whenever ``project_combined=True``
            and ``uncleaned_data`` is non-zero; pass a precomputed cube to
            reuse it across seeds, or ``None`` to disable subtraction. Passing
            an array with ``project_combined=False`` raises ``ValueError``.
            See ``subtract_cleaned_data`` in
            :class:`meer21cm.transfer.TransferFunction`.
    Returns
    -------
        result: list
            The list of results, including the transfer function, the 3D power spectrum of the uncleaned and cleaned data, and the 1D power spectrum of the uncleaned and cleaned data.
    """
    cleaned_data = _resolve_cleaned_data(
        cleaned_data,
        project_combined,
        uncleaned_data,
        N_fg,
        pca_map_weights,
        mean_center_map,
        R_mat,
    )
    mock = MockSimulation(**mock_attr_dict)
    if mock_directory is None:
        if not isinstance(discrete_source_dndz, Callable):
            discrete_source_dndz = interp1d(
                discrete_source_dndz[0],
                discrete_source_dndz[1],
                kind="linear",
                bounds_error=False,
                fill_value=0,
            )
        mock.discrete_source_dndz = discrete_source_dndz
        if unmask_during_mock:
            W_HI_mock = mock.W_HI.copy()
            w_HI_mock = mock.w_HI.copy()
            mock.W_HI = np.ones_like(mock.W_HI)
            mock.w_HI = np.ones_like(mock.w_HI)
        if lognormal_kernel is not None and mock.density == "lognormal":
            mock.get_enclosing_box()
            k_key = (
                "rsd",
                float(mock.tracer_bias_1),
                float(mock.sigma_v_1),
                float(mock.sigma_z_1),
                mock.real_dtype,
            )
            mock.lognormal_kernel_cache[k_key] = lognormal_kernel
        mock.data = mock.propagate_mock_field_to_data(
            mock.mock_tracer_field_1,
            projection_matrix=projection_matrix,
            beam_fft=beam_fft,
        )
        mock.propagate_mock_tracer_to_gal_cat()
        if unmask_during_mock:
            mock.W_HI = W_HI_mock
            mock.w_HI = w_HI_mock
            mock.data[mock.W_HI == 0] = 0

    else:
        load_precomputed_mock(
            mock,
            mock_directory,
            read_galaxies=True,
            convolve_loaded_mock=convolve_loaded_mock,
            gal_cat=gal_cat,
            hi_stem=hi_stem,
            gal_stem=gal_stem,
        )

    mock.ra_range = ra_range
    mock.dec_range = dec_range
    mock.trim_map_to_range()
    mock.trim_gal_to_range()
    mock.downres_factor_radial = downres_factor_radial
    mock.downres_factor_transverse = downres_factor_transverse
    mock.get_enclosing_box()
    mock_map_rg, _, _ = mock.grid_data_to_field(gridding_matrix=gridding_matrix)
    mockgal_map_rg, _, _ = mock.grid_gal_to_field()
    mock.field_1 = mock_map_rg
    mock.weights_field_1 = weights_field_1
    mock.weights_grid_1 = weights_grid_1
    if construct_fkp_mock:
        # F_mock = D_mock - alpha_mock*R via the same assembly
        # grid_gal_to_field(construct_fkp=True) uses, but with R reused
        # unchanged from the real survey (random_counts_2 = ps.field_2_R)
        # instead of painted fresh -- only D_mock, and hence alpha_mock,
        # differ seed to seed. weights_grid_2 is the parent's taper/
        # footprint template (not the FKP amplitude), baked in directly.
        mock.set_fkp_field_from_counts(
            mockgal_map_rg, random_counts_2, weights_grid_2_template=weights_grid_2
        )
    else:
        mock.field_2 = mockgal_map_rg
        mock.weights_field_2 = weights_field_2
        mock.weights_grid_2 = weights_grid_2

    pmock_1d_cross = multipole_power_1d(
        mock, mock.cross_power_3d, k_sel_3d_to_1d, multipole_ells
    )
    if return_power_3d:
        power_3d_uncleaned = mock.cross_power_3d
    # mock_dilution applied here, after the mock's own (undiluted) reference
    # power above -- the transfer function denominator stays the true, clean
    # HI signal. The dilution only affects the copy injected into
    # uncleaned_data and cleaned below, mimicking how a real HI signal would
    # have looked after block combination. See TransferFunction's docstring.
    if mock_dilution is not None:
        dilution = np.asarray(mock_dilution, dtype=float)
        valid_dilution = np.isfinite(dilution) & (dilution != 0)
        mock.data = mock.data * np.where(valid_dilution, dilution, 0.0)
    if R_mat is None and project_combined:
        map_to_clean = np.asarray(uncleaned_data, dtype=float) + np.asarray(
            mock.data, dtype=float
        )
        mock.data = pca_clean(
            map_to_clean,
            N_fg,
            weights=pca_map_weights,
            mean_center=mean_center_map,
            ignore_nan=True,
        )
    else:
        cleaning_matrix = R_mat
        if cleaning_matrix is None:
            map_to_clean = np.asarray(uncleaned_data, dtype=float) + np.asarray(
                mock.data, dtype=float
            )
            cleaning_matrix = get_pca_matrix(
                map_to_clean, N_fg, pca_map_weights, mean_center_map
            )
        mock.data = apply_cleaning_matrix(
            mock.data,
            uncleaned_data,
            cleaning_matrix,
            pca_map_weights,
            mean_center_map,
            project_combined,
        )
    if cleaned_data is not None:
        mock.data = mock.data - cleaned_data
    if mock_dilution is not None:
        # Undo the dilution on the cleaned output, mirroring the hit_nomask/
        # hit rescale applied to the real cleaned data.
        mock.data = np.divide(
            mock.data,
            dilution,
            out=np.zeros_like(mock.data, dtype=float),
            where=valid_dilution,
        )
    mock_map_rg, _, _ = mock.grid_data_to_field(gridding_matrix=gridding_matrix)
    mock.field_1 = mock_map_rg
    mock.weights_field_1 = weights_field_1
    mock.weights_grid_1 = weights_grid_1
    pmock_1d_cross_cleaned = multipole_power_1d(
        mock, mock.cross_power_3d, k_sel_3d_to_1d, multipole_ells
    )
    tf_1d_i = np.asarray(pmock_1d_cross_cleaned) / np.asarray(pmock_1d_cross)
    result = [tf_1d_i]
    if return_power_3d:
        result.append(power_3d_uncleaned)
        result.append(mock.cross_power_3d)
    if return_power_1d:
        result.append(pmock_1d_cross)
        result.append(pmock_1d_cross_cleaned)
    return result


def run_tf_calculation_auto(
    mock_attr_dict,
    downres_factor_radial,
    downres_factor_transverse,
    weights_field_1,
    weights_grid_1,
    k_sel_3d_to_1d,
    N_fg,
    pca_map_weights,
    mean_center_map,
    R_mat=None,
    uncleaned_data=0.0,
    return_power_3d=False,
    return_power_1d=False,
    unmask_during_mock=False,
    ra_range=None,
    dec_range=None,
    project_combined=True,
    multipole_ells=None,
    mock_directory=None,
    convolve_loaded_mock=False,
    hi_stem="HI_mock_",
    gal_stem="gal_mock_",
    cleaned_data="auto",
    *,
    projection_matrix=None,
    gridding_matrix=None,
    beam_fft=None,
    lognormal_kernel=None,
):
    """
    Run the transfer function calculation by calculating the ratio between the 1D power spectrum of
    cleaned mock HI data x original mock HI data to the 1D power spectrum of the original mock HI data x original mock HI data.

    Parameters
    ----------
        mock_attr_dict: dict
            The attribute dictionary to initialize the mock instance.
        downres_factor_radial: float
            The downres factor for the radial direction for gridding the map data.
        downres_factor_transverse: float
            The downres factor for the transverse direction for gridding the map data.
        weights_field_1: np.ndarray
            The field-level weights for the field 1.
        weights_grid_1: np.ndarray
            The grid-level weights for the field 1.
        k_sel_3d_to_1d: np.ndarray
            The weights for averaging the 3D power spectrum k-modes to 1D power spectrum.
        N_fg: int
            The number of foreground components to clean.
        pca_map_weights: np.ndarray
            The weights for the mean centering and covariance matrix calculation during PCA.
        mean_center_map: bool
            Whether to mean-center the map before PCA cleaning.
        R_mat: np.ndarray, default None
            The PCA matrix to clean the map.
            If not provided, it will be calculated by injecting the original mock HI data into the data map.
            If provided, no PCA eigendecomposition is performed and this matrix is applied directly
            (still to ``uncleaned_data + mock`` when ``project_combined=True``).
        uncleaned_data: np.ndarray, default 0.0
            The uncleaned data map.
        return_power_3d: bool, default False
            Whether to return the 3D power spectrum of the mock results, including the uncleaned and cleaned data.
        return_power_1d: bool, default False
            Whether to return the 1D power spectrum of the mock results, including the uncleaned and cleaned data.
        unmask_during_mock: bool, default False
            Whether to unmask the wcs during the mock simulation.
            If True, the survey area will be unmasked during the mock simulation, and then masked again after mock HI is generated.
            This is useful for mitigating edge effects and when box buffer is small.
            For a large patch with a wide z-range, it is recommended to set this to True,
            otherwise the mock HI map may contain nan and cause errors.
        ra_range: tuple, default None
            The range of the RA in the sky map. Map and galaxy will be trimmed to this range.
        dec_range: tuple, default None
            The range of the Dec in the sky map. Map and galaxy will be trimmed to this range.
        project_combined: bool, default True
            If True, apply the cleaning matrix to ``uncleaned_data + mock``.
            See :class:`meer21cm.transfer.TransferFunction`.
        multipole_ells: sequence, default None
            Multipoles to bin. ``None`` is the monopole. One multipole is a 1D
            array. Several are stacked on the first axis.
        mock_directory: str, default None
            Prefix for ``{hi_stem}{seed}.pkl``. ``None`` generates the mock here.
            The galaxy file is not read on this path.
        convolve_loaded_mock: bool, default False
            Convolve a loaded HI cube with the Gaussian primary beam.
        hi_stem: str, default "HI_mock_"
            Filename text between ``mock_directory`` and the seed for the HI pickle.
        gal_stem: str, default "gal_mock_"
            Filename text between ``mock_directory`` and the seed for the galaxy
            table. The galaxy file is not read on this path.
        cleaned_data: np.ndarray, "auto", or None, default "auto"
            ``uncleaned_data`` cleaned with its own PCA matrix (or ``R_mat``).
            When ``"auto"`` (default, matching ``TransferFunction``), it is
            computed from ``uncleaned_data`` whenever ``project_combined=True``
            and ``uncleaned_data`` is non-zero; pass a precomputed cube to
            reuse it across seeds, or ``None`` to disable subtraction. Passing
            an array with ``project_combined=False`` raises ``ValueError``.
            See ``subtract_cleaned_data`` in
            :class:`meer21cm.transfer.TransferFunction`.
    Returns
    -------
        result: list
            The list of results, including the transfer function, the 3D power spectrum of the uncleaned and cleaned data, and the 1D power spectrum of the uncleaned and cleaned data.
    """
    cleaned_data = _resolve_cleaned_data(
        cleaned_data,
        project_combined,
        uncleaned_data,
        N_fg,
        pca_map_weights,
        mean_center_map,
        R_mat,
    )
    mock = MockSimulation(**mock_attr_dict)
    if mock_directory is None:
        if unmask_during_mock:
            W_HI_mock = mock.W_HI.copy()
            w_HI_mock = mock.w_HI.copy()
            mock.W_HI = np.ones_like(mock.W_HI)
            mock.w_HI = np.ones_like(mock.w_HI)
        if lognormal_kernel is not None and mock.density == "lognormal":
            mock.get_enclosing_box()
            k_key = (
                "rsd",
                float(mock.tracer_bias_1),
                float(mock.sigma_v_1),
                float(mock.sigma_z_1),
                mock.real_dtype,
            )
            mock.lognormal_kernel_cache[k_key] = lognormal_kernel
        mock.data = mock.propagate_mock_field_to_data(
            mock.mock_tracer_field_1,
            projection_matrix=projection_matrix,
            beam_fft=beam_fft,
        )
        if unmask_during_mock:
            mock.W_HI = W_HI_mock
            mock.w_HI = w_HI_mock
            mock.data[mock.W_HI == 0] = 0
    else:
        load_precomputed_mock(
            mock,
            mock_directory,
            read_galaxies=False,
            convolve_loaded_mock=convolve_loaded_mock,
            hi_stem=hi_stem,
            gal_stem=gal_stem,
        )
    mock.ra_range = ra_range
    mock.dec_range = dec_range
    mock.trim_map_to_range()
    mock.downres_factor_radial = downres_factor_radial
    mock.downres_factor_transverse = downres_factor_transverse
    mock.get_enclosing_box()
    mock_map_rg_before, _, _ = mock.grid_data_to_field(gridding_matrix=gridding_matrix)
    mock.field_1 = mock_map_rg_before
    mock.weights_field_1 = weights_field_1
    mock.weights_grid_1 = weights_grid_1
    pmock_1d_before = multipole_power_1d(
        mock, mock.auto_power_3d_1, k_sel_3d_to_1d, multipole_ells
    )
    if return_power_3d:
        power_3d_uncleaned = mock.auto_power_3d_1
    if R_mat is None and project_combined:
        map_to_clean = np.asarray(uncleaned_data, dtype=float) + np.asarray(
            mock.data, dtype=float
        )
        cleaned = pca_clean(
            map_to_clean,
            N_fg,
            weights=pca_map_weights,
            mean_center=mean_center_map,
            ignore_nan=True,
        )
        if cleaned_data is not None:
            cleaned = cleaned - cleaned_data
    else:
        cleaning_matrix = R_mat
        if cleaning_matrix is None:
            map_to_clean = np.asarray(uncleaned_data, dtype=float) + np.asarray(
                mock.data, dtype=float
            )
            cleaning_matrix = get_pca_matrix(
                map_to_clean, N_fg, pca_map_weights, mean_center_map
            )
        if mean_center_map and not project_combined:
            # Flat-sky gridding aliases field_1 with this map. Subtract in place so
            # the cross against the cleaned cube uses the mean-centered mock.
            data_mean = _weighted_channel_mean(mock.data, pca_map_weights)
            mock.data -= data_mean[None, None, :]
            cleaned = mock.data @ np.asarray(cleaning_matrix).T
        else:
            cleaned = apply_cleaning_matrix(
                mock.data,
                uncleaned_data,
                cleaning_matrix,
                pca_map_weights,
                mean_center_map,
                project_combined,
            )
            if cleaned_data is not None:
                cleaned = cleaned - cleaned_data
    mock.data = cleaned
    mock_map_rg_cleaned, _, _ = mock.grid_data_to_field(gridding_matrix=gridding_matrix)
    mock.field_1 = mock_map_rg_before
    mock.weights_field_1 = weights_field_1
    mock.weights_grid_1 = weights_grid_1
    mock.field_2 = mock_map_rg_cleaned
    mock.weights_field_2 = weights_field_1
    mock.weights_grid_2 = weights_grid_1
    mock.unitless_2 = False
    mock.mean_center_2 = False
    pmock_1d_cross_cleaned = multipole_power_1d(
        mock, mock.cross_power_3d, k_sel_3d_to_1d, multipole_ells
    )
    tf_1d_i = np.asarray(pmock_1d_cross_cleaned) / np.asarray(pmock_1d_before)
    result = [tf_1d_i]
    if return_power_3d:
        result.append(power_3d_uncleaned)
        result.append(mock.cross_power_3d)
    if return_power_1d:
        result.append(pmock_1d_before)
        result.append(pmock_1d_cross_cleaned)
    return result


def run_null_test(
    mock_attr_dict,
    hi_map_rg,
    downres_factor_radial,
    downres_factor_transverse,
    weights_field_1,
    weights_grid_1,
    weights_field_2,
    weights_grid_2,
    k_sel_3d_to_1d,
    return_power_3d=False,
    unmask_during_mock=False,
    ra_range=None,
    dec_range=None,
    discrete_source_dndz=None,
):
    """
    Run null test realisations by calculating the 1D cross-power spectrum of the mock galaxy x data map.

    Parameters
    ----------
        mock_attr_dict: dict
            The attribute dictionary to initialize the mock instance.
        hi_map_rg: np.ndarray
            The HI data map.
        downres_factor_radial: float
            The downres factor for the radial direction for gridding the map data.
        downres_factor_transverse: float
            The downres factor for the transverse direction for gridding the map data.
        weights_field_1: np.ndarray
            The field-level weights for the field 1.
        weights_grid_1: np.ndarray
            The grid-level weights for the field 1.
        weights_field_2: np.ndarray
            The field-level weights for the field 2.
        weights_grid_2: np.ndarray
            The grid-level weights for the field 2.
        k_sel_3d_to_1d: np.ndarray
            The weights for averaging the 3D power spectrum k-modes to 1D power spectrum.
        return_power_3d: bool, default False
            Whether to return the 3D power spectrum of the mock results.
        unmask_during_mock: bool, default False
            Whether to unmask the wcs during the mock simulation.
            If True, the survey area will be unmasked during the mock simulation, and then masked again after mock HI is generated.
            This is useful for mitigating edge effects and when box buffer is small.
            For a large patch with a wide z-range, it is recommended to set this to True,
            otherwise the mock HI map may contain nan and cause errors.
        ra_range: tuple, default None
            The range of the RA in the sky map. Map and galaxy will be trimmed to this range.
        dec_range: tuple, default None
            The range of the Dec in the sky map. Map and galaxy will be trimmed to this range.
        discrete_source_dndz: list or function, default None
            The redshift distribution of the discrete tracer sources.
            Must be a function of redshift.
            Note that the overall number of discrete sources is set to ``ps.ra_gal.size``
            or ``ps.num_discrete_source``, so
            only the shape of the dndz is used, not the normalization.
            If a list is provided, the first element is the redshift array, and the second element is the dndz array,
            and a 1D linear interpolation is used to get the dndz function.
    Returns
    -------
        result: list
            The list of results, including the 1D cross-power spectrum of the mock galaxy x data map.
            If ``return_power_3d`` is True, the second element is the 3D power spectrum of the mock results.
    """
    mock = MockSimulation(**mock_attr_dict)
    if not isinstance(discrete_source_dndz, Callable):
        discrete_source_dndz = interp1d(
            discrete_source_dndz[0],
            discrete_source_dndz[1],
            kind="linear",
            bounds_error=False,
            fill_value=0,
        )
    mock.discrete_source_dndz = discrete_source_dndz
    if unmask_during_mock:
        W_HI_mock = mock.W_HI.copy()
        w_HI_mock = mock.w_HI.copy()
        mock.W_HI = np.ones_like(mock.W_HI)
        mock.w_HI = np.ones_like(mock.w_HI)
    mock.propagate_mock_tracer_to_gal_cat()
    if unmask_during_mock:
        mock.W_HI = W_HI_mock
        mock.w_HI = w_HI_mock
    mock.ra_range = ra_range
    mock.dec_range = dec_range
    mock.trim_map_to_range()
    mock.trim_gal_to_range()
    mock.downres_factor_radial = downres_factor_radial
    mock.downres_factor_transverse = downres_factor_transverse
    mock.get_enclosing_box()
    mockgal_map_rg, _, _ = mock.grid_gal_to_field()
    mock.field_1 = hi_map_rg
    mock.weights_field_1 = weights_field_1
    mock.weights_grid_1 = weights_grid_1
    mock.field_2 = mockgal_map_rg
    mock.weights_field_2 = weights_field_2
    mock.weights_grid_2 = weights_grid_2
    pmock_1d_cross, _, _ = mock.get_1d_power(
        mock.cross_power_3d, k1dweights=k_sel_3d_to_1d
    )
    result = [pmock_1d_cross]
    if return_power_3d:
        result.append(mock.cross_power_3d)
    return result


def radial_transfer(
    k: ArrayLike,
    chi_u: ArrayLike,
    dchi_u: float,
    chi_ch: ArrayLike | None = None,
    dchi_ch: ArrayLike | None = None,
    dchi_vox: float | None = None,
    taper: bool | Callable[[int], ArrayLike] = True,
    clean_matrix: ArrayLike | None = None,
) -> NDArray[np.floating]:
    r"""
    One-dimensional radial transfer :math:`|T(k)|^2` of the map-making chain.

    Functional form of :class:`RadialTransferFunction`; see that class for the
    operator description.  Returns an array with the shape of ``k``.
    """
    return RadialTransferFunction(
        chi_u,
        dchi_u,
        chi_ch=chi_ch,
        dchi_ch=dchi_ch,
        dchi_vox=dchi_vox,
        taper=taper,
        clean_matrix=clean_matrix,
    ).transfer(k)


def paint_galaxy_fkp_cube(
    ra: ArrayLike,
    dec: ArrayLike,
    redshift: ArrayLike,
    wproj,
    nu: ArrayLike,
    shape: tuple[int, int, int],
    *,
    weights: ArrayLike | None = None,
    random_counts: ArrayLike | None = None,
    centre_pixels: bool = True,
) -> NDArray[np.floating]:
    r"""
    Paint a galaxy catalogue onto a 3D WCS sky cube and optionally subtract randoms.

    Computes the weighted galaxy count cube :math:`D_m` using nearest-grid-point
    assignment matching :class:`meer21cm.stack.Stacking`, and when
    ``random_counts`` :math:`R` is provided returns the footprint-matched
    fluctuation cube

    .. math::

        g_m = D_m - \alpha_m\, R,
        \qquad
        \alpha_m = \frac{\sum D_m}{\sum R}.

    Parameters
    ----------
    ra, dec, redshift : ArrayLike
        Galaxy sky coordinates in degrees and redshifts.
    wproj : astropy.wcs.WCS
        WCS projection of the target sky cube.
    nu : ArrayLike
        Channel centre frequencies in Hz.
    shape : tuple of int
        Target cube shape ``(nx, ny, n_ch)``.
    weights : ArrayLike, optional
        Per-galaxy weights. Uniform weights if ``None``.
    random_counts : ArrayLike, optional
        Pre-painted random count cube :math:`R` of shape ``shape`` (reused
        across mock realisations).
    centre_pixels : bool, default True
        Match :attr:`meer21cm.stack.Stacking.centre_pixels`.

    Returns
    -------
    cube : NDArray[np.floating]
        Painted count cube :math:`D_m` or random-subtracted cube :math:`g_m`,
        shape ``shape``.
    """
    from .stack import paint_sky_counts, sky_mesh_positions

    ra_arr = np.asarray(ra, dtype=float).ravel()
    dec_arr = np.asarray(dec, dtype=float).ravel()
    z_arr = np.asarray(redshift, dtype=float).ravel()
    positions, inside = sky_mesh_positions(
        ra_arr,
        dec_arr,
        z_arr,
        wproj,
        nu,
        shape,
        centre_pixels=centre_pixels,
    )
    if weights is None:
        mass = np.ones(ra_arr.size, dtype=float)[inside]
    else:
        mass = np.asarray(weights, dtype=float).ravel()[inside]
    counts = paint_sky_counts(positions, shape, mass=mass)
    if random_counts is None:
        return counts
    rand_arr = np.asarray(random_counts, dtype=float)
    if rand_arr.shape != tuple(shape):
        raise ValueError(
            f"random_counts shape {rand_arr.shape} does not match cube shape {tuple(shape)}"
        )
    r_sum = float(np.sum(rand_arr))
    if r_sum <= 0.0:
        return counts
    alpha = float(np.sum(counts)) / r_sum
    return counts - alpha * rand_arr


def radial_cleaning_transfer(
    mock_data: ArrayLike,
    chi_u: ArrayLike,
    dchi_u: float,
    kpar_edges: ArrayLike,
    *,
    mock_data_2: ArrayLike | None = None,
    chi_ch: ArrayLike | None = None,
    dchi_ch: ArrayLike | None = None,
    dchi_vox: float | None = None,
    taper: bool | Callable[[int], ArrayLike] = True,
    N_fg: int | None = None,
    R_mat: ArrayLike | None = None,
    uncleaned_data: ArrayLike | None = None,
    pca_map_weights: ArrayLike | None = None,
    map_weights: ArrayLike | None = None,
    mean_center_map: bool = True,
    project_combined: bool = True,
    subtract_cleaned_data: bool = True,
    mock_dilution: ArrayLike | None = None,
    mock_amplitude: float = 1.0,
    sightline_weights: ArrayLike | None = None,
    include_geometric: bool = True,
    return_power_1d: bool = False,
    cleaned_data: ArrayLike | str | None = "auto",
):
    r"""
    Numerical radial transfer function from mock injection into a sky cube.

    Convenience functional interface to
    :meth:`RadialTransferFunction.measure_mock_transfer`. By default
    (matching :class:`TransferFunction`), the injected mock :math:`m` is
    cleaned together with ``uncleaned_data`` :math:`d` and the cleaned data
    alone is subtracted:

    .. math::

        m_{\rm clean} = R_{m+d}(m + d) - R_d\, d,
        \qquad
        T_{\rm clean}(k_\parallel)
        = \frac{\hat P_{1D}(w_{\rm HI}\, m_{\rm clean},\, g;\; k_\parallel)}
               {\hat P_{1D}(w_{\rm HI}\, m,\, g;\; k_\parallel)},

    where :math:`g = m` (default auto/HI mode) or ``mock_data_2`` (footprint-matched
    galaxy cube :math:`g_m = D_m - \alpha_m R`). When ``include_geometric=True``
    (default), :math:`T_{\rm clean}(k_\parallel)` is multiplied by the
    channelisation and regridding transfer :math:`T_{\rm geom}(k_\parallel)` to
    return the total radial transfer function
    :math:`T_{\rm total}(k_\parallel) = T_{\rm geom}\, T_{\rm clean}`.

    Parameters
    ----------
    mock_data : ArrayLike
        Mock HI sky cube :math:`m`, shape ``(nx, ny, n_ch)`` or ``(n_pix, n_ch)``.
    chi_u : ArrayLike
        Ascending uniform comoving grid, in Mpc.
    dchi_u : float
        Spacing of ``chi_u``, in Mpc.
    kpar_edges : ArrayLike
        Bin edges in :math:`k_\parallel`, in Mpc^-1.
    mock_data_2 : ArrayLike, default None
        Optional second sky cube :math:`g_m` (e.g. footprint-matched painted
        galaxy cube :math:`D_m - \alpha_m R`) to cross-correlate against the HI
        leg. When ``None``, correlates :math:`m_{\rm clean}` against :math:`m`.
    chi_ch, dchi_ch, dchi_vox, taper
        Map-making radial geometry; see :class:`RadialTransferFunction`.
    N_fg, R_mat, uncleaned_data, pca_map_weights, map_weights, mean_center_map, project_combined, subtract_cleaned_data, mock_dilution, mock_amplitude, sightline_weights
        Foreground-cleaning and injection options with defaults consistent with
        :class:`TransferFunction`; see :class:`RadialTransferFunction`.
    include_geometric : bool, default True
        Multiply :math:`T_{\rm clean}` by the deterministic channelisation and
        regridding transfer :math:`T_{\rm geom}`.
    return_power_1d : bool, default False
        Also return ``(power_orig, power_cleaned)`` 1D LOS spectra.
    cleaned_data : np.ndarray, "auto", or None, default "auto"
        Precomputed :math:`R_d\,d` cube, ``"auto"``, or ``None``.

    Returns
    -------
    k1deff : NDArray[np.floating]
        Effective :math:`k_\parallel` bin centres, in Mpc^-1.
    transfer : NDArray[np.floating]
        Estimated radial transfer per bin.
    power_orig : NDArray[np.floating], optional
        Original mock 1D LOS spectrum (when ``return_power_1d=True``).
    power_cleaned : NDArray[np.floating], optional
        Cleaned-mock 1D LOS cross-power (when ``return_power_1d=True``).
    """
    rtf = RadialTransferFunction(
        chi_u,
        dchi_u,
        chi_ch=chi_ch,
        dchi_ch=dchi_ch,
        dchi_vox=dchi_vox,
        taper=taper,
        N_fg=N_fg,
        R_mat=R_mat,
        uncleaned_data=uncleaned_data,
        pca_map_weights=pca_map_weights,
        map_weights=map_weights,
        mean_center_map=mean_center_map,
        project_combined=project_combined,
        subtract_cleaned_data=subtract_cleaned_data,
        mock_dilution=mock_dilution,
        mock_amplitude=mock_amplitude,
        sightline_weights=sightline_weights,
    )
    return rtf.measure_mock_transfer(
        mock_data,
        kpar_edges,
        mock_data_2=mock_data_2,
        include_geometric=include_geometric,
        return_power_1d=return_power_1d,
        cleaned_data=cleaned_data,
    )


_RADIAL_MOCK_ATTRS = (
    "wproj",
    "num_pix_x",
    "num_pix_y",
    "hp_nside",
    "nu",
    "map_has_sampling",
    "weights_map_pixel",
    "true_cosmology",
    "fiducial_cosmology",
    "sigma_beam_ch",
    "beam_model",
    "beam_unit",
    "ps_type",
    "cold",
    "backend",
    "omega_hi",
    "tracer_bias_1",
    "tracer_bias_2",
    "sigma_v_1",
    "sigma_v_2",
    "cross_coeff",
    "include_beam",
    "fog_profile",
    "mean_amp_1",
    "mean_amp_2",
    "kaiser_rsd",
    "sigma_z_1",
    "sampling_resol",
    "box_buffkick",
    "num_particle_per_pixel",
    "flat_sky",
    "flat_sky_padding",
    "batch_number",
    "precision",
    "density",
    "negative_density_handling",
)


def run_radial_tf_calculation(
    mock_attr_dict,
    chi_u,
    dchi_u,
    kpar_edges,
    chi_ch=None,
    dchi_ch=None,
    dchi_vox=None,
    taper=True,
    N_fg=None,
    R_mat=None,
    uncleaned_data=None,
    pca_map_weights=None,
    mean_center_map=True,
    project_combined=True,
    subtract_cleaned_data=True,
    mock_dilution=None,
    sightline_weights=None,
    include_geometric=True,
    return_power_1d=False,
    unmask_during_mock=False,
    ra_range=None,
    dec_range=None,
    mock_directory=None,
    convolve_loaded_mock=False,
    hi_stem="HI_mock_",
    cleaned_data="auto",
    mock_amplitude=1.0,
    map_weights=None,
    random_counts=None,
    type="auto",
    gal_cat=None,
    gal_stem="gal_mock_",
    discrete_source_dndz=None,
    centre_pixels=True,
):
    r"""
    Run one mock realisation of the numerical radial transfer function.

    Generates (or loads from ``mock_directory``) one HI mock cube :math:`m`,
    cleans it via :meth:`RadialTransferFunction.clean_mock` (by default
    :math:`R_{m+d}(m+d) - R_d\,d`), and estimates the 1D LOS transfer using
    :func:`meer21cm.los.estimate_1d_power`:

    - ``type="auto"`` (default): cross-correlates :math:`m_{\rm clean}` with
      :math:`m`.
    - ``type="cross"``: loads or generates the paired simulated galaxy
      catalogue, paints :math:`g_m = D_m - \alpha_m R` onto the same sky grid
      (reusing ``random_counts`` :math:`R`), and computes
      :math:`\hat P_{1D}(w_{\rm HI}\, m_{\rm clean}, g_m) / \hat P_{1D}(w_{\rm HI}\, m, g_m)`.

    Parameters
    ----------
    mock_attr_dict : dict
        Keyword arguments to initialize :class:`meer21cm.mock.MockSimulation`.
    chi_u, dchi_u, kpar_edges, chi_ch, dchi_ch, dchi_vox, taper
        Radial grid, binning, and taper specification.
    N_fg, R_mat, uncleaned_data, pca_map_weights, mean_center_map, project_combined, subtract_cleaned_data, mock_dilution, mock_amplitude, map_weights, random_counts, sightline_weights
        Foreground-cleaning, footprint weighting, and injection options
        matching :class:`RadialTransferFunction`.
    include_geometric : bool, default True
        Multiply the cleaning transfer by the deterministic channelisation and
        regridding transfer :math:`T_{\rm geom}(k_\parallel)`.
    return_power_1d : bool, default False
        Include ``(power_orig, power_cleaned)`` in the returned list.
    unmask_during_mock : bool, default False
        Unmask the sky during mock generation, then re-apply the original mask.
    ra_range, dec_range : tuple, default None
        Optional RA/Dec trim applied to the generated/loaded mock cube (and
        galaxy catalogue when ``type="cross"``).
    mock_directory : str, default None
        Prefix for precomputed ``{hi_stem}{seed}.pkl`` (and galaxy FITS) files.
    convolve_loaded_mock : bool, default False
        Apply Gaussian beam convolution to cubes loaded from ``mock_directory``.
    hi_stem : str, default "HI_mock_"
        Filename stem for precomputed HI pickles.
    cleaned_data : np.ndarray, "auto", or None, default "auto"
        Precomputed :math:`R_d\,d` cube reused across seeds, ``"auto"``, or
        ``None``.
    type : {'auto', 'cross'}, default 'auto'
        ``'auto'`` correlates HI against HI; ``'cross'`` correlates HI against
        the footprint-matched painted mock galaxy cube :math:`g_m`.
    gal_cat : str, default None
        Optional tracer name selecting ``gal_{gal_cat}_mock_{seed}.fits``.
    gal_stem : str, default "gal_mock_"
        Galaxy filename stem when ``gal_cat`` is ``None``.
    discrete_source_dndz : callable or tuple, default None
        Optional radial selection passed to ``mock.discrete_source_dndz`` when
        generating mock galaxies on the fly.
    centre_pixels : bool, default True
        Forwarded to :func:`paint_galaxy_fkp_cube`.

    Returns
    -------
    result : list
        ``[tf_1d]`` by default, or ``[tf_1d, power_orig, power_cleaned]`` when
        ``return_power_1d=True``.
    """
    mode = str(type).lower()
    if mode not in ("auto", "cross"):
        raise ValueError(f"type must be 'auto' or 'cross', got {type!r}")
    rtf = RadialTransferFunction(
        chi_u,
        dchi_u,
        chi_ch=chi_ch,
        dchi_ch=dchi_ch,
        dchi_vox=dchi_vox,
        taper=taper,
        N_fg=N_fg,
        R_mat=R_mat,
        uncleaned_data=uncleaned_data,
        pca_map_weights=pca_map_weights,
        map_weights=map_weights,
        random_counts=random_counts,
        mean_center_map=mean_center_map,
        project_combined=project_combined,
        subtract_cleaned_data=subtract_cleaned_data,
        mock_dilution=mock_dilution,
        mock_amplitude=mock_amplitude,
        sightline_weights=sightline_weights,
    )
    mock = MockSimulation(**mock_attr_dict)
    if discrete_source_dndz is not None:
        if not isinstance(discrete_source_dndz, Callable):
            mock.discrete_source_dndz = interp1d(
                discrete_source_dndz[0],
                discrete_source_dndz[1],
                kind="linear",
                bounds_error=False,
                fill_value=0,
            )
        else:
            mock.discrete_source_dndz = discrete_source_dndz

    if mock_directory is None:
        if unmask_during_mock:
            W_HI_mock = mock.W_HI.copy()
            w_HI_mock = mock.w_HI.copy()
            mock.W_HI = np.ones_like(mock.W_HI)
            mock.w_HI = np.ones_like(mock.w_HI)
        mock.data = mock.propagate_mock_field_to_data(mock.mock_tracer_field_1)
        if mode == "cross":
            mock.propagate_mock_tracer_to_gal_cat()
        if unmask_during_mock:
            mock.W_HI = W_HI_mock
            mock.w_HI = w_HI_mock
            mock.data[mock.W_HI == 0] = 0
    else:
        load_precomputed_mock(
            mock,
            mock_directory,
            read_galaxies=(mode == "cross"),
            convolve_loaded_mock=convolve_loaded_mock,
            gal_cat=gal_cat,
            hi_stem=hi_stem,
            gal_stem=gal_stem,
        )
    if ra_range is not None:
        mock.ra_range = ra_range
    if dec_range is not None:
        mock.dec_range = dec_range
    if ra_range is not None or dec_range is not None:
        mock.trim_map_to_range()
        if mode == "cross":
            mock.trim_gal_to_range()

    mock_data_2 = None
    if mode == "cross":
        mock_data_2 = paint_galaxy_fkp_cube(
            mock.ra_gal,
            mock.dec_gal,
            mock.z_gal,
            mock.wproj,
            mock.nu,
            mock.data.shape,
            weights=getattr(mock, "weights_gal", None),
            random_counts=random_counts,
            centre_pixels=centre_pixels,
        )

    measured = rtf.measure_mock_transfer(
        mock.data,
        kpar_edges,
        mock_data_2=mock_data_2,
        include_geometric=include_geometric,
        return_power_1d=return_power_1d,
        cleaned_data=cleaned_data,
    )
    if return_power_1d:
        _k1deff, tf_1d, power_orig, power_cleaned = measured
        return [tf_1d, power_orig, power_cleaned]
    _k1deff, tf_1d = measured
    return [tf_1d]


class RadialTransferFunction:
    r"""
    Radial (frequency-axis) transfer of the map-making and foreground-cleaning chain.

    This class models two complementary radial transfer components used by
    :class:`meer21cm.los.LineOfSightPowerSpectrum`:

    1. **Map-making (geometric) radial transfer** :math:`T_{\rm geom}(k_\parallel)`:
       the deterministic response of channel averaging, optional fixed linear
       channel matrix ``clean_matrix``, linear interpolation onto the uniform
       comoving grid ``chi_u``, and the finite-aperture tapered DFT. Because the
       comoving channel width varies across the band, a unit plane wave
       :math:`e^{ik\chi}` is pushed through the chain and

       .. math::

           |T_{\rm geom}(k)|^2 = \left| \tilde T_{\rm out}(k) / \tilde T_{\rm in}(k) \right|^2.

    2. **Empirical foreground-cleaning signal-loss transfer**
       :math:`T_{\rm clean}(k_\parallel)` (consistent with
       :class:`TransferFunction`): a mock HI sky cube :math:`m` is injected into
       ``uncleaned_data`` :math:`d`, cleaned with PCA (``N_fg`` modes) or a
       fixed matrix ``R_mat``, and cross-correlated with the uncleaned mock
       :math:`m` along the line of sight. With the default settings
       ``project_combined=True`` and ``subtract_cleaned_data=True``:

       .. math::

           m_{\rm clean} = R_{m+d}(m + d) - R_d\, d,
           \qquad
           T_{\rm clean}(k_\parallel)
           = \frac{\hat P_{1D}(m_{\rm clean},\, m;\; k_\parallel)}
                  {\hat P_{1D}(m,\, m;\; k_\parallel)}.

       The **total radial transfer function** combines both effects:

       .. math::

           T_{\rm total}(k_\parallel) = T_{\rm geom}(k_\parallel)\, T_{\rm clean}(k_\parallel).

       Once an empirical cleaning transfer has been measured (or attached via
       :meth:`set_cleaning_transfer`), :meth:`transfer` returns
       :math:`T_{\rm total}(k_\parallel)` so attaching the instance to
       :class:`meer21cm.los.LineOfSightPowerSpectrum` applies both map-making
       and foreground-cleaning transfer automatically.

    Parameters
    ----------
    chi_u : ndarray
        Ascending uniform comoving grid, in Mpc, on which the analysis is
        performed (the sightline samples).
    dchi_u : float
        Spacing of ``chi_u``, in Mpc.
    chi_ch : ndarray, default None
        Comoving centres of the frequency channels, in Mpc, ordered identically
        to the channel axis of any sky cubes passed to :meth:`clean_mock` or
        :meth:`measure_mock_transfer` (e.g. descending :math:`\chi` for
        ascending frequency ``nu``).  If ``None``, cubes are assumed to be
        already sampled on ``chi_u`` and the channelisation/regridding steps
        are the identity.
    dchi_ch : ndarray, default None
        Comoving width of each channel, in Mpc, ordered identically to
        ``chi_ch``.  Defaults to the median spacing of sorted ``chi_ch``.
    dchi_vox : float, default None
        Spacing of the voxel grid used for the channel average, in Mpc.
        Defaults to the median ``dchi_ch``.
    taper : bool or callable, default True
        ``True`` applies a periodic Hann window, ``False`` none, and a
        callable ``f(n) -> (n,) array`` is used as given.
    clean_matrix : ndarray, default None
        Optional ``(n_ch, n_ch)`` matrix applied to the sorted channel vector
        in the deterministic plane-wave chain before regridding.
    N_fg : int, default None
        Number of PCA eigenmodes removed during mock-injection cleaning.
    R_mat : ndarray, default None
        Optional fixed ``(n_ch, n_ch)`` cleaning matrix (in the native channel
        order of ``uncleaned_data`` / ``mock_data``) used by :meth:`clean_mock`
        without running PCA eigendecomposition.
    uncleaned_data : ndarray, default None
        Uncleaned sky cube :math:`d`, shape ``(nx, ny, n_ch)`` (WCS) or
        ``(n_pix, n_ch)`` (HEALPix), into which mock HI cubes :math:`m` are
        injected. ``None`` is treated as all-zeros.
    pca_map_weights : ndarray, default None
        Weights used for channel mean-centering and PCA covariance estimation,
        matching the sky shape of ``uncleaned_data`` / ``mock_data``.
    mean_center_map : bool, default True
        Whether to mean-center each frequency channel (weighted by
        ``pca_map_weights``) before PCA cleaning, consistent with
        :class:`TransferFunction`.
    project_combined : bool, default True
        If True (default, consistent with :class:`TransferFunction`), apply the
        cleaning matrix :math:`R_{m+d}` to ``uncleaned_data + mock``. If False,
        apply :math:`R_{m+d}` to ``mock`` only (underestimates non-linear signal
        loss; kept as an option for comparison).
    subtract_cleaned_data : bool, default True
        Has no effect with ``project_combined=False``. If True (default,
        consistent with :class:`TransferFunction`), subtract :math:`R_d\,d`
        (``uncleaned_data`` cleaned with its own PCA matrix or ``R_mat``) from
        :math:`R_{m+d}(m+d)` before cross-correlating with :math:`m`, reducing
        realisation-to-realisation scatter without biasing the mean transfer.
    mock_dilution : ndarray, default None
        Optional multiplicative dilution array (e.g. ``hit / hit_nomask``)
        applied to the mock HI cube before injection and divided back out of
        the cleaned output after data subtraction, keeping the reference
        denominator undiluted (consistent with :class:`TransferFunction`).
    mock_amplitude : float, default 1.0
        Optional positive scalar amplitude scaling :math:`\epsilon` applied to
        the mock HI cube before injection and divided back out after cleaning
        and data subtraction (composes multiplicatively with
        ``mock_dilution``). Setting e.g. ``mock_amplitude=0.1`` suppresses
        self-injection covariance doubling when PCA modes probe the HI+noise
        bulk.
    map_weights : ndarray, default None
        Optional weights :math:`w_{\rm HI}` multiplying the HI leg (both
        ``mock_clean`` and ``mock_orig``) before 1D LOS cross-power estimation,
        matching :attr:`meer21cm.stack.Stacking.w_HI`.
    random_counts : ndarray, default None
        Optional pre-painted random count cube :math:`R` of shape
        ``(nx, ny, n_ch)`` reused across mock seeds in ``type="cross"`` mode to
        form :math:`g_m = D_m - \alpha_m R`.
    sightline_weights : ndarray, default None
        Optional per-sightline weights passed to
        :func:`meer21cm.los.estimate_1d_power`. Defaults to uniform weights
        over finite sightlines when ``map_weights`` or ``mock_data_2`` is used,
        else channel-averaged ``pca_map_weights`` (when provided).
    k1dbins : ndarray, default None
        Optional default :math:`k_\parallel` bin edges in Mpc^-1 used when
        ``kpar_edges`` is omitted in :meth:`measure_mock_transfer` or
        :meth:`run`.

    Notes
    -----
    The class is deliberately state-only and pickleable, so the transfer can
    be computed inside a worker.  Subclasses may override :meth:`_channelise`,
    :meth:`_regrid` or :meth:`_apply` to model a different radial operator.
    """

    def __init__(
        self,
        chi_u: ArrayLike,
        dchi_u: float,
        *,
        chi_ch: ArrayLike | None = None,
        dchi_ch: ArrayLike | None = None,
        dchi_vox: float | None = None,
        taper: bool | Callable[[int], ArrayLike] = True,
        clean_matrix: ArrayLike | None = None,
        N_fg: int | None = None,
        R_mat: ArrayLike | None = None,
        uncleaned_data: ArrayLike | None = None,
        pca_map_weights: ArrayLike | None = None,
        map_weights: ArrayLike | None = None,
        random_counts: ArrayLike | None = None,
        mean_center_map: bool = True,
        project_combined: bool = True,
        subtract_cleaned_data: bool = True,
        mock_dilution: ArrayLike | None = None,
        mock_amplitude: float = 1.0,
        sightline_weights: ArrayLike | None = None,
        k1dbins: ArrayLike | None = None,
    ):
        chi_u_arr = np.asarray(chi_u, dtype=float)
        if chi_u_arr.ndim != 1 or chi_u_arr.size < 2:
            raise ValueError("chi_u must be a 1-D array with at least 2 samples")
        if np.any(np.diff(chi_u_arr) <= 0):
            raise ValueError("chi_u must be strictly ascending")
        self.chi_u = chi_u_arr
        self.dchi_u = float(dchi_u)
        if not np.isfinite(self.dchi_u) or self.dchi_u <= 0:
            raise ValueError("dchi_u must be a positive finite number")
        self.taper = taper

        if chi_ch is None:
            if clean_matrix is not None:
                raise ValueError("clean_matrix requires chi_ch to be given")
            self.chi_ch = None
            self._chi_ch_input = None
            self.dchi_ch = None
            self.dchi_vox = None
        else:
            chi_ch_arr = np.asarray(chi_ch, dtype=float)
            if chi_ch_arr.ndim != 1 or chi_ch_arr.size < 2:
                raise ValueError("chi_ch must be a 1-D array with at least 2 values")
            self._chi_ch_input = chi_ch_arr.copy()
            order = np.argsort(chi_ch_arr)
            self.chi_ch = chi_ch_arr[order]
            if dchi_ch is None:
                dchi_ch_arr = np.full(
                    self.chi_ch.size, float(np.median(np.diff(self.chi_ch)))
                )
            else:
                dchi_ch_arr = np.asarray(dchi_ch, dtype=float)[order]
                if dchi_ch_arr.size != self.chi_ch.size:
                    raise ValueError("dchi_ch must have the same size as chi_ch")
            self.dchi_ch = dchi_ch_arr
            if dchi_vox is None:
                dchi_vox = float(np.median(self.dchi_ch))
            self.dchi_vox = float(dchi_vox)
            if not np.isfinite(self.dchi_vox) or self.dchi_vox <= 0:
                raise ValueError("dchi_vox must be a positive finite number")

        if clean_matrix is None:
            self.clean_matrix = None
        else:
            mat = np.asarray(clean_matrix, dtype=float)
            if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
                raise ValueError("clean_matrix must be a square 2-D array")
            if mat.shape[0] != self.chi_ch.size:
                raise ValueError(
                    "clean_matrix must have shape (n_channels, n_channels) "
                    f"= ({self.chi_ch.size}, {self.chi_ch.size}), got {mat.shape}"
                )
            self.clean_matrix = mat

        n_expected = self.chi_u.size if self.chi_ch is None else self.chi_ch.size
        if N_fg is not None:
            n_fg_int = int(N_fg)
            if n_fg_int < 0:
                raise ValueError(f"N_fg must be non-negative, got {N_fg!r}")
            self.N_fg = n_fg_int
        else:
            self.N_fg = None

        if R_mat is None:
            self.R_mat = None
        else:
            rmat = np.asarray(R_mat, dtype=float)
            if rmat.ndim != 2 or rmat.shape[0] != rmat.shape[1]:
                raise ValueError("R_mat must be a square 2-D array")
            if rmat.shape[0] != n_expected:
                raise ValueError(
                    "R_mat must have shape (n_channels, n_channels) "
                    f"= ({n_expected}, {n_expected}), got {rmat.shape}"
                )
            self.R_mat = rmat

        if uncleaned_data is None:
            self.uncleaned_data = None
        else:
            udata = np.asarray(uncleaned_data, dtype=float)
            if udata.ndim not in (2, 3) or udata.shape[-1] != n_expected:
                raise ValueError(
                    f"uncleaned_data must be 2-D or 3-D with last axis {n_expected}, "
                    f"got {udata.shape}"
                )
            self.uncleaned_data = udata

        self.pca_map_weights = (
            None
            if pca_map_weights is None
            else np.asarray(pca_map_weights, dtype=float)
        )
        self.map_weights = (
            None if map_weights is None else np.asarray(map_weights, dtype=float)
        )
        self.random_counts = (
            None if random_counts is None else np.asarray(random_counts, dtype=float)
        )
        self.mean_center_map = bool(mean_center_map)
        self.project_combined = bool(project_combined)
        self.subtract_cleaned_data = bool(subtract_cleaned_data)
        self.mock_dilution = (
            None if mock_dilution is None else np.asarray(mock_dilution, dtype=float)
        )
        amp = float(mock_amplitude)
        if not np.isfinite(amp) or amp <= 0.0:
            raise ValueError(
                f"mock_amplitude must be a positive finite number, got {mock_amplitude!r}"
            )
        self.mock_amplitude = amp
        self.sightline_weights = (
            None
            if sightline_weights is None
            else np.asarray(sightline_weights, dtype=float)
        )
        self.k1dbins = None if k1dbins is None else np.asarray(k1dbins, dtype=float)
        self._empirical_kpar: NDArray[np.floating] | None = None
        self._empirical_tf_clean: NDArray[np.floating] | None = None
        self._empirical_zero_dc: bool = True

    @classmethod
    def from_los(
        cls,
        los,
        *,
        dchi_vox: float | None = None,
        clean_matrix: ArrayLike | None = None,
        N_fg: int | None = None,
        R_mat: ArrayLike | None = None,
        uncleaned_data: ArrayLike | None = None,
        pca_map_weights: ArrayLike | None = None,
        map_weights: ArrayLike | None = None,
        random_counts: ArrayLike | None = None,
        mean_center_map: bool = True,
        project_combined: bool = True,
        subtract_cleaned_data: bool = True,
        mock_dilution: ArrayLike | None = None,
        mock_amplitude: float = 1.0,
        sightline_weights: ArrayLike | None = None,
        k1dbins: ArrayLike | None = None,
    ) -> "RadialTransferFunction":
        """
        Build a :class:`RadialTransferFunction` matching a
        :class:`~meer21cm.los.LineOfSightPowerSpectrum` instance.

        Copies the comoving channel and uniform grid geometry, taper, default
        ``k1dbins``, and optional pixel weights so numerical mock-injection
        transfer measurements match the estimator settings of ``los``.
        """
        dchi_ch = np.asarray(los.dchi_ch, dtype=float)
        if dchi_vox is None:
            dchi_vox = float(np.median(dchi_ch)) / 4.0
        if pca_map_weights is None:
            w_pix = getattr(los, "weights_map_pixel", None)
            if w_pix is not None:
                pca_map_weights = np.asarray(w_pix, dtype=float)
        if k1dbins is None:
            k1dbins = los.k1dbins if los.k1dbins is not None else los._default_k1dbins()
        return cls(
            los.chi_u,
            los.dchi_u,
            chi_ch=los.chi_ch,
            dchi_ch=dchi_ch,
            dchi_vox=dchi_vox,
            taper=los.taper,
            clean_matrix=clean_matrix,
            N_fg=N_fg,
            R_mat=R_mat,
            uncleaned_data=uncleaned_data,
            pca_map_weights=pca_map_weights,
            map_weights=map_weights,
            random_counts=random_counts,
            mean_center_map=mean_center_map,
            project_combined=project_combined,
            subtract_cleaned_data=subtract_cleaned_data,
            mock_dilution=mock_dilution,
            mock_amplitude=mock_amplitude,
            sightline_weights=sightline_weights,
            k1dbins=k1dbins,
        )

    @classmethod
    def from_stacking(
        cls,
        stack,
        *,
        over: int = 2,
        taper: bool | Callable[[int], ArrayLike] = True,
        dchi_vox: float | None = None,
        clean_matrix: ArrayLike | None = None,
        N_fg: int | None = None,
        R_mat: ArrayLike | None = None,
        uncleaned_data: ArrayLike | None = None,
        pca_map_weights: ArrayLike | None = None,
        map_weights: ArrayLike | None = None,
        random_counts: ArrayLike | None = None,
        mean_center_map: bool = True,
        project_combined: bool = True,
        subtract_cleaned_data: bool = True,
        mock_dilution: ArrayLike | None = None,
        mock_amplitude: float = 1.0,
        sightline_weights: ArrayLike | None = None,
        k1dbins: ArrayLike | None = None,
    ) -> "RadialTransferFunction":
        r"""
        Build a :class:`RadialTransferFunction` matching a
        :class:`~meer21cm.stack.Stacking` instance for footprint-matched
        HI × galaxy radial transfer estimation.

        Copies the comoving channel geometry ``chi_ch`` / ``dchi_ch``, builds
        the uniform comoving grid ``chi_u``, inherits ``w_HI`` as both
        ``map_weights`` and default ``pca_map_weights``, and—when random
        coordinates ``ra_rand`` / ``dec_rand`` / ``z_rand`` are attached to
        ``stack`` and ``random_counts`` is not supplied—paints the random count
        cube :math:`R` once onto ``stack.data.shape`` for reuse across mock
        realisations.
        """
        from .los import uniform_comoving_grid

        chi_ch = np.asarray(stack.chi_ch, dtype=float)
        dchi_ch = np.asarray(stack.dchi_ch, dtype=float)
        chi_u, dchi_u = uniform_comoving_grid(chi_ch, over=over)
        if dchi_vox is None:
            dchi_vox = float(np.median(dchi_ch)) / 4.0

        w_hi = getattr(stack, "w_HI", None)
        if map_weights is None and w_hi is not None:
            map_weights = np.asarray(w_hi, dtype=float)
        if pca_map_weights is None and w_hi is not None:
            pca_map_weights = np.asarray(w_hi, dtype=float)

        if random_counts is None:
            ra_r = getattr(stack, "ra_rand", None)
            dec_r = getattr(stack, "dec_rand", None)
            z_r = getattr(stack, "z_rand", None)
            if ra_r is not None and dec_r is not None and z_r is not None:
                data_arr = None if stack.data is None else np.asarray(stack.data)
                if data_arr is not None and data_arr.ndim == 3:
                    cube_shape = tuple(data_arr.shape)
                else:
                    cube_shape = (
                        int(stack.num_pix_x),
                        int(stack.num_pix_y),
                        int(chi_ch.size),
                    )
                random_counts = paint_galaxy_fkp_cube(
                    ra_r,
                    dec_r,
                    z_r,
                    stack.wproj,
                    stack.nu,
                    cube_shape,
                    weights=getattr(stack, "weights_rand", None),
                    random_counts=None,
                    centre_pixels=bool(getattr(stack, "centre_pixels", True)),
                )

        if k1dbins is None:
            k_fft = 2.0 * np.pi * np.fft.rfftfreq(chi_u.size, d=dchi_u)
            if k_fft.size >= 3:
                k1dbins = k_fft[2 : min(k_fft.size, 39)]

        return cls(
            chi_u,
            dchi_u,
            chi_ch=chi_ch,
            dchi_ch=dchi_ch,
            dchi_vox=dchi_vox,
            taper=taper,
            clean_matrix=clean_matrix,
            N_fg=N_fg,
            R_mat=R_mat,
            uncleaned_data=uncleaned_data,
            pca_map_weights=pca_map_weights,
            map_weights=map_weights,
            random_counts=random_counts,
            mean_center_map=mean_center_map,
            project_combined=project_combined,
            subtract_cleaned_data=subtract_cleaned_data,
            mock_dilution=mock_dilution,
            mock_amplitude=mock_amplitude,
            sightline_weights=sightline_weights,
            k1dbins=k1dbins,
        )

    # -- taper ---------------------------------------------------------
    def _taper_values(self, n: int) -> NDArray[np.floating]:
        """Taper samples of length ``n``."""
        return taper_values(self.taper, n)

    # -- operator pieces ----------------------------------------------
    def voxel_grid(self) -> NDArray[np.floating]:
        """Comoving positions of the voxels used for the channel average."""
        if self.chi_ch is None:
            raise ValueError("voxel_grid requires chi_ch")
        return np.arange(
            self.chi_ch.min(), self.chi_ch.max() + 0.5 * self.dchi_vox, self.dchi_vox
        )

    def _channelise(
        self, values: NDArray[np.complexfloating]
    ) -> NDArray[np.complexfloating]:
        """Average a signal sampled on :meth:`voxel_grid` into channels."""
        chi_v = self.voxel_grid()
        if values.shape != chi_v.shape:
            raise ValueError(
                f"values must be sampled on the voxel grid, expected shape "
                f"{chi_v.shape}, got {values.shape}"
            )
        out = np.zeros(self.chi_ch.size, dtype=complex)
        for c in range(self.chi_ch.size):
            sel = np.abs(chi_v - self.chi_ch[c]) < 0.5 * self.dchi_ch[c]
            if np.any(sel):
                out[c] = values[sel].mean()
        return out

    def _regrid(self, fch: NDArray[np.complexfloating]) -> NDArray[np.complexfloating]:
        """Linear interpolation of channel values onto ``chi_u``."""
        return np.interp(self.chi_u, self.chi_ch, fch.real) + 1j * np.interp(
            self.chi_u, self.chi_ch, fch.imag
        )

    def _apply(
        self, values: NDArray[np.complexfloating], *, apply_clean_matrix: bool = True
    ) -> NDArray[np.complexfloating]:
        """Full radial chain applied to a signal on the voxel grid."""
        fch = self._channelise(values)
        if apply_clean_matrix and self.clean_matrix is not None:
            fch = self.clean_matrix @ fch
        return self._regrid(fch)

    def _amplitude(self, signal: NDArray[np.complexfloating], k: float) -> complex:
        """Tapered DFT amplitude of ``signal`` at wavenumber ``k``."""
        w = self._taper_values(signal.size)
        fk = np.fft.fft(np.asarray(signal, dtype=complex) * w)
        kf = 2.0 * np.pi * np.fft.fftfreq(signal.size, d=self.dchi_u)
        return fk[int(np.argmin(np.abs(kf - k)))]

    def _plane_wave_transfer(
        self, k: ArrayLike, *, apply_clean_matrix: bool
    ) -> NDArray[np.floating]:
        k_arr = np.atleast_1d(np.asarray(k, dtype=float)).ravel()
        out = np.zeros(k_arr.size, dtype=float)
        ref = np.exp(1j * np.outer(k_arr, self.chi_u))
        for i, q in enumerate(k_arr):
            if self.chi_ch is None:
                sig = ref[i]
            else:
                sig = self._apply(
                    np.exp(1j * q * self.voxel_grid()),
                    apply_clean_matrix=apply_clean_matrix,
                )
            num = self._amplitude(sig, q)
            den = self._amplitude(ref[i], q)
            out[i] = np.abs(num / den) ** 2 if den != 0 else np.nan
        return out

    # -- foreground-cleaning mock-injection methods --------------------
    def _resolve_cube_weights(
        self, weights_in: ArrayLike | None, shape: tuple[int, ...], name: str
    ) -> NDArray[np.floating] | None:
        if weights_in is None:
            return None
        w = np.asarray(weights_in, dtype=float)
        if w.shape == shape:
            return w
        if w.shape == shape[:-1]:
            return np.broadcast_to(w[..., None], shape).copy()
        if w.ndim == 1 and w.size == shape[-1]:
            return np.broadcast_to(
                w[(None,) * (len(shape) - 1) + (slice(None),)], shape
            ).copy()
        raise ValueError(
            f"{name} shape {w.shape} is incompatible with cube shape {shape}"
        )

    def _resolve_pca_weights(self, shape: tuple[int, ...]) -> NDArray[np.floating]:
        w = self._resolve_cube_weights(self.pca_map_weights, shape, "pca_map_weights")
        return np.ones(shape, dtype=float) if w is None else w

    def _resolve_sightline_weights(
        self,
        flat_orig: NDArray[np.floating],
        flat_clean: NDArray[np.floating],
        shape: tuple[int, ...],
        *,
        flat_other: NDArray[np.floating] | None = None,
        has_map_weights: bool = False,
    ) -> NDArray[np.floating]:
        finite = np.all(np.isfinite(flat_orig), axis=-1) & np.all(
            np.isfinite(flat_clean), axis=-1
        )
        if flat_other is not None:
            finite = finite & np.all(np.isfinite(flat_other), axis=-1)
        if self.sightline_weights is not None:
            w_row = np.asarray(self.sightline_weights, dtype=float).ravel()
            if w_row.size != flat_orig.shape[0]:
                raise ValueError(
                    f"sightline_weights must have {flat_orig.shape[0]} entries, "
                    f"got {w_row.size}"
                )
            return np.where(finite & (w_row > 0), w_row, 0.0)
        if flat_other is not None or has_map_weights:
            # Footprint and voxel weights are already encoded in g_m and w_HI * m
            return np.where(finite, 1.0, 0.0)
        if self.pca_map_weights is not None:
            w_cube = self._resolve_pca_weights(shape)
            w_row = w_cube.reshape(flat_orig.shape[0], -1).mean(axis=-1)
            return np.where(finite & (w_row > 0), w_row, 0.0)
        return np.where(finite, 1.0, 0.0)

    def get_cleaned_data(self) -> NDArray[np.floating] | None:
        """
        ``uncleaned_data`` cleaned with its own PCA matrix (or ``R_mat``), for
        ``subtract_cleaned_data``.

        Mirrors :meth:`TransferFunction.get_cleaned_data`. Returns ``None``
        when nothing is to be subtracted: ``subtract_cleaned_data`` or
        ``project_combined`` is False, or ``uncleaned_data`` is ``None`` or
        zero everywhere. No rescaling by ``mock_dilution`` is applied here.
        """
        if (
            not (self.subtract_cleaned_data and self.project_combined)
            or self.uncleaned_data is None
        ):
            return None
        if self.R_mat is None and self.N_fg is None:
            raise ValueError("Either N_fg or R_mat must be set to compute cleaned_data")
        weights = self._resolve_pca_weights(self.uncleaned_data.shape)
        return _compute_cleaned_data(
            self.uncleaned_data,
            self.N_fg,
            weights,
            self.mean_center_map,
            self.R_mat,
        )

    def clean_mock(
        self,
        mock_data: ArrayLike,
        *,
        cleaned_data: ArrayLike | str | None = "auto",
    ) -> NDArray[np.floating]:
        r"""
        Clean one injected mock HI cube using the configured PCA/matrix prescription.

        By default (``project_combined=True``, ``subtract_cleaned_data=True``,
        consistent with :class:`TransferFunction`), computes

        .. math::

            m_{\rm clean} = R_{m+d}(m + d) - R_d\, d,

        applying ``mock_dilution`` before injection and dividing it back out
        after subtraction when configured.

        Parameters
        ----------
        mock_data : ArrayLike
            Mock HI sky cube :math:`m`, shape ``(nx, ny, n_ch)`` or
            ``(n_pix, n_ch)``.
        cleaned_data : np.ndarray, "auto", or None, default "auto"
            Precomputed :math:`R_d\,d` cube (e.g. from
            :meth:`get_cleaned_data`), ``"auto"`` to compute automatically when
            ``project_combined`` and ``subtract_cleaned_data`` are True, or
            ``None`` to disable subtraction. Passing an explicit array with
            ``project_combined=False`` raises ``ValueError``.

        Returns
        -------
        NDArray[np.floating]
            Cleaned mock cube :math:`m_{\rm clean}`, same shape as ``mock_data``.
        """
        if self.R_mat is None and self.N_fg is None:
            raise ValueError(
                "Either N_fg or R_mat must be provided for mock-injection cleaning"
            )
        mock_arr = np.asarray(mock_data, dtype=float)
        n_expected = self.chi_u.size if self.chi_ch is None else self.chi_ch.size
        if mock_arr.ndim not in (2, 3) or mock_arr.shape[-1] != n_expected:
            raise ValueError(
                f"mock_data must be 2-D or 3-D with last axis {n_expected}, "
                f"got {mock_arr.shape}"
            )
        if self.uncleaned_data is None:
            uncleaned = np.zeros_like(mock_arr, dtype=float)
        else:
            uncleaned = np.asarray(self.uncleaned_data, dtype=float)
            if uncleaned.shape != mock_arr.shape:
                raise ValueError(
                    f"mock_data shape {mock_arr.shape} does not match "
                    f"uncleaned_data shape {uncleaned.shape}"
                )

        weights = self._resolve_pca_weights(mock_arr.shape)
        if isinstance(cleaned_data, str):
            if cleaned_data != "auto":
                raise ValueError("cleaned_data must be an array, None, or 'auto'")
            resolved_cleaned = (
                _compute_cleaned_data(
                    uncleaned,
                    self.N_fg,
                    weights,
                    self.mean_center_map,
                    self.R_mat,
                )
                if (self.project_combined and self.subtract_cleaned_data)
                else None
            )
        else:
            if cleaned_data is not None and not self.project_combined:
                raise ValueError("cleaned_data requires project_combined=True")
            resolved_cleaned = (
                None if cleaned_data is None else np.asarray(cleaned_data, dtype=float)
            )

        amp = float(self.mock_amplitude)
        if not np.isfinite(amp) or amp <= 0.0:
            raise ValueError(
                f"mock_amplitude must be a positive finite number, got {self.mock_amplitude!r}"
            )
        if self.mock_dilution is not None:
            dilution = np.asarray(self.mock_dilution, dtype=float) * amp
            valid_dilution = np.isfinite(dilution) & (dilution != 0)
            mock_inj = mock_arr * np.where(valid_dilution, dilution, 0.0)
        elif amp != 1.0:
            dilution = None
            valid_dilution = None
            mock_inj = mock_arr * amp
        else:
            dilution = None
            valid_dilution = None
            mock_inj = mock_arr

        if self.R_mat is None and self.project_combined:
            map_to_clean = uncleaned + mock_inj
            cleaned = pca_clean(
                map_to_clean,
                self.N_fg,
                weights=weights,
                mean_center=self.mean_center_map,
                ignore_nan=True,
            )
        else:
            cleaning_matrix = self.R_mat
            if cleaning_matrix is None:
                cleaning_matrix = get_pca_matrix(
                    uncleaned + mock_inj,
                    self.N_fg,
                    weights,
                    self.mean_center_map,
                )
            cleaned = apply_cleaning_matrix(
                mock_inj,
                uncleaned,
                cleaning_matrix,
                weights,
                self.mean_center_map,
                self.project_combined,
            )

        if resolved_cleaned is not None:
            cleaned = cleaned - resolved_cleaned

        if dilution is not None:
            cleaned = np.divide(
                cleaned,
                dilution,
                out=np.zeros_like(cleaned, dtype=float),
                where=valid_dilution,
            )
        elif amp != 1.0:
            cleaned = cleaned / amp
        return cleaned

    def measure_mock_transfer(
        self,
        mock_data: ArrayLike,
        kpar_edges: ArrayLike | None = None,
        *,
        mock_data_2: ArrayLike | None = None,
        map_weights: ArrayLike | None = None,
        include_geometric: bool = True,
        return_power_1d: bool = False,
        cleaned_data: ArrayLike | str | None = "auto",
    ):
        r"""
        Measure one realisation of the radial transfer function from a mock cube.

        Cleans ``mock_data`` via :meth:`clean_mock`, optionally weights the HI
        leg by ``map_weights`` (or ``self.map_weights``), resamples onto
        ``chi_u``, and computes the 1D LOS power ratio:

        - Auto / HI-only mode (``mock_data_2 is None``):
          :math:`\hat P_{1D}(w_{\rm HI} m_{\rm clean}, w_{\rm HI} m) / \hat P_{1D}(w_{\rm HI} m, w_{\rm HI} m)`.
        - Footprint-matched HI × galaxy mode (``mock_data_2`` is :math:`g_m`):
          :math:`\hat P_{1D}(w_{\rm HI} m_{\rm clean}, g_m) / \hat P_{1D}(w_{\rm HI} m, g_m)`.

        When ``include_geometric=True`` (default), multiplies by
        :meth:`geometric_transfer` to return the total radial transfer function.

        Parameters
        ----------
        mock_data : ArrayLike
            Mock HI sky cube :math:`m`, shape ``(nx, ny, n_ch)`` or
            ``(n_pix, n_ch)``.
        kpar_edges : ArrayLike, default None
            Bin edges in :math:`k_\parallel`, in Mpc^-1. Defaults to
            ``self.k1dbins``.
        mock_data_2 : ArrayLike, default None
            Optional second sky cube :math:`g_m` (e.g. footprint-matched painted
            galaxy cube :math:`D_m - \alpha_m R` from
            :func:`paint_galaxy_fkp_cube`), same shape as ``mock_data``.
        map_weights : ArrayLike, default None
            Optional HI-leg weight override (defaults to ``self.map_weights``).
        include_geometric : bool, default True
            Multiply :math:`T_{\rm clean}(k_\parallel)` by
            :math:`T_{\rm geom}(k_\parallel)`.
        return_power_1d : bool, default False
            Also return ``(power_orig, power_cleaned)``.
        cleaned_data : np.ndarray, "auto", or None, default "auto"
            Forwarded to :meth:`clean_mock`.

        Returns
        -------
        k1deff : NDArray[np.floating]
            Effective :math:`k_\parallel` bin centres, in Mpc^-1.
        tf : NDArray[np.floating]
            Radial transfer function per bin.
        power_orig : NDArray[np.floating], optional
            Original mock 1D LOS spectrum (when ``return_power_1d=True``).
        power_cleaned : NDArray[np.floating], optional
            Cleaned-mock 1D LOS cross-power (when ``return_power_1d=True``).
        """
        from .los import estimate_1d_power, resample_sightlines

        edges = (
            self.k1dbins if kpar_edges is None else np.asarray(kpar_edges, dtype=float)
        )
        if edges is None:
            raise ValueError(
                "kpar_edges must be provided (or set k1dbins on RadialTransferFunction)"
            )
        mock_orig = np.asarray(mock_data, dtype=float)
        mock_clean = self.clean_mock(mock_orig, cleaned_data=cleaned_data)

        w_hi_src = self.map_weights if map_weights is None else map_weights
        w_hi = self._resolve_cube_weights(w_hi_src, mock_orig.shape, "map_weights")
        if w_hi is not None:
            hi_orig = mock_orig * w_hi
            hi_clean = mock_clean * w_hi
        else:
            hi_orig = mock_orig
            hi_clean = mock_clean

        flat_orig = hi_orig.reshape(-1, hi_orig.shape[-1])
        flat_clean = hi_clean.reshape(-1, hi_clean.shape[-1])

        if mock_data_2 is not None:
            gal_arr = np.asarray(mock_data_2, dtype=float)
            if gal_arr.shape != mock_orig.shape:
                raise ValueError(
                    f"mock_data_2 shape {gal_arr.shape} does not match "
                    f"mock_data shape {mock_orig.shape}"
                )
            flat_gal = gal_arr.reshape(-1, gal_arr.shape[-1])
        else:
            flat_gal = None

        w_row = self._resolve_sightline_weights(
            flat_orig,
            flat_clean,
            mock_orig.shape,
            flat_other=flat_gal,
            has_map_weights=(w_hi is not None),
        )

        if self._chi_ch_input is not None:
            orig_u = resample_sightlines(flat_orig, self._chi_ch_input, self.chi_u)
            clean_u = resample_sightlines(flat_clean, self._chi_ch_input, self.chi_u)
            gal_u = (
                None
                if flat_gal is None
                else resample_sightlines(flat_gal, self._chi_ch_input, self.chi_u)
            )
        else:
            orig_u = flat_orig
            clean_u = flat_clean
            gal_u = flat_gal

        if gal_u is None:
            meas_orig = estimate_1d_power(
                orig_u,
                self.dchi_u,
                edges,
                weights_1=w_row,
                taper=self.taper,
                which="auto_1",
            )
            meas_cross = estimate_1d_power(
                clean_u,
                self.dchi_u,
                edges,
                data_2=orig_u,
                weights_1=w_row,
                weights_2=w_row,
                taper=self.taper,
                which="cross",
            )
        else:
            meas_orig = estimate_1d_power(
                orig_u,
                self.dchi_u,
                edges,
                data_2=gal_u,
                weights_1=w_row,
                weights_2=w_row,
                taper=self.taper,
                which="cross",
            )
            meas_cross = estimate_1d_power(
                clean_u,
                self.dchi_u,
                edges,
                data_2=gal_u,
                weights_1=w_row,
                weights_2=w_row,
                taper=self.taper,
                which="cross",
            )
        p_orig = np.asarray(meas_orig.power1d, dtype=float)
        p_cross = np.asarray(meas_cross.power1d, dtype=float)
        k1deff = np.asarray(meas_orig.k1deff, dtype=float)
        tf = np.divide(
            p_cross,
            p_orig,
            out=np.full_like(p_orig, np.nan, dtype=float),
            where=np.isfinite(p_orig) & (p_orig != 0.0),
        )
        if include_geometric:
            occ = meas_orig.nmodes > 0
            geom = np.full_like(tf, np.nan, dtype=float)
            if np.any(occ):
                geom[occ] = self.geometric_transfer(k1deff[occ])
            tf = tf * geom
        if return_power_1d:
            return k1deff, tf, p_orig, p_cross
        return k1deff, tf

    def set_cleaning_transfer(
        self,
        kpar: ArrayLike,
        tf_clean: ArrayLike,
        *,
        zero_dc: bool = True,
    ) -> "RadialTransferFunction":
        """
        Attach an empirical cleaning transfer :math:`T_{\rm clean}(k_\\parallel)`.

        Once set, :meth:`cleaning_transfer` returns the interpolated
        :math:`T_{\rm clean}(k_\\parallel)` (with a linear ramp from
        :math:`T_{\rm clean}(0) = 0` when ``zero_dc=True`` and a constant
        high-:math:`k_\\parallel` plateau), and :meth:`transfer` returns
        :math:`T_{\rm geom}(k_\\parallel)\\, T_{\rm clean}(k_\\parallel)`,
        allowing :class:`meer21cm.los.LineOfSightPowerSpectrum` and
        :class:`meer21cm.stack.Stacking` to apply the empirical cleaning
        transfer automatically.
        """
        k_arr = np.asarray(kpar, dtype=float).ravel()
        t_arr = np.asarray(tf_clean, dtype=float).ravel()
        if k_arr.size < 1 or k_arr.shape != t_arr.shape:
            raise ValueError(
                "kpar and tf_clean must be non-empty 1-D arrays of equal size"
            )
        good = np.isfinite(k_arr) & np.isfinite(t_arr)
        if not np.any(good):
            raise ValueError("kpar and tf_clean must contain at least one finite entry")
        order = np.argsort(k_arr[good])
        self._empirical_kpar = k_arr[good][order]
        self._empirical_tf_clean = t_arr[good][order]
        self._empirical_zero_dc = bool(zero_dc)
        return self

    def cleaning_transfer(
        self, k: ArrayLike, *, zero_dc: bool | None = None
    ) -> NDArray[np.floating]:
        r"""
        Empirical foreground-cleaning transfer :math:`T_{\rm clean}(k_\parallel)`
        alone (without the geometric channelisation/regridding factor
        :math:`T_{\rm geom}`).

        Intended for forward models that already integrate channelisation
        analytically, such as :meth:`meer21cm.stack.Stacking.model_1d_stack`
        and :meth:`meer21cm.stack.Stacking.model_3d_stack`. When no empirical
        cleaning transfer has been attached via :meth:`set_cleaning_transfer`,
        returns ones.

        Parameters
        ----------
        k : ArrayLike
            Line-of-sight wavenumbers in Mpc^-1.
        zero_dc : bool, optional
            If True, pin :math:`T_{\rm clean}(0) = 0` with a linear ramp up to
            the lowest measured bin (defaults to the ``zero_dc`` flag passed to
            :meth:`set_cleaning_transfer`, which defaults to ``True``).

        Returns
        -------
        NDArray[np.floating]
            Evaluated :math:`T_{\rm clean}(k_\parallel)` with the shape of
            ``np.atleast_1d(k).ravel()``.
        """
        k_arr = np.atleast_1d(np.asarray(k, dtype=float)).ravel()
        if self._empirical_kpar is None or self._empirical_tf_clean is None:
            return np.ones_like(k_arr, dtype=float)
        use_zero_dc = self._empirical_zero_dc if zero_dc is None else bool(zero_dc)
        k_knots = self._empirical_kpar
        t_knots = self._empirical_tf_clean
        if use_zero_dc and k_knots[0] > 0.0:
            k_knots = np.concatenate(([0.0], k_knots))
            t_knots = np.concatenate(([0.0], t_knots))
            return np.interp(k_arr, k_knots, t_knots, left=0.0, right=t_knots[-1])
        return np.interp(k_arr, k_knots, t_knots, left=t_knots[0], right=t_knots[-1])

    def get_mock_instance_attr_dict(
        self,
        ps,
        seed: int,
        *,
        highres_sim: int | None = None,
        upres_transverse: float = 4,
        upres_radial: float = 4,
        parallel_plane: bool = True,
        rsd_from_field: bool = False,
    ) -> dict:
        """Build a pickleable :class:`MockSimulation` attribute dict from ``ps``."""
        attr_dict = {}
        skymap = getattr(ps, "skymap", None)
        is_healpix = getattr(skymap, "format", "wcs") == "healpix"
        skip_attrs = {"wproj", "num_pix_x", "num_pix_y"} if is_healpix else {"hp_nside"}
        for attr in _RADIAL_MOCK_ATTRS:
            if attr in skip_attrs:
                continue
            try:
                val = getattr(ps, attr, None)
            except KeyError:
                val = None
            if val is not None:
                attr_dict[attr] = val
        attr_dict["seed"] = seed
        nu_min = getattr(ps, "nu_min", None)
        nu_max = getattr(ps, "nu_max", None)
        if nu_min is not None:
            attr_dict["nu_min"] = nu_min
        if nu_max is not None:
            attr_dict["nu_max"] = nu_max
        attr_dict["highres_sim"] = highres_sim
        attr_dict["parallel_plane"] = parallel_plane
        attr_dict["rsd_from_field"] = rsd_from_field
        attr_dict["downres_factor_radial"] = 1.0 / float(upres_radial)
        attr_dict["downres_factor_transverse"] = 1.0 / float(upres_transverse)
        hs = highres_sim if highres_sim is not None else 1
        kmax = getattr(ps, "kmax", None)
        if kmax is not None:
            attr_dict["kmax"] = kmax * hs
        num_kpoints = getattr(ps, "num_kpoints", None)
        if num_kpoints is not None:
            attr_dict["num_kpoints"] = num_kpoints * hs
        return attr_dict

    def get_arg_list_for_parallel(
        self,
        ps,
        seed_list,
        *,
        type: str = "auto",
        kpar_edges: ArrayLike | None = None,
        include_geometric: bool = True,
        return_power_1d: bool = False,
        unmask_during_mock: bool = False,
        mock_directory: str | None = None,
        convolve_loaded_mock: bool = False,
        hi_stem: str = "HI_mock_",
        gal_cat: str | None = None,
        gal_stem: str = "gal_mock_",
        discrete_source_dndz=None,
        centre_pixels: bool = True,
        highres_sim: int | None = None,
        upres_transverse: float = 4,
        upres_radial: float = 4,
        parallel_plane: bool = True,
        rsd_from_field: bool = False,
    ) -> list[tuple]:
        """Build pickleable argument tuples for :func:`run_radial_tf_calculation`."""
        mode = str(type).lower()
        if mode not in ("auto", "cross"):
            raise ValueError(f"type must be 'auto' or 'cross', got {type!r}")
        edges = (
            self.k1dbins if kpar_edges is None else np.asarray(kpar_edges, dtype=float)
        )
        if edges is None:
            raise ValueError(
                "kpar_edges must be provided (or set k1dbins on RadialTransferFunction)"
            )
        cleaned_data = self.get_cleaned_data()
        ra_range = getattr(ps, "ra_range", None)
        dec_range = getattr(ps, "dec_range", None)
        arg_list = []
        for seed in seed_list:
            mock_attr_dict = self.get_mock_instance_attr_dict(
                ps,
                seed,
                highres_sim=highres_sim,
                upres_transverse=upres_transverse,
                upres_radial=upres_radial,
                parallel_plane=parallel_plane,
                rsd_from_field=rsd_from_field,
            )
            if mode == "cross":
                if hasattr(ps, "ra_gal") and ps.ra_gal is not None:
                    mock_attr_dict.setdefault(
                        "num_discrete_source", int(np.asarray(ps.ra_gal).size)
                    )
                if (
                    hasattr(ps, "num_discrete_source")
                    and ps.num_discrete_source is not None
                ):
                    mock_attr_dict["num_discrete_source"] = int(ps.num_discrete_source)
            arg_list.append(
                (
                    mock_attr_dict,
                    self.chi_u,
                    self.dchi_u,
                    edges,
                    self._chi_ch_input,
                    (
                        None
                        if self.dchi_ch is None
                        else self.dchi_ch[np.argsort(np.argsort(self._chi_ch_input))]
                    ),
                    self.dchi_vox,
                    self.taper,
                    self.N_fg,
                    self.R_mat,
                    self.uncleaned_data,
                    self.pca_map_weights,
                    self.mean_center_map,
                    self.project_combined,
                    self.subtract_cleaned_data,
                    self.mock_dilution,
                    self.sightline_weights,
                    include_geometric,
                    return_power_1d,
                    unmask_during_mock,
                    ra_range,
                    dec_range,
                    mock_directory,
                    convolve_loaded_mock,
                    hi_stem,
                    cleaned_data,
                    self.mock_amplitude,
                    self.map_weights,
                    self.random_counts,
                    mode,
                    gal_cat,
                    gal_stem,
                    discrete_source_dndz,
                    centre_pixels,
                )
            )
        return arg_list

    def run(
        self,
        ps,
        seed_list,
        *,
        type: str = "auto",
        kpar_edges: ArrayLike | None = None,
        include_geometric: bool = True,
        return_power_1d: bool = False,
        pool: str = "multiprocessing",
        num_process: int | None = None,
        unmask_during_mock: bool = False,
        mock_directory: str | None = None,
        convolve_loaded_mock: bool = False,
        hi_stem: str = "HI_mock_",
        gal_cat: str | None = None,
        gal_stem: str = "gal_mock_",
        discrete_source_dndz=None,
        centre_pixels: bool = True,
        highres_sim: int | None = None,
        upres_transverse: float = 4,
        upres_radial: float = 4,
        parallel_plane: bool = True,
        rsd_from_field: bool = False,
    ) -> list:
        """
        Run the numerical radial transfer calculation across ``seed_list`` in parallel.

        Mirrors :meth:`TransferFunction.run`, sharing seed-independent arrays
        (including the precomputed ``cleaned_data`` cube :math:`R_d\\,d` and
        ``random_counts`` :math:`R`) once per worker process via
        :func:`_init_tf_worker`.

        Parameters
        ----------
        ps : object
            :class:`~meer21cm.stack.Stacking`,
            :class:`~meer21cm.los.LineOfSightPowerSpectrum`,
            :class:`~meer21cm.power.PowerSpectrum`, or
            :class:`~meer21cm.mock.MockSimulation` supplying survey and
            cosmology settings for mock generation.
        seed_list : sequence of int
            Seeds for the mock realisations.
        type : {'auto', 'cross'}, default 'auto'
            ``'auto'`` correlates HI against HI; ``'cross'`` correlates HI
            against the footprint-matched painted mock galaxy cube
            :math:`g_m = D_m - \\alpha_m R`.
        kpar_edges : ArrayLike, default None
            :math:`k_\\parallel` bin edges in Mpc^-1 (defaults to ``self.k1dbins``).
        include_geometric : bool, default True
            Return total radial transfer :math:`T_{\\rm geom} T_{\\rm clean}`
            (True) or cleaning-only transfer :math:`T_{\\rm clean}` (False).
        return_power_1d : bool, default False
            Include ``(power_orig, power_cleaned)`` per seed.
        pool : {'multiprocessing', 'mpi'}, default 'multiprocessing'
            Parallel execution pool.
        num_process : int, default None
            Number of worker processes.

        Returns
        -------
        results_arr : list
            One sublist per seed: ``[tf_1d]`` or
            ``[tf_1d, power_orig, power_cleaned]``.
        """
        if pool == "multiprocessing":
            pool_func = Pool
        elif pool == "mpi":
            from mpi4py.futures import MPIPoolExecutor

            pool_func = MPIPoolExecutor
        else:
            raise ValueError(f"Invalid pool: {pool}")
        seed_list = list(seed_list)
        if len(seed_list) == 0:
            return []
        shared_args = self.get_arg_list_for_parallel(
            ps,
            [seed_list[0]],
            type=type,
            kpar_edges=kpar_edges,
            include_geometric=include_geometric,
            return_power_1d=return_power_1d,
            unmask_during_mock=unmask_during_mock,
            mock_directory=mock_directory,
            convolve_loaded_mock=convolve_loaded_mock,
            hi_stem=hi_stem,
            gal_cat=gal_cat,
            gal_stem=gal_stem,
            discrete_source_dndz=discrete_source_dndz,
            centre_pixels=centre_pixels,
            highres_sim=highres_sim,
            upres_transverse=upres_transverse,
            upres_radial=upres_radial,
            parallel_plane=parallel_plane,
            rsd_from_field=rsd_from_field,
        )[0]
        with pool_func(
            num_process,
            initializer=_init_tf_worker,
            initargs=(run_radial_tf_calculation, shared_args),
        ) as work_pool:
            return list(work_pool.map(_run_tf_worker_for_seed, seed_list))

    # -- public --------------------------------------------------------
    def geometric_transfer(self, k: ArrayLike) -> NDArray[np.floating]:
        r"""
        Map-making radial transfer :math:`|T_{\rm geom}(k)|^2` (channelisation
        and regridding only, without ``clean_matrix`` or empirical cleaning).
        """
        return self._plane_wave_transfer(k, apply_clean_matrix=False)

    def transfer(self, k: ArrayLike) -> NDArray[np.floating]:
        """
        Power transfer :math:`|T(k)|^2` at the requested wavenumbers.

        When an empirical cleaning transfer has been attached via
        :meth:`set_cleaning_transfer`, returns
        :math:`T_{\\rm geom}(k)\\, T_{\\rm clean}(k)`. Otherwise evaluates the
        deterministic plane-wave chain (including ``clean_matrix`` when set).

        Parameters
        ----------
        k : ArrayLike
            Wavenumbers along the line of sight, in Mpc^-1.

        Returns
        -------
        NDArray[np.floating]
            ``|T(k)|^2``, with the same shape as ``np.atleast_1d(k).ravel()``.
        """
        if self._empirical_kpar is not None and self._empirical_tf_clean is not None:
            k_arr = np.atleast_1d(np.asarray(k, dtype=float)).ravel()
            geom = self.geometric_transfer(k_arr)
            clean = self.cleaning_transfer(k_arr)
            return geom * clean
        return self._plane_wave_transfer(k, apply_clean_matrix=True)

    def __call__(self, k: ArrayLike) -> NDArray[np.floating]:
        return self.transfer(k)
