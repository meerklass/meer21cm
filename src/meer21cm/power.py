"""
This module handles computation of power spectrum from gridded fields and its corresponding model power spectrum from theory.

The class :py:class:`~meer21cm.model.ModelPowerSpectrum` is the class for computing the model power spectrum of an LSS tracer field.

The class :py:class:`~meer21cm.estimator.FieldPowerSpectrum` is the class for computing the power spectrum of a gridded field from LSS data.

The class :py:class:`PowerSpectrum` coherently combines the two classes above,
and provides an interface for gridding the intensity mapping data as well as the galaxy catalogue to perform
power spectrum estimation and for auto-correlation and cross-correlation.

For a modular layout, see also :mod:`meer21cm.power_ops`, :mod:`meer21cm.grid`,
:mod:`meer21cm.estimator`, and :mod:`meer21cm.model`.
"""

import logging

import numpy as np
from scipy.signal import windows

from .estimator import FieldPowerSpectrum
from .grid import (
    LightconeGriddingMixin,
    fourier_window_for_assignment,
    interlace_two_fields,
    minimum_enclosing_box_of_lightcone,
    project_particle_to_regular_grid,
    shot_noise_correction_from_gridding,
)
from .model import ModelPowerSpectrum
from .power_ops import (
    BinningOperator,
    adjoint_window_conv_kernel,
    bin_3d_to_1d,
    bin_3d_to_cy,
    build_1d_binning_matrix,
    build_cy_binning_matrix,
    gaussian_beam_attenuation,
    get_fourier_density,
    get_gaussian_noise_floor,
    get_k_vector,
    get_modelpk_conv,
    get_power_spectrum,
    get_renormed_field,
    get_shot_noise,
    get_shot_noise_counts,
    get_shot_noise_galaxy,
    get_vec_mode,
    get_x_vector,
    power_weights_renorm,
    precompute_window_conv_kernel,
    step_window_attenuation,
)
from .util import (
    find_ch_id,
    freq_to_redshift,
    get_nd_slicer,
    legendre_polynomial_with_factor,
    omega_hi_to_average_temp,
    radec_to_indx,
    real_dtype_from_array,
    redshift_to_freq,
    tagging,
)

# Re-exports for backward compatibility (tests, docs, and ``from meer21cm.power import *``).
from .dataanalysis import Specification  # noqa: F401

logger = logging.getLogger(__name__)

__all__ = [
    "BinningOperator",
    "FieldPowerSpectrum",
    "ModelPowerSpectrum",
    "PowerSpectrum",
    "LightconeGriddingMixin",
    "Specification",
    "adjoint_window_conv_kernel",
    "bin_3d_to_1d",
    "bin_3d_to_cy",
    "build_1d_binning_matrix",
    "build_cy_binning_matrix",
    "find_ch_id",
    "fourier_window_for_assignment",
    "freq_to_redshift",
    "gaussian_beam_attenuation",
    "get_fourier_density",
    "get_gaussian_noise_floor",
    "get_k_vector",
    "get_modelpk_conv",
    "get_nd_slicer",
    "get_power_spectrum",
    "get_renormed_field",
    "get_shot_noise",
    "get_shot_noise_counts",
    "get_shot_noise_galaxy",
    "get_vec_mode",
    "get_x_vector",
    "interlace_two_fields",
    "legendre_polynomial_with_factor",
    "minimum_enclosing_box_of_lightcone",
    "omega_hi_to_average_temp",
    "power_weights_renorm",
    "project_particle_to_regular_grid",
    "radec_to_indx",
    "real_dtype_from_array",
    "redshift_to_freq",
    "step_window_attenuation",
    "tagging",
]


class PowerSpectrum(LightconeGriddingMixin, FieldPowerSpectrum, ModelPowerSpectrum):
    """
    The class for coherently combining the :class:`FieldPowerSpectrum` and :class:`ModelPowerSpectrum` classes, and
    providing an interface for gridding the intensity mapping data as well as the galaxy catalogue to perform
    power spectrum estimation and for auto-correlation and cross-correlation.

    Note that, while you can manually set most of the attributes such as the box length, the density field, the weights, etc.,
    the class is mainly used for first gridding the intensity mapping data and the galaxy catalogue to a rectangular grid field,
    which then set these attributes automatically. The usual input parameters are those of :class:`meer21cm.dataanalysis.Specification`.

    For usage, check the tutorial notebooks in the examples and cookbook sections.

    Parameters
    ----------
    field_1: np.ndarray, default None
        The density field of the first tracer.
    box_len: list of 3 floats.
        The length of the box along each axis.
    weights_field_1: np.ndarray, default None
        The field-level weights of the first tracer. Default is uniform weights.
    weights_grid_1: np.ndarray, default None
        The grid-level weights of the first tracer. Default is uniform weights.
    mean_center_1: bool, default False
        Whether to mean-center the first tracer field.
    unitless_1: bool, default False
        Whether to divide the first tracer field by its mean.
    field_2: np.ndarray, default None
        The density field of the second tracer.
        If None, calculation of the second tracer and the cross-correlation will be skipped.
    weights_field_2: np.ndarray, default None
        The field-level weights of the second tracer. Default is uniform weights.
    weights_grid_2: np.ndarray, default None
        The grid-level weights of the second tracer. Default is uniform weights.
    mean_center_2: bool, default False
        Whether to mean-center the second tracer field.
    unitless_2: bool, default False
        Whether to divide the second tracer field by its mean.
    k1dbins: list of floats, default None
        The bin edges of k in Mpc-1 for the 1D power spectrum.
    kmode: float, default None
        The mode of 3D k in Mpc-1 for the model calculation.
    mumode: float, default None
        The mu mode of each 3D k-mode for the model calculation.
    tracer_bias_1: float, default 1.0
        The linear bias of the first tracer.
    sigma_v_1: float, default 0.0
        The velocity dispersion of the first tracer in km/s.
    tracer_bias_2: float, default None
        The linear bias of the second tracer.
    sigma_v_2: float, default 0.0
        The velocity dispersion of the second tracer in km/s.
    include_beam: list, default [True, False]
        Whether to include the beam attenuation in the model calculation.
    fog_profile: str, default "lorentz"
        The shape of the finger-of-god profile to be used in the model calculation.
    cross_coeff: float, default 1.0
        The cross-correlation coefficient between the two tracers.
    model_k_from_field: bool, default True
        Whether to calculate the model k-mode ``self.kmode`` from the field k-mode ``self.k_mode``.
    mean_amp_1: float, default 1.0
        The mean amplitude of the first tracer.
    mean_amp_2: float, default 1.0
        The mean amplitude of the second tracer.
    sampling_resol: list, default None
        The sampling resolution of the field in Mpc.
        If ``sampling_resol`` is "auto", the sampling resolution will be set to the pixel size of the map.
    include_sky_sampling: list, default [True, False]
        Whether to include the sky sampling in the model calculation.
        If just a boolean is provided, it will be used for both tracers.
    downres_factor_transverse: float, default None
        The down-sampling factor for the transverse direction of the rectangular box for gridding.
    downres_factor_radial: float, default None
        The down-sampling factor for the radial direction of the rectangular box for gridding.
    init_box_from_map_data: bool, default False
        If True, the box dimensions will be calculated from the input data cube during initialization.
        You can always manually set the box dimensions later by ``self.get_enclosing_box()``.
    box_buffkick: float, default 5
        The buffer kick for the box on each side when gridding. In the unit of Mpc.
    compensate: list, default [False, False]
        Whether the gridded fields are compensated according to the mass assignment scheme.
        Note that the compensation is applied to the model power spectrum, and **not** to the gridded data fields.
    taper_func: function, default windows.blackmanharris
        The taper function to be applied to the gridded field.
        Note that the taper function is not automatically applied, and is only used when calling
        :meth:`PowerSpectrum.apply_taper_to_field`.
    kaiser_rsd: bool, default True
        Whether to include the RSD effect in the model calculation and mock simulation.
    grid_scheme: str, default "nnb"
        The grid scheme to be used for gridding.
        Can be "nnb", "cic", "tsc" or "pcs".
    interlace_shift: float, default 0.0
        The shift in the unit of grid cell size for interlacing.
    num_particle_per_pixel: int, default 1
        The number of random sampling particles for each sky map pixel.
    seed: int, default None
        The seed for the random number generator.
    kperpbins: list of floats, default None
        The bin edges of k_perp in Mpc-1 for the cylindrical average power spectrum.
    kparabins: list of floats, default None
        The bin edges of k_para in Mpc-1 for the cylindrical average power spectrum.
    flat_sky: bool, default False
        Whether to use the flat sky approximation.
    flat_sky_padding: list, default [0, 0, 0]
        The padding for the flat sky box.
    los : {'global', 'endpoint', 'firstpoint', 'midpoint'}, default 'global'
        Line-of-sight convention for field multipoles (see
        :class:`~meer21cm.estimator.FieldPowerSpectrum`). Only ``'global'``
        is implemented.
    **params: dict
        Additional parameters to be passed to the base class :class:`meer21cm.cosmology.CosmologyCalculator`.
    """

    def __init__(
        self,
        field_1=None,
        box_len=None,
        weights_field_1=None,
        weights_grid_1=None,
        mean_center_1=False,
        unitless_1=False,
        field_2=None,
        weights_field_2=None,
        weights_grid_2=None,
        mean_center_2=False,
        unitless_2=False,
        k1dbins=None,
        kmode=None,
        mumode=None,
        tracer_bias_1=1.0,
        sigma_v_1=0.0,
        tracer_bias_2=None,
        sigma_v_2=0.0,
        include_beam=[True, False],
        fog_profile="lorentz",
        cross_coeff=1.0,
        model_k_from_field=True,
        mean_amp_1=1.0,
        mean_amp_2=1.0,
        sampling_resol=None,
        include_sky_sampling=[True, False],
        downres_factor_transverse=1.2,
        downres_factor_radial=2.0,
        init_box_from_map_data=False,
        box_buffkick=5,
        compensate=[False, False],
        taper_func=windows.blackmanharris,
        kaiser_rsd=True,
        grid_scheme="nnb",
        interlace_shift=0.0,
        num_particle_per_pixel=1,
        seed=None,
        kperpbins=None,
        kparabins=None,
        flat_sky=False,
        flat_sky_padding=[0, 0, 0],
        k1dweights=None,
        los="global",
        **params,
    ):
        if seed is None:
            seed = np.random.randint(0, 2**32)
        self.seed = seed
        self.num_particle_per_pixel = num_particle_per_pixel
        if field_1 is None:
            if "box_ndim" in params.keys():
                field_1 = np.ones(params["box_ndim"])
            else:
                field_1 = np.ones([1, 1, 1])
        if box_len is None:
            box_len = np.array([1, 1, 1])
        # Initialise survey/cosmo/model first so Specification runs once with **params.
        ModelPowerSpectrum.__init__(
            self,
            kmode=kmode,
            mumode=mumode,
            tracer_bias_1=tracer_bias_1,
            sigma_v_1=sigma_v_1,
            tracer_bias_2=tracer_bias_2,
            sigma_v_2=sigma_v_2,
            include_beam=include_beam,
            fog_profile=fog_profile,
            cross_coeff=cross_coeff,
            weights_field_1=weights_field_1,
            weights_field_2=weights_field_2,
            weights_grid_1=weights_grid_1,
            weights_grid_2=weights_grid_2,
            mean_amp_1=mean_amp_1,
            mean_amp_2=mean_amp_2,
            sampling_resol=sampling_resol,
            include_sky_sampling=include_sky_sampling,
            kaiser_rsd=kaiser_rsd,
            compensate=compensate,
            **params,
        )
        self.model_k_from_field = model_k_from_field
        FieldPowerSpectrum.__init__(
            self,
            field_1,
            box_len,
            weights_1=weights_grid_1,
            mean_center_1=mean_center_1,
            unitless_1=unitless_1,
            field_2=field_2,
            weights_2=weights_grid_2,
            mean_center_2=mean_center_2,
            unitless_2=unitless_2,
            los=los,
            _skip_specification=True,
        )
        if model_k_from_field:
            self.propagate_field_k_to_model()
        self.k1dbins = k1dbins
        self.kperpbins = kperpbins
        self.kparabins = kparabins
        self.downres_factor_transverse = downres_factor_transverse
        self.downres_factor_radial = downres_factor_radial
        init_attr = [
            "_rot_mat_sky_to_box",
            "_pix_coor_in_cartesian",
            "_counts_in_box",
            "_flat_sky",
            "_box_origin",
            "_box_voxel_redshift",
            "_sky_to_box_matrix",
            "_box_to_sky_matrix",
        ]
        for attr in init_attr:
            setattr(self, attr, None)
        self.upgrade_sampling_from_gridding = False
        self.box_buffkick = box_buffkick
        self.taper_func = taper_func
        if init_box_from_map_data:
            self.get_enclosing_box()
        self.grid_scheme = grid_scheme
        self.interlace_shift = interlace_shift
        self.flat_sky = flat_sky
        self.flat_sky_padding = flat_sky_padding
        self.k1dweights = k1dweights
        self._random_paths = None
        self._selection_data_path = None
        self._selection_nside = None
        self._selection_z_edges = None
        self._selection_random_density = None
        self._selection_source_columns = (
            "WEIGHT_COMP",
            "WEIGHT_SYS",
            "WEIGHT_ZFAIL",
        )
        self._random_selection = None
        self._selection_angular = None
        self._selection_n_w = None
        self._binning_1d_cache = None
        self._binning_cy_cache = None

    def read_random_selection(
        self,
        random_paths,
        data_path=None,
        nside=512,
        z_edges=None,
        random_density_deg2=2500.0,
        source_weight_columns=("WEIGHT_COMP", "WEIGHT_SYS", "WEIGHT_ZFAIL"),
    ):
        """Store :math:`A(\\theta)` and :math:`n_w(z)` from random catalogues.

        The maps are not deposited on the intensity-mapping pixels. A later
        evaluation at simulation-cell centres is :meth:`MockSimulation.sky_selection_density`.

        Parameters
        ----------
        random_paths : sequence of path
            FITS random catalogues with ``RA``, ``DEC``, ``Z`` and ``WEIGHT``.
        data_path : path, optional
            Data catalogue used to normalise :math:`\\int n_w A\\,{\\rm d}V`.
        nside : int, default 512
            HEALPix resolution of :math:`A`.
        z_edges : array, optional
            Redshift shell edges. ``None`` uses 21 edges from the survey
            redshift range.
        random_density_deg2 : float, default 2500
            Nominal density of one random file, in deg\\(:sup:`-2`\\).
        source_weight_columns : sequence of str
            Columns multiplied into the shuffled source weight.

        Returns
        -------
        dict
            ``angular``, ``n_w``, ``z_edges``, ``nside``, ``data_weight``,
            ``random_weight`` and ``scale``.
        """
        from .io import selection_from_random_files

        if z_edges is None:
            z_edges = np.linspace(float(self.z_ch.min()), float(self.z_ch.max()), 21)
        self._random_paths = tuple(random_paths)
        self._selection_data_path = data_path
        self._selection_nside = int(nside)
        self._selection_z_edges = np.asarray(z_edges, dtype=float)
        self._selection_random_density = float(random_density_deg2)
        self._selection_source_columns = tuple(source_weight_columns)
        result = selection_from_random_files(
            self._random_paths,
            ra_range=self.ra_range,
            dec_range=self.dec_range,
            z_edges=self._selection_z_edges,
            cosmo=self.astropy_cosmo_true,
            data_path=data_path,
            nside=self._selection_nside,
            random_density_deg2=self._selection_random_density,
            source_weight_columns=self._selection_source_columns,
        )
        self._store_random_selection(result)
        return result

    def _store_random_selection(self, result):
        """Cache a selection dictionary and drop derived tracer fields.

        Parameters
        ----------
        result : dict
            Output of :func:`meer21cm.io.selection_from_random_files`.

        Returns
        -------
        None
        """
        self._random_selection = result
        self._selection_angular = np.asarray(result["angular"], dtype=float)
        self._selection_n_w = np.asarray(result["n_w"], dtype=float)
        self._selection_z_edges = np.asarray(result["z_edges"], dtype=float)
        self._selection_nside = int(result["nside"])
        if "selection_dep_attr" in dir(self):
            self.clean_cache(self.selection_dep_attr)
        if "discrete_dep_attr" in dir(self):
            self.clean_cache(self.discrete_dep_attr)

    @property
    @tagging("cosmo_model", "nu")
    def random_selection(self):
        """Angular map and radial density of the stored random catalogues.

        Recomputed when the selection inputs, the cosmology or the frequency
        axis change. The HEALPix map is not a function of the simulation box.

        Returns
        -------
        dict or None
            ``None`` until :meth:`read_random_selection` has been called.
            Otherwise the cached angular map, :math:`n_w` and shell edges.
        """
        if self._random_selection is not None:
            return self._random_selection
        if self._random_paths is None:
            return None
        if self._random_selection is None:
            from .io import selection_from_random_files

            z_edges = self._selection_z_edges
            if z_edges is None:
                z_edges = np.linspace(
                    float(self.z_ch.min()), float(self.z_ch.max()), 21
                )
            self._random_selection = selection_from_random_files(
                self._random_paths,
                ra_range=self.ra_range,
                dec_range=self.dec_range,
                z_edges=z_edges,
                cosmo=self.astropy_cosmo_true,
                data_path=self._selection_data_path,
                nside=self._selection_nside,
                random_density_deg2=self._selection_random_density,
                source_weight_columns=self._selection_source_columns,
            )
            stored = self._random_selection
            self._selection_angular = np.asarray(stored["angular"], dtype=float)
            self._selection_n_w = np.asarray(stored["n_w"], dtype=float)
            self._selection_z_edges = np.asarray(stored["z_edges"], dtype=float)
        return self._random_selection

    def _sync_model_k_from_field(self):
        """Propagate field k-modes to the model when both box geometry attrs exist."""
        if not getattr(self, "model_k_from_field", False):
            return
        box_len = getattr(self, "_box_len", None)
        box_ndim = getattr(self, "_box_ndim", None)
        if box_len is None or box_ndim is None:
            return
        self.propagate_field_k_to_model()

    @property
    def box_len(self):
        """
        The length of all sides of the box in Mpc.
        """
        return self._box_len

    @box_len.setter
    def box_len(self, value):
        self._box_len = value
        if "box_dep_attr" in dir(self):
            logger.debug(
                f"cleaning cache of {self.box_dep_attr} due to resetting box_len"
            )
            self.clean_cache(self.box_dep_attr)
        self._sync_model_k_from_field()

    @property
    def box_ndim(self):
        """
        The number of grids along each side of the enclosing box.
        To ensure even sampling of +k and -k modes, the number of grids along every axis needs to be odd.
        """
        return self._box_ndim

    @box_ndim.setter
    def box_ndim(self, value):
        self._box_ndim = value
        if "box_dep_attr" in dir(self):
            logger.debug(
                f"cleaning cache of {self.box_dep_attr} due to resetting box_ndim"
            )
            self.clean_cache(self.box_dep_attr)
        self._sync_model_k_from_field()

    @property
    def grid_scheme(self):
        """
        The grid scheme to be used for gridding.
        Can be "nnb", "cic", "tsc" or "pcs".
        """
        return self._grid_scheme

    @grid_scheme.setter
    def grid_scheme(self, value):
        self._grid_scheme = value
        if hasattr(self, "_sky_to_box_matrix"):
            self._sky_to_box_matrix = None
        for dep_name in ("tracer_1_dep_attr", "tracer_2_dep_attr"):
            if dep_name in dir(self):
                dep_attr = getattr(self, dep_name)
                logger.debug(
                    f"cleaning cache of {dep_attr} due to resetting grid_scheme"
                )
                self.clean_cache(dep_attr)

    def propagate_field_k_to_model(self):
        r"""
        Use field k-modes for the model, taking into account the Alcock–Paczynski effect.

        .. math::
            k_\perp^\text{fiducial} = k_\perp^\text{true} \times \alpha_\perp

            k_\parallel^\text{fiducial} = k_\parallel^\text{true} \times \alpha_\parallel

        """
        # use field kmode to propagate into model
        kperp = self.k_perp / self.alpha_perp
        kpara = self.k_para / self.alpha_parallel
        self.kmode = np.sqrt(kperp[:, :, None] ** 2 + kpara[None, None, :] ** 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            mu = np.nan_to_num(kpara[None, None, :] / self.kmode)
        self.mumode = np.clip(mu, -1.0, 1.0)

    @property
    @tagging("box")
    def binning_1d_cache(self):
        """Cached sparse 3D-to-1D :class:`BinningOperator` instances keyed by bin config."""
        if self._binning_1d_cache is None:
            self._binning_1d_cache = {}
        return self._binning_1d_cache

    @property
    @tagging("box")
    def binning_cy_cache(self):
        """Cached sparse 3D-to-cylindrical :class:`BinningOperator` instances keyed by bin config."""
        if self._binning_cy_cache is None:
            self._binning_cy_cache = {}
        return self._binning_cy_cache

    def _get_1d_binning_operator(
        self,
        k1dbins=None,
        k1dweights=None,
        k_xyz_min=None,
        k_xyz_max=None,
        k_perppara_min=None,
        k_perppara_max=None,
        multipole_ell=0,
        mu_model=None,
    ):
        """Return a cached sparse 3D-to-1D :class:`BinningOperator` for the requested cuts."""
        if k1dbins is None:
            k1dbins = self.k1dbins
        edges = np.asarray(k1dbins, dtype=float)
        if k1dweights is None:
            k1dweights = self.k1dweights
        w_key = (
            None
            if k1dweights is None
            else np.asarray(k1dweights, dtype=float).tobytes()
        )
        ell_int = int(multipole_ell)
        if ell_int == 0:
            mu_arr = None
            mu_key = None
        else:
            mu_src = self.mumode if mu_model is None else mu_model
            mu_arr = np.asarray(mu_src, dtype=float)
            mu_key = mu_arr.tobytes()

        def _norm_cut(c):
            return None if c is None else tuple(float(v) for v in c)

        key = (
            edges.tobytes(),
            w_key,
            _norm_cut(k_xyz_min),
            _norm_cut(k_xyz_max),
            _norm_cut(k_perppara_min),
            _norm_cut(k_perppara_max),
            ell_int,
            mu_key,
        )
        cache = self.binning_1d_cache
        if key not in cache:
            if k1dweights is None:
                eff_weights = np.ones_like(self.k_mode, dtype=float)
            else:
                eff_weights = np.array(k1dweights, dtype=float, copy=True)
            slicer = get_nd_slicer()
            if k_xyz_min is not None:
                for i in range(len(self.k_vec)):
                    eff_weights *= (np.abs(self.k_vec[i]) >= k_xyz_min[i])[slicer[i]]
            if k_xyz_max is not None:
                for i in range(len(self.k_vec)):
                    eff_weights *= (np.abs(self.k_vec[i]) <= k_xyz_max[i])[slicer[i]]
            if k_perppara_min is not None:
                eff_weights *= (np.abs(self.k_perp) >= k_perppara_min[0])[:, :, None]
                eff_weights *= (np.abs(self.k_para) >= k_perppara_min[1])[None, None, :]
            if k_perppara_max is not None:
                eff_weights *= (np.abs(self.k_perp) <= k_perppara_max[0])[:, :, None]
                eff_weights *= (np.abs(self.k_para) <= k_perppara_max[1])[None, None, :]
            eff_weights[0, 0, 0] = 0.0
            if ell_int == 0:
                mult_fac = None
            else:
                mult_fac = np.poly1d(legendre_polynomial_with_factor(ell_int))(mu_arr)
            cache[key] = build_1d_binning_matrix(
                self.k_mode,
                edges,
                weights=eff_weights,
                multipole_factor=mult_fac,
            )
        return cache[key]

    def _get_cy_binning_operator(
        self,
        kperpbins=None,
        kparabins=None,
        kcyweights=None,
        multipole_ell=0,
        mu_model=None,
    ):
        """Return a cached sparse 3D-to-cylindrical :class:`BinningOperator`."""
        if kperpbins is None:
            kperpbins = self.kperpbins
        if kparabins is None:
            kparabins = self.kparabins
        kp_edges = np.asarray(kperpbins, dtype=float)
        kz_edges = np.asarray(kparabins, dtype=float)
        w_key = (
            None
            if kcyweights is None
            else np.asarray(kcyweights, dtype=float).tobytes()
        )
        ell_int = int(multipole_ell)
        if ell_int == 0:
            mu_arr = None
            mu_key = None
        else:
            mu_src = self.mumode if mu_model is None else mu_model
            mu_arr = np.asarray(mu_src, dtype=float)
            mu_key = mu_arr.tobytes()

        key = (kp_edges.tobytes(), kz_edges.tobytes(), w_key, ell_int, mu_key)
        cache = self.binning_cy_cache
        if key not in cache:
            if kcyweights is None:
                eff_weights = np.ones_like(self.k_mode, dtype=float)
            else:
                eff_weights = np.array(kcyweights, dtype=float, copy=True)
            eff_weights[0, 0, 0] = 0.0
            if ell_int == 0:
                mult_fac = None
            else:
                mult_fac = np.poly1d(legendre_polynomial_with_factor(ell_int))(mu_arr)
            cache[key] = build_cy_binning_matrix(
                self.k_perp,
                self.k_para,
                kp_edges,
                kz_edges,
                weights=eff_weights,
                multipole_factor=mult_fac,
            )
        return cache[key]

    def get_1d_power(
        self,
        power3d,
        k1dbins=None,
        k1dweights=None,
        k_xyz_min=None,
        k_xyz_max=None,
        k_perppara_min=None,
        k_perppara_max=None,
        multipole_ell=0,
        mu_model=None,
    ):
        """
        Bin the 3D power spectrum into 1D power spectrum.
        If the input ``power3d`` is a string, it is assumed to be an attribute of the class,
        for example ``auto_power_3d_1``.
        Also see :meth:`meer21cm.power.bin_3d_to_1d` for more details.

        Uses a cached sparse binning matrix (:attr:`binning_1d_cache`) so
        repeated evaluations avoid recomputing bin indices.

        By default the 1D power spectrum is calculated for the monopole.
        Passing ``multipole_ell`` will calculate the 1D power spectrum for the given multipole.

        Parameters
        ----------
        power3d: np.ndarray or str
            The 3D power spectrum.
        k1dbins: np.ndarray, default None
            The bins for the 1D power spectrum. Default is the same as the class attribute.
        k1dweights: np.ndarray, default None
            The weights for the 3D power spectrum. Default is equal weights for every k-mode.
        k_xyz_min: list of size 3, default None
            The minimum k-mode for the 1D power spectrum in x, y, z directions.
        k_xyz_max: list of size 3, default None
            The maximum k-mode for the 1D power spectrum in x, y, z directions.
        k_perppara_min: list of size 2, default None
            The minimum k_perp and k_para for the 1D power spectrum.
        k_perppara_max: list of size 2, default None
            The maximum k_perp and k_para for the 1D power spectrum.
        multipole_ell: int, default 0
            The multipole order for the 1D power spectrum.
            By default the 1D power spectrum is calculated for the monopole.
        mu_model: np.ndarray, default None
            The mu-modes for the legendre polynomial.
            If None, use the class attribute ``mumode``.

        Returns
        -------
        power1d: np.ndarray
            The 1D power spectrum.
        k1deff: np.ndarray
            The effective k-mode for each bin.
        nmodes: np.ndarray
            The number of modes in each bin.
        """
        if isinstance(power3d, str):
            power3d = getattr(self, power3d)
        op = self._get_1d_binning_operator(
            k1dbins=k1dbins,
            k1dweights=k1dweights,
            k_xyz_min=k_xyz_min,
            k_xyz_max=k_xyz_max,
            k_perppara_min=k_perppara_min,
            k_perppara_max=k_perppara_max,
            multipole_ell=multipole_ell,
            mu_model=mu_model,
        )
        power1d = op.apply(power3d)
        return power1d, op.k_eff.copy(), op.nmodes.copy()

    def get_cy_power(
        self,
        power3d,
        kperpbins=None,
        kparabins=None,
        kcyweights=None,
        multipole_ell=0,
        mu_model=None,
    ):
        """
        Bin the 3D power spectrum into cylindrical k_perp-k_para power spectrum.
        If the input ``power3d`` is a string, it is assumed to be an attribute of the class,
        for example ``auto_power_3d_1``.
        Also see :meth:`meer21cm.power.bin_3d_to_cy` for more details.

        Uses a cached sparse cylindrical binning matrix
        (:attr:`binning_cy_cache`) so repeated evaluations avoid recomputing
        bin indices.

        Passing ``multipole_ell`` will calculate the cylindrical power spectrum multiplied by the Legendre polynomial.

        Parameters
        ----------
        power3d: np.ndarray or str
            The 3D power spectrum.
        kperpbins: np.ndarray, default None
            The k_perp bins for the cylindrical ps. Default is the same as the class attribute.
        kparabins: np.ndarray, default None
            The k_para bins for the cylindrical ps. Default is the same as the class attribute.
        kcyweights: np.ndarray, default None
            The weights for the 3D power spectrum. Default is equal weights for every k-mode.
        multipole_ell: int, default 0
            The multipole order for the cylindrical power spectrum.
            By default the cylindrical power spectrum is calculated for the monopole.
        mu_model: np.ndarray, default None
            The mu-modes for the legendre polynomial.
            If None, use the class attribute ``mumode``.

        Returns
        -------
        powercy: np.ndarray
            The cylindrical power spectrum.
        weightscy: np.ndarray
            The weights for the cylindrical k-modes.
        """
        if isinstance(power3d, str):
            power3d = getattr(self, power3d)
        op = self._get_cy_binning_operator(
            kperpbins=kperpbins,
            kparabins=kparabins,
            kcyweights=kcyweights,
            multipole_ell=multipole_ell,
            mu_model=mu_model,
        )
        powercy = op.apply(power3d)
        return powercy, op.weight_sum.copy()

    def map_sampling(self, sampling_resol=None, p=1):
        """
        The sampling window function from the map cube to be convolved with model power spectrum.
        This should correspond to the resolution of map-making on the sky and the frequency channel,
        **not** the resolution of the gridded field.

        Parameters
        ----------
        sampling_resol: list, default None
            The sampling resolution of the field in Mpc.
            Default is the class attribute ``sampling_resol``.
        p: int, default 1
            The index of assignment scheme.

        Returns
        -------
        B_sampling: np.ndarray.
            The sampling window function in 3D k-space.
        """
        if not self.has_resol:
            return 1.0
        k_x = self.k_vec[0][:, None, None]
        k_y = self.k_vec[1][None, :, None]
        k_para = self.k_mode * self.mumode
        if sampling_resol is None:
            sampling_resol = self.sampling_resol
        B_sampling = np.nan_to_num(
            step_window_attenuation(k_x, sampling_resol[0], p)
            * step_window_attenuation(k_y, sampling_resol[1], p)
            * step_window_attenuation(k_para, sampling_resol[2], p)
        )
        return B_sampling

    def _shot_noise_tracer(self, tracer):
        """Poisson shot noise of one tracer, including the mass-assignment factor.

        Parameters
        ----------
        tracer : int
            ``1`` or ``2``.

        Returns
        -------
        ndarray or None
            :math:`P_{\\rm shot}(\\mathbf{k})` on the Fourier grid. None when
            that tracer has no field. The zero mode is the white amplitude,
            because :math:`C_{\\rm MAS}(0) = 1`.
        """
        if tracer not in (1, 2):
            raise ValueError("tracer must be 1 or 2")
        data = getattr(self, f"field_{tracer}_D")
        if data is None:
            data = getattr(self, f"field_{tracer}")
        if data is None:
            return None
        amplitude = get_shot_noise_counts(
            data,
            self.box_len,
            weights_grid=self.get_weights_none_to_one(f"weights_{tracer}"),
            weights_field=self.get_weights_none_to_one(f"weights_field_{tracer}"),
            random_counts=getattr(self, f"field_{tracer}_R"),
            alpha=getattr(self, f"field_{tracer}_alpha"),
            unitless=bool(getattr(self, f"unitless_{tracer}")),
            data_counts_sq=getattr(self, f"field_{tracer}_D2"),
            random_counts_sq=getattr(self, f"field_{tracer}_R2"),
        )
        correction = shot_noise_correction_from_gridding(
            np.asarray(self.box_ndim), self.grid_scheme
        )
        return amplitude * correction

    @property
    def shot_noise_1(self):
        """Poisson shot noise of tracer 1 on the Fourier grid.

        Uses ``field_1_D`` when it is set, otherwise ``field_1``, together
        with ``weights_1``, ``weights_field_1``, ``field_1_R`` and
        ``field_1_alpha``. The Poisson variance is ``field_1_D2`` and
        ``field_1_R2``, the paint of the squared weights, when they are set. ``unitless_1``
        selects the mean-divided count formula.
        The result includes :math:`C_{\\rm MAS}(\\mathbf{k})`.

        Returns
        -------
        ndarray or None
            :math:`P_{\\rm shot}(\\mathbf{k})`. None when tracer 1 has no field.
        """
        return self._shot_noise_tracer(1)

    @property
    def shot_noise_2(self):
        """Poisson shot noise of tracer 2 on the Fourier grid.

        Uses ``field_2_D`` when it is set, otherwise ``field_2``, together
        Uses ``field_2_D`` when it is set, otherwise ``field_2``, together
        with ``weights_2``, ``weights_field_2``, ``field_2_R`` and
        ``field_2_alpha``. The Poisson variance is ``field_2_D2`` and
        ``field_2_R2``, the paint of the squared weights, when they are set. ``unitless_2``
        selects the mean-divided count formula. With ``field_2_has_random`` True the amplitude is that of
        :math:`F = D - \\alpha R`. The result includes
        :math:`C_{\\rm MAS}(\\mathbf{k})`.

        Returns
        -------
        ndarray or None
            :math:`P_{\\rm shot}(\\mathbf{k})`. None when tracer 2 has no field.
        """
        return self._shot_noise_tracer(2)

    def gridding_compensation(self):
        """
        The sampling window function to be compensated for the gridding mass assignment scheme.
        """
        return fourier_window_for_assignment(self.box_ndim, self.grid_scheme)

    @property
    def average_model_hi_temp(self):
        """
        Calculate the average HI brightness temperature in the map cube, taking care of redshift evolution and map sampling.
        Calculation is based on the true (fitted) cosmology.
        """
        t_bar = omega_hi_to_average_temp(
            self.omega_hi, z=self.z_ch, cosmo=self.astropy_cosmo_true
        )
        t_bar = (t_bar * self.w_HI.sum((0, 1))).sum() / self.w_HI.sum()
        return t_bar

    @property
    def model_hi_temp_in_box(self):
        """
        Based on the redshift dependence of Omega_HI, calculate
        the average HI brightness temperature for each grid in the rectangular box.
        This can be used in a way that the weighted average of the ``model_hi_temp_in_box``
        is used as the average t_bar in the model power spectrum (by passing it to ``mean_amp_1``),
        whereas the 3D ``model_hi_temp_in_box`` is used as the field weight to account for the effect of
        the redshift evolution of Omega_HI in the power spectrum.
        Calculation is based on the true (fitted) cosmology.
        """
        z_grid = self._box_voxel_redshift
        omega_hi_grid = self.omega_hi_z_func(z_grid)
        t_bar_grid = omega_hi_to_average_temp(
            omega_hi_grid, z=z_grid, cosmo=self.astropy_cosmo_true
        )
        return t_bar_grid

    def get_n_bar_correction(self):
        """
        Calculate the number density correction for the galaxy catalogue.
        """
        n_bar = self.ra_gal.size / self.survey_volume
        n_bar2 = (
            (self.field_2 * self.weights_2).sum()
            / self.weights_2.sum()
            / np.prod(self.box_resol)
        )
        return n_bar2 / n_bar

    def compile_model(
        self,
        *,
        observables=("cross",),
        ells=(0,),
        mode="1d",
        include_mean_amp=True,
        vary_beam="auto",
        vary_ap=False,
        k1dbins=None,
        k1dweights=None,
        k_xyz_min=None,
        k_xyz_max=None,
        k_perppara_min=None,
        k_perppara_max=None,
        kperpbins=None,
        kparabins=None,
        kcyweights=None,
        mu_convention="fiducial",
        transfer=None,
    ):
        """Compile a standalone, pickle-safe :class:`~meer21cm.compiled.CompiledPowerSpectrumModel`.

        Pre-contracts the exact Parseval adjoint of 3D survey-window
        convolution (:func:`~meer21cm.power_ops.get_modelpk_conv`) and 1D,
        multipole, or cylindrical binning so inference loops evaluate with
        zero 3D FFTs and no ``astropy`` / ``CAMB`` dependencies.

        See :meth:`meer21cm.compiled.CompiledPowerSpectrumModel.from_power_spectrum`
        for full parameter documentation.
        """
        from .compiled import CompiledPowerSpectrumModel

        return CompiledPowerSpectrumModel.from_power_spectrum(
            self,
            observables=observables,
            ells=ells,
            mode=mode,
            include_mean_amp=include_mean_amp,
            vary_beam=vary_beam,
            vary_ap=vary_ap,
            k1dbins=k1dbins,
            k1dweights=k1dweights,
            k_xyz_min=k_xyz_min,
            k_xyz_max=k_xyz_max,
            k_perppara_min=k_perppara_min,
            k_perppara_max=k_perppara_max,
            kperpbins=kperpbins,
            kparabins=kparabins,
            kcyweights=kcyweights,
            mu_convention=mu_convention,
            transfer=transfer,
        )
