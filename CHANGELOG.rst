Releases
========

dev
------

* add ``CompiledPowerSpectrumModel`` and ``CompiledMultipoleModel``
  (``meer21cm.compiled``, accessible via ``PowerSpectrum.compile_model`` and
  ``WindowedMultipoleModel.compile_model``): exact Parseval-adjoint compiled,
  pickle-safe vectorized forward models with zero 3D FFTs at evaluation time
  (supporting multi-observable 1D/multipole/cylindrical binning, varying dish
  beam ``beam_scale`` / ``sigma_beam_ch``, full Alcock--Paczynski
  ``alpha_perp`` / ``alpha_parallel``, ``f_growth``, and window-convolved shot
  noise), cached sparse 3D-to-1D/cylindrical ``BinningOperator`` matrices on
  ``PowerSpectrum`` (``binning_1d_cache``, ``binning_cy_cache``), automatic
  compiled and vectorized batch fast paths in ``SamplerEmcee`` and
  ``SamplerNautilus`` (with transparent fallback for CAMB cosmology
  parameters), and the ``compiled_power_inference`` cookbook notebook
* transfer function can load precomputed HI and galaxy mocks, return several
  multipoles, and apply the cleaning matrix to the combined map
* add ``LineOfSightPowerSpectrum`` (``meer21cm.los``): the one-dimensional
  line-of-sight estimator and its transverse-integral model
* add ``RadialTransferFunction`` and ``radial_transfer`` for the radial window
  of channel averaging and regridding, and extend ``RadialTransferFunction``
  (plus ``radial_cleaning_transfer``, ``paint_galaxy_fkp_cube``, and
  ``run_radial_tf_calculation``) with mock-injection foreground signal-loss
  transfer using :math:`R_{m+d}(m+d) - R_d\,d` in both HI × HI and
  footprint-matched HI × simulated-galaxy cross mode
  (``from_stacking``, ``mock_amplitude``, ``map_weights``, ``random_counts``,
  ``cleaning_transfer(zero_dc=True)``, and ``TransferFunction``-consistent
  defaults)
* add ``periodic_hann`` and ``taper_values``
* field-level Kaiser RSD uses the local plane-parallel operator
  :math:`f\,\hat n_i\hat n_j\partial_i u_j`
* replace the power-law negative-density remapping in
  ``MockSimulation.get_mock_tracer_position_in_box`` with
  ``positive_density_for_poisson`` (controlled by
  ``MockSimulation.negative_density_handling="rescale"`` or ``"clip"`` and
  reported via ``last_negative_density_info``), preventing clustering amplitude
  blowup under nonlinear high-bias ``rsd_from_field=True`` mocks
* harden ``Stacking`` (``meer21cm.stack``): fix ``stack_cubelet`` edge cases
  (``n_nearby=0`` and negative channel indices), add single-pass
  ``comoving_bin_indices`` / ``rebin_cube``, expose ``stack_rand``,
  ``stack_rand_weight``, ``stack_valid_mask``, ``s_parallel_mpc``, and bin
  metadata, support ``symmetrize=True`` and ``stack_weighting="quadratic"`` in
  correlation mode, and add ``read_rand_cat``, ``from_power_spectrum``, and
  ``project_1d`` / ``aperture_weights_2d``
* implement the exact channel-space forward model on ``Stacking``
  (``model_1d_power``, ``model_3d_stack``, ``model_1d_stack``,
  ``transverse_window``, ``azimuthal_pixel_window_lag``,
  ``beam_window_amplitude``, ``discrete_beam_window_amplitude``,
  ``channel_cross_covariance``, and ``contract_channel_covariance``) supporting
  :math:`|W_{\rm pix}|^2`, continuous or discrete-grid dish beams, non-separable
  3D map/galaxy weights, jagged comoving bins, and optional linear cleaning
  matrices :math:`\mathbb{M}` or empirical ``radial_transfer`` functions
  :math:`T_{\rm clean}(k_\parallel)`
* unify shared 1D transverse-projection modelling in ``meer21cm.los_model``
  (``TransverseProjectionModel``, ``azimuthal_pixel_window``, ``beam_window``,
  ``discrete_beam_window``, ``pixel_window_power``,
  ``channel_comoving_distances``, ``channel_comoving_widths``, and
  ``chi_nodes_and_weights``) shared via composition by both
  ``LineOfSightPowerSpectrum`` and ``Stacking``, with separable
  ``pixel_window_nodes`` / ``beam_window_nodes`` and
  ``eval_power_kmu_from_matter`` helpers
* store default ``radial_transfer``, ``clean_matrix``, ``aperture``,
  ``aperture_radius``, and ``aperture_weights`` directly on ``Stacking``
  (matching ``LineOfSightPowerSpectrum.radial_transfer``, with per-call
  overrides still supported), wire native ``@tagging`` cache invalidation into
  ``Stacking`` and ``LineOfSightPowerSpectrum`` (pair weights, pixel windows,
  real-space matter power, and sparse symmetric-key 1D lag operators via
  ``build_sym_lag_operators``), add the pickle-safe vectorized
  ``CompiledStackingModel`` (``Stacking.compile_1d_model``) for fast MCMC /
  ``nautilus`` inference, and add the ``los_and_stacking`` cookbook notebook
* add ``subtract_cleaned_data`` to ``TransferFunction`` (default ``True``): subtract the
  cleaned data map from each cleaned data + mock map, reducing the mock-to-mock scatter
  without changing the mean transfer function; ``run_tf_calculation_cross`` and
  ``run_tf_calculation_auto`` default to ``cleaned_data="auto"`` to match this behaviour
* ``project_combined`` now defaults to ``True`` in ``TransferFunction`` and its worker
  functions (breaking default change relative to prior mock-only projection; the 2019
  and 2021 L-band cookbooks explicitly pass ``project_combined=False`` to retain their
  legacy settings)

Fixes
+++++
* handle zero-weight and ``NaN`` frequency channels safely in
  ``apply_cleaning_matrix``, ``run_tf_calculation_auto``, and ``mock_dilution``
  rescaling so flagged channels do not propagate ``NaN`` across the cube
* promote data and mock cubes to ``float64`` before summing in transfer-function
  cleaning, and raise ``ValueError`` if an explicit ``cleaned_data`` array is passed
  to a transfer worker with ``project_combined=False``
* use log-log power-law extrapolation above ``kmax`` in
  ``CosmologyCalculator.get_matter_power_spectrum`` so
  ``matter_power_spectrum_fnc(k)`` stays strictly positive at high ``k``
  (preventing negative high-``k`` power and ``NaN`` lognormal fields on
  high-resolution lightcone boxes) while preserving ``k <= kmax`` behaviour
* paint lightcone voxels onto WCS pixel and channel centres in
  ``grid_field_to_sky_map`` (half-pixel sky offset and a half-channel
  stretch at the band edges)
* scale ``CRPIX`` from the pixel edge in ``create_udres_wproj`` so a
  resolution change keeps the same footprint

v0.10.0
-------
Features
++++++++
* build the FKP field ``F = D - alpha R`` in ``grid_gal_to_field(construct_fkp=True)``,
  keeping the painted data, randoms and alpha on ``field_i_D``, ``field_i_R`` and
  ``field_i_alpha`` when ``field_i_has_random`` is set
* add ``get_shot_noise_counts`` and expose it as ``shot_noise_1`` / ``shot_noise_2``,
  including the mass-assignment factor, for both a count field and an FKP field
* read a separable selection ``A(theta) n_w(z)`` from random catalogues
  (``selection_from_random_files``, ``PowerSpectrum.read_random_selection``) and evaluate it
  on the simulation box (``MockSimulation.sky_selection_density``, ``galaxy_selection``)
* add galaxy jackknife patches, one weighting convention across jackknife schemes, and
  reuse of a gridded field under a different mask

Enhancements
++++++++++++
* cache the enclosed source count and normalise ``dndz_renorm`` to that count
* refactor the stacking helpers
* add the jackknife cookbook, the multipole-k cookbook and citation metadata
* cover the FKP field, shot noise and selection with physics tests

Fixes
+++++
* pass ``field_mean`` through the observed-power renormalisation
* stop the real FFT from overweighting the ``k_z = 0`` mode in the lognormal variance
* correct the galaxy-window normalisation
* rename the smooth-window helpers and test tapering weights
* replace the deprecated Matplotlib ``get_cmap`` call

v0.9.0
------
Features
++++++++
* add opt-in multipole survey-window path (global plane-parallel): ``SmoothWindowEstimator``,
  ``DiscreteShellWindowMatrix``, and ``WindowedMultipoleModel``
* measure HI window multipoles from the selection / weight field; galaxy windows from Poisson randoms
* support continuous kernels ``smooth`` (Hankel / Wigner) and ``identity`` (discrete FFT ``μ``-selection only)
* add continuous theory multipoles via ``ModelPowerSpectrum.get_theory_multipoles_kmu`` /
  ``power_kmu`` hierarchy (beam / sampling / MAS deferred to the window path)
* add ``fftlog`` Hankel utilities for smooth-window transforms
* add multipole shell map / LOS stubs on ``FieldPowerSpectrum`` for future Yamamoto estimators
* add window-matrix plotting helpers ``plot_discrete_shell_window_row`` and
  ``plot_discrete_shell_window_matrix``
* optimize PR CI by running test/coverage only when source-impacting files change
* add Codecov carryforward configuration for flagged test coverage uploads
* switch CI change detection to latest-commit scope for docs-only follow-up commits

Enhancements
++++++++++++
* refactor power-spectrum code into ``estimator``, ``model``, ``grid``, and ``power_ops`` modules
* clarify ``power_kmu`` vs 3D ``get_modelpk_conv`` modelling paths for future multipole compatibility
* improve Poisson random galaxy generation for window / randoms workflows
* add explicit typing on the estimator module

Fixes
+++++
* remove a stray debug print from ``util._ra_range_is_subset_of``
* clarify that CI change detection checks only the latest commit diff (``HEAD^..HEAD``), so docs-only follow-up commits skip tests
* include workflow file changes in CI change detection so workflow edits trigger tests

v0.8.0
------
Features
++++++++
* add single/double precision option and robust single-precision `mu` bin edge handling
* add batch processing support in mock generation and gridding routines
* add auto range setting when reading maps and support flexible column names
* add Hartlap/Percival correction factors for inference
* add lazy imports for top-level package classes and add foreground tools/docs
* add additional validation/filter testing support and transfer-function utility updates

Enhancements
++++++++++++
* refactor cosmology and AP-parameter handling in model/matter power workflows
* improve transfer-function and simulation options, including optional high-resolution simulation inputs
* improve plotting/validation helper scripts and documentation notebooks

Bugfixes
++++++++
* fix `ps_type` propagation to both true and fiducial settings
* fix weighting, gridding, and ordering edge cases (including NaN handling)
* fix data-injection behavior when unclean maps are missing and improve mean-centering for `R_mat`
* fix model/cosmology dependency propagation and related growth-factor calls
* pin `katbeam` dependency to a known working commit

v0.7.0
------
Features
++++++++
* transfer function class
* parallelization for transfer function
* numerical transfer function calculation from cross and auto mock
* parameter fitting sampler class
* parallelization for parameter fitting
* support emcee and nautilus for sampling

Enhancements
++++++++++++
* allow k-mode cut in 1D power spectrum
* add validation tests 00 and 01 in paper

Bugfixes
++++++++
* fix a bug in FPS initialization
* fix a bug in incorrect sigma_z usage in model power calculation

v0.6.1
------
Features
++++++++
* allow dndz input for mock galaxy simulation
* allow flat-sky approximation in mock and ps calculation
* allow read in UHF pickle file

Bugfixes
++++++++
* fix a bug in get_enclosing_box

v0.6.0
------
Features
++++++++
* mock tracer positions
* new HI galaxy simulation class
* new cosmology parameter class

Enhancements
++++++++++++
* better RSD routine for lognormal simulation
* allow using baccoemu instead of camb

v0.5.0
------
Features
++++++++
* mock simulation
* consistent model power to mock to field power
* explicit dependency checks and cache
* different beam models

Enhancements
++++++++++++
* gridding now part of PS class
* consistent tests for sky map to power spectrum
* remove hiimtool dependency
* end-to-end test from input ps to final power spectrum estimation

v0.4.0
------
Features
++++++++
* a base class for better structure
* model power spectrum
* power spectrum weights and convolution

Enhancements
++++++++++++
* allows more flexibility in PCA
* more precise HI average temp

v0.3.0
------
Features
++++++++
* Gridding functionalities to grid sky map to regular grids
* Basic power spectrum estimation functionalities

Enhancements
++++++++++++
* find enclosing box functions migrated to grid module

v0.2.0
------

Features
++++++++
* MeerKLASS map i/o functionalities consistent with meerpower
* Basic cosmological calculator
* plot functionalities as a separate module
* telescope-related functions including beam size and convolution

Enhancements
++++++++++++
* consistent mean and covariance calculation in PCA

Bugfixes
++++++++
* Fixed a los-axis tranpose back issue

v0.1.1
------

Enhancements
++++++++++++
* allow fixed RA and Dec in lognormal simulations
* add calculation of angles between coorindates on the sphere


v0.1.0
------

Features
++++++++
* Generation of colored noise for simulating systematics
* A bit more docs

Enhancements
++++++++++++
* RSD effect in lognormal mocks based on Kaiser effects

Bugfixes
++++++++
* Fixed a mismatch of h unit in the lognormal simulation

v0.0.1
------
This is the first version

Features
++++++++
* Log-Normal and Poisson generation of HI galaxy signals based on HIMF and velocity dispersion
* Stacking in 3D space
* Calculating effective weights for correcting signal loss for PCA
* Simulation of synchrotron foreground emission using Haslam template
* Docs with API summary
* Unit test coverage
