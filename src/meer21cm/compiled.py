r"""Compiled, pickle-safe vectorized forward models for 3D power spectra and multipoles.

Provides standalone NumPy evaluators compiled from configured
:class:`~meer21cm.power.PowerSpectrum` and
:class:`~meer21cm.multipole_model.WindowedMultipoleModel` instances:

- :class:`CompiledPowerSpectrumModel` (built via
  :meth:`~meer21cm.power.PowerSpectrum.compile_model` or
  :meth:`CompiledPowerSpectrumModel.from_power_spectrum`): takes the exact
  Parseval adjoint of 3D survey-window convolution
  (:func:`~meer21cm.power_ops.get_modelpk_conv`) and 1D / multipole /
  cylindrical binning, eliminating **all 3D FFTs** and all ``astropy`` /
  ``CAMB`` references at evaluation time — including when varying the dish
  beam (``beam_scale`` / ``sigma_beam_ch``) or Alcock--Paczynski parameters
  (``alpha_perp``, ``alpha_parallel``).
- :class:`CompiledMultipoleModel` (built via
  :meth:`~meer21cm.multipole_model.WindowedMultipoleModel.compile_model` or
  :meth:`CompiledMultipoleModel.from_multipole_model`): compiles continuous
  Gauss--Legendre multipole theory plus an optional
  :class:`~meer21cm.smooth_window.DiscreteShellWindowMatrix` into a fast,
  vectorized, pickle-safe evaluator supporting fixed or varying AP parameters.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_matrix
from scipy.special import eval_legendre

from .power_ops import (
    adjoint_window_conv_kernel,
    precompute_window_conv_kernel,
    step_window_attenuation,
)

__all__ = [
    "COMPILED_MULTIPOLE_PARAMS",
    "COMPILED_POWER_PARAMS",
    "CompiledMultipoleModel",
    "CompiledPowerSpectrumModel",
]

COMPILED_POWER_PARAMS = frozenset(
    {
        "omega_hi",
        "tracer_bias_1",
        "tracer_bias_2",
        "cross_coeff",
        "sigma_v_1",
        "sigma_v_2",
        "f_growth",
        "beam_scale",
        "sigma_beam_ch",
        "alpha_perp",
        "alpha_parallel",
        "shot_noise_1",
        "shot_noise_2",
        "cross_shot_noise",
    }
)

COMPILED_MULTIPOLE_PARAMS = frozenset(
    {
        "omega_hi",
        "tracer_bias_1",
        "tracer_bias_2",
        "cross_coeff",
        "sigma_v_1",
        "sigma_v_2",
        "f_growth",
        "alpha_perp",
        "alpha_parallel",
        "shot_noise",
    }
)

_OBSERVABLE_ALIASES = {
    "auto_1": "auto_1",
    "hi-auto": "auto_1",
    "auto_2": "auto_2",
    "gg-auto": "auto_2",
    "cross": "cross",
}


def _canonical_observable(name: str) -> str:
    key = str(name).lower()
    if key not in _OBSERVABLE_ALIASES:
        raise ValueError(
            "Unknown observable %r; expected one of 'cross', 'auto_1' ('hi-auto'), "
            "or 'auto_2' ('gg-auto')" % (name,)
        )
    return _OBSERVABLE_ALIASES[key]


def _extract_matter_power_table(
    spec,
) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
    """Extract pure-NumPy ``(k_arr, pk_arr_no_ap)`` from ``spec.matter_power_spectrum_fnc``."""
    fnc = spec.matter_power_spectrum_fnc
    fid_ap_amp = float(1.0 / (float(spec.alpha_iso) ** 3))
    if hasattr(fnc, "x") and hasattr(fnc, "y"):
        k_arr = np.asarray(fnc.x, dtype=np.float64).copy()
        pk_arr = np.asarray(fnc.y, dtype=np.float64) / fid_ap_amp
    else:
        k_arr = np.geomspace(
            max(float(spec.kmin), 1e-6),
            float(spec.kmax),
            max(int(spec.num_kpoints), 64),
        )
        pk_arr = np.asarray(fnc(k_arr), dtype=np.float64) / fid_ap_amp
    return k_arr, pk_arr


def _eval_loglog_power(
    k: NDArray[np.floating],
    k_arr: NDArray[np.floating],
    pk_arr: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Pure-NumPy replica of :class:`~meer21cm.cosmology._LogLogPowerInterpolator`."""
    k_in = np.asarray(k, dtype=np.float64)
    k_min = float(k_arr[0])
    k_max = float(k_arr[-1])
    out = np.interp(k_in, k_arr, pk_arr)

    low = k_in < k_min
    if np.any(low):
        slope_lo = float((pk_arr[1] - pk_arr[0]) / (k_arr[1] - k_arr[0]))
        out[low] = pk_arr[0] + slope_lo * (k_in[low] - k_min)

    high = k_in > k_max
    if np.any(high):
        p_max = float(pk_arr[-1])
        high_slope = float(
            np.log(pk_arr[-1] / pk_arr[-2]) / np.log(k_arr[-1] / k_arr[-2])
        )
        out[high] = p_max * (k_in[high] / k_max) ** high_slope
    return out


def _mean_amp_scaling(spec, which: str, include_mean_amp: bool) -> tuple[float, int]:
    """Return ``(amp_fid, omega_hi_power)`` matching ``spec.mean_amp_value``."""
    if not include_mean_amp:
        return 1.0, 0
    omega_fid = float(spec.omega_hi_z_mean)
    m1_hi = (
        isinstance(spec.mean_amp_1, str)
        and "hi_temp" in spec.mean_amp_1.lower()
        and omega_fid != 0.0
    )
    m2_hi = (
        isinstance(spec.mean_amp_2, str)
        and "hi_temp" in spec.mean_amp_2.lower()
        and omega_fid != 0.0
    )
    if which == "auto_1":
        return float(spec.mean_amp_value(1) ** 2), 2 * int(m1_hi)
    if which == "auto_2":
        return float(spec.mean_amp_value(2) ** 2), 2 * int(m2_hi)
    return float(spec.mean_amp_value(1) * spec.mean_amp_value(2)), int(m1_hi) + int(
        m2_hi
    )


def _amp_scale(
    omega_hi: NDArray[np.floating],
    amp_fid: float,
    omega_hi_fid: float,
    omega_hi_power: int,
) -> NDArray[np.floating]:
    if omega_hi_power == 0:
        return np.full_like(omega_hi, amp_fid, dtype=float)
    ratio = omega_hi / omega_hi_fid
    if omega_hi_power == 1:
        return amp_fid * ratio
    return amp_fid * (ratio * ratio)


def _kaiser_coeffs(
    which: str,
    kaiser_rsd: bool,
    b1: NDArray[np.floating],
    b2: NDArray[np.floating],
    r_c: NDArray[np.floating],
    f_g: NDArray[np.floating],
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.floating]]:
    if which == "auto_1":
        c0 = b1 * b1
        c2 = (2.0 * f_g) * b1 if kaiser_rsd else 0.0 * b1
        c4 = (f_g * f_g) if kaiser_rsd else 0.0 * b1
    elif which == "auto_2":
        c0 = b2 * b2
        c2 = (2.0 * f_g) * b2 if kaiser_rsd else 0.0 * b2
        c4 = (f_g * f_g) if kaiser_rsd else 0.0 * b2
    else:
        c0 = b1 * b2 * r_c
        c2 = f_g * (b1 + b2) if kaiser_rsd else 0.0 * b1
        c4 = (f_g * f_g) if kaiser_rsd else 0.0 * b1
    return c0, c2, c4


def _fog_eval(
    kpar_sq: NDArray[np.floating],
    sigma_v: NDArray[np.floating],
    dv_to_dr: float,
    fog_profile: str,
) -> NDArray[np.floating]:
    sr2 = (dv_to_dr * sigma_v) ** 2
    arg = sr2 * kpar_sq
    if fog_profile == "lorentz":
        return 1.0 / np.sqrt(1.0 + arg)
    return np.exp(-0.5 * arg)


def _resolve_batch_params(
    raw: dict[str, Any],
) -> tuple[int, dict[str, NDArray[np.floating]]]:
    """Validate and broadcast scalar / 1D batch parameter arrays to common length ``N``."""
    batch_n: int | None = None
    arrs: dict[str, NDArray[np.floating]] = {}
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
    bcast = {
        name: np.broadcast_to(a, (batch_n,)).astype(float, copy=False)
        for name, a in arrs.items()
    }
    return batch_n, bcast


def _resolve_beam_scale_input(
    beam_scale,
    sigma_beam_ch,
    sigma_beam_ch_fid: float | None,
    sigma_beam_mpc_fid: float,
    sigma_beam_mpc_per_unit: float | None,
    vary_beam: bool,
    any_beam_active: bool,
):
    """Resolve mutually exclusive ``beam_scale`` / ``sigma_beam_ch`` into ``beam_scale``."""
    if beam_scale is not None and sigma_beam_ch is not None:
        raise ValueError("Pass either beam_scale or sigma_beam_ch, not both")
    if sigma_beam_ch is not None:
        if sigma_beam_ch_fid is None or sigma_beam_mpc_fid == 0.0:
            raise ValueError(
                "sigma_beam_ch cannot be varied when no fiducial sigma_beam_ch was set at compile time"
            )
        if sigma_beam_mpc_per_unit is not None:
            bs = (
                np.asarray(sigma_beam_ch, dtype=float)
                * float(sigma_beam_mpc_per_unit)
                / float(sigma_beam_mpc_fid)
            )
        else:
            bs = np.asarray(sigma_beam_ch, dtype=float) / float(sigma_beam_ch_fid)
    elif beam_scale is not None:
        bs = np.asarray(beam_scale, dtype=float)
    else:
        bs = np.asarray(1.0, dtype=float)
    if not np.all(np.isfinite(bs)) or np.any(bs < 0.0):
        raise ValueError("beam_scale / sigma_beam_ch must be finite and >= 0")
    if (not vary_beam) and any_beam_active and bool(np.any(bs != 1.0)):
        raise ValueError(
            "Cannot vary beam_scale / sigma_beam_ch when compiled with vary_beam=False; "
            "recompile with vary_beam=True"
        )
    return bs


class CompiledPowerSpectrumModel:
    r"""Standalone, pickle-safe vectorized evaluator for 3D-windowed :class:`PowerSpectrum` models.

    Compiled via :meth:`~meer21cm.power.PowerSpectrum.compile_model` or
    :meth:`from_power_spectrum`. Computes the exact Parseval adjoint of
    :func:`~meer21cm.power_ops.get_modelpk_conv` composed with 1D, multipole,
    or cylindrical binning, eliminating all 3D FFTs and all ``astropy`` /
    ``CAMB`` dependencies at evaluation time.

    Automatically selects the most compact exact representation:

    - **Tier 1** (``vary_beam=False, vary_ap=False``): collapses all transverse
      modes into ``(n_out, n_kz)`` matrices (~5--20 us/eval).
    - **Tier 2** (``vary_beam=True, vary_ap=False``): groups transverse modes by
      exact unique :math:`k_\perp^2` into ``(n_out, n_kperp_uniq, n_kz)``
      matrices (~0.03--0.1 ms/eval, exact for any ``beam_scale`` /
      ``sigma_beam_ch``).
    - **Tier 3** (``vary_ap=True``): stores the exact cylindrical adjoint
      tensor ``(n_out, n_kperp_uniq, n_kz)`` plus a pure-NumPy log-log
      :math:`P_{\rm m}(k)` table so full Alcock--Paczynski distortions
      (``alpha_perp``, ``alpha_parallel``) evaluate with zero 3D FFTs.
    """

    def __init__(
        self,
        *,
        mode: str,
        observables: tuple[str, ...],
        canonical_observables: tuple[str, ...],
        ells: tuple[int, ...],
        bin_shape: tuple[int, ...],
        k_eff: NDArray[np.floating] | None,
        nmodes: NDArray[np.integer],
        vary_beam: bool,
        vary_ap: bool,
        kaiser_rsd: bool,
        fog_profile: str,
        dv_to_dr: float,
        omega_hi_fid: float,
        tracer_bias_1: float,
        tracer_bias_2: float | None,
        cross_coeff: float,
        sigma_v_1: float,
        sigma_v_2: float,
        sigma_r_z1: float,
        sigma_r_z2: float,
        f_growth: float,
        alpha_perp_fid: float,
        alpha_parallel_fid: float,
        sigma_beam_mpc_fid: float,
        sigma_beam_ch_fid: float | None,
        sigma_beam_mpc_per_unit: float | None = None,
        include_mean_amp: bool = True,
        mu_convention: str = "fiducial",
        sampling_resol_z: float | None = None,
        k_para_fid: NDArray[np.floating] = (),
        k_perp_sq_uniq: NDArray[np.floating] | None = None,
        k_arr: NDArray[np.floating] | None = None,
        pk_arr_no_ap: NDArray[np.floating] | None = None,
        blocks: list[dict[str, Any]] = (),
    ):
        self.mode = str(mode)
        self.observables = tuple(str(o) for o in observables)
        self.canonical_observables = tuple(str(o) for o in canonical_observables)
        self.ells = tuple(int(e) for e in ells)
        self.bin_shape = tuple(int(s) for s in bin_shape)
        self.n_bins_per_block = int(np.prod(self.bin_shape))
        self.k_eff = None if k_eff is None else np.asarray(k_eff, dtype=float)
        self.nmodes = np.asarray(nmodes, dtype=int)
        self.vary_beam = bool(vary_beam)
        self.vary_ap = bool(vary_ap)
        self.kaiser_rsd = bool(kaiser_rsd)
        self.fog_profile = str(fog_profile)
        self.dv_to_dr = float(dv_to_dr)
        self.omega_hi_fid = float(omega_hi_fid)
        self.omega_hi = self.omega_hi_fid
        self.tracer_bias_1 = float(tracer_bias_1)
        self.tracer_bias_2 = None if tracer_bias_2 is None else float(tracer_bias_2)
        self.cross_coeff = float(cross_coeff)
        self.sigma_v_1 = float(sigma_v_1)
        self.sigma_v_2 = float(sigma_v_2)
        self.sigma_r_z1 = float(sigma_r_z1)
        self.sigma_r_z2 = float(sigma_r_z2)
        self.f_growth = float(f_growth)
        self.alpha_perp_fid = float(alpha_perp_fid)
        self.alpha_parallel_fid = float(alpha_parallel_fid)
        self.sigma_beam_mpc_fid = float(sigma_beam_mpc_fid)
        self.sigma_beam_ch_fid = (
            None if sigma_beam_ch_fid is None else float(sigma_beam_ch_fid)
        )
        self.sigma_beam_mpc_per_unit = (
            None if sigma_beam_mpc_per_unit is None else float(sigma_beam_mpc_per_unit)
        )
        self.include_mean_amp = bool(include_mean_amp)
        self.mu_convention = str(mu_convention)
        self.sampling_resol_z = (
            None if sampling_resol_z is None else float(sampling_resol_z)
        )
        self.k_para_fid = np.asarray(k_para_fid, dtype=float)
        self.k_para_true_fid = self.k_para_fid / self.alpha_parallel_fid
        self.k_para_true_fid_sq = self.k_para_true_fid * self.k_para_true_fid
        self.k_perp_sq_uniq = (
            None if k_perp_sq_uniq is None else np.asarray(k_perp_sq_uniq, dtype=float)
        )
        self.k_arr = None if k_arr is None else np.asarray(k_arr, dtype=float)
        self.pk_arr_no_ap = (
            None if pk_arr_no_ap is None else np.asarray(pk_arr_no_ap, dtype=float)
        )
        self.blocks = blocks
        self.n_out_total = sum(int(b["n_rows"]) for b in self.blocks)
        self._any_beam_active = any(
            int(b["beam_exp"]) > 0 and self.sigma_beam_mpc_fid > 0.0
            for b in self.blocks
        )

    @classmethod
    def from_power_spectrum(
        cls,
        ps,
        *,
        observables: Sequence[str] = ("cross",),
        ells: Sequence[int] = (0,),
        mode: str = "1d",
        include_mean_amp: bool = True,
        vary_beam: bool | str = "auto",
        vary_ap: bool = False,
        k1dbins: ArrayLike | None = None,
        k1dweights: ArrayLike | None = None,
        k_xyz_min: Sequence[float] | None = None,
        k_xyz_max: Sequence[float] | None = None,
        k_perppara_min: Sequence[float] | None = None,
        k_perppara_max: Sequence[float] | None = None,
        kperpbins: ArrayLike | None = None,
        kparabins: ArrayLike | None = None,
        kcyweights: ArrayLike | None = None,
        mu_convention: str = "fiducial",
        transfer: ArrayLike | dict[str, ArrayLike] | None = None,
    ) -> "CompiledPowerSpectrumModel":
        """Compile a :class:`CompiledPowerSpectrumModel` from a :class:`~meer21cm.power.PowerSpectrum`.

        Parameters
        ----------
        ps : PowerSpectrum
            Configured :class:`~meer21cm.power.PowerSpectrum` instance (with
            ``box_len``, ``box_ndim``, weights, cosmology, and bin edges set).
        observables : sequence of str, default ('cross',)
            Observables to compile into one vector: any combination of
            ``'cross'``, ``'auto_1'`` (or ``'hi-auto'``), and ``'auto_2'``
            (or ``'gg-auto'``).
        ells : sequence of int, default (0,)
            Legendre multipole orders binned via discrete FFT shells.
        mode : {'1d', 'cylindrical'}, default '1d'
            ``'1d'`` matches :meth:`~meer21cm.power.PowerSpectrum.get_1d_power`;
            ``'cylindrical'`` matches :meth:`~meer21cm.power.PowerSpectrum.get_cy_power`.
        include_mean_amp : bool, default True
            Multiply by ``mean_amp_1`` / ``mean_amp_2`` factors (scaling with
            ``omega_hi`` when ``mean_amp_i`` references an HI brightness
            temperature attribute).
        vary_beam : {'auto', True, False}, default 'auto'
            Keep exact unique-:math:`k_\\perp` structure for varying
            ``beam_scale`` / ``sigma_beam_ch``. ``'auto'`` enables it when any
            compiled observable has ``include_beam`` enabled and
            ``ps.sigma_beam_ch`` is set.
        vary_ap : bool, default False
            If True, compile Tier-3 exact cylindrical adjoint kernels and a
            pure-NumPy :math:`P_{\\rm m}(k)` table so ``alpha_perp`` and
            ``alpha_parallel`` can be varied with zero 3D FFTs.
        k1dbins, k1dweights, k_xyz_min, k_xyz_max, k_perppara_min, k_perppara_max
            Forwarded to 1D binning (defaulting to ``ps.k1dbins`` / ``ps.k1dweights``).
        kperpbins, kparabins, kcyweights
            Forwarded to cylindrical binning (defaulting to ``ps.kperpbins`` /
            ``ps.kparabins``).
        mu_convention : {'fiducial', 'model'}, default 'fiducial'
            Which :math:`\\mu` grid is used in the bin Legendre weights
            :math:`\\mathcal{L}_\\ell(\\mu)` for :math:`\\ell > 0`.
            ``'fiducial'`` uses ``ps.mu_mode`` (matching
            :meth:`~meer21cm.estimator.FieldPowerSpectrum.measure_multipoles`
            and real AP estimators); ``'model'`` uses ``ps.mumode`` at compile
            time. Identical for :math:`\\ell = 0` and when :math:`\\alpha = 1`.
        transfer : array_like or dict, optional
            Optional multiplicative transfer function applied to compiled
            output bins (either a 1D array of length ``n_total_out`` /
            ``n_bins_per_block`` or a dict keyed by observable name).

        Returns
        -------
        CompiledPowerSpectrumModel
        """
        mode_s = str(mode).lower()
        if mode_s not in ("1d", "cylindrical"):
            raise ValueError(f"mode must be '1d' or 'cylindrical', got {mode!r}")
        mu_conv = str(mu_convention).lower()
        if mu_conv not in ("fiducial", "model"):
            raise ValueError(
                f"mu_convention must be 'fiducial' or 'model', got {mu_convention!r}"
            )
        if isinstance(observables, str):
            obs_labels = (observables,)
        else:
            obs_labels = tuple(str(o) for o in observables)
        if len(obs_labels) == 0:
            raise ValueError("observables must be non-empty")
        canon_obs = tuple(_canonical_observable(o) for o in obs_labels)
        if (
            any(c in ("auto_2", "cross") for c in canon_obs)
            and ps.tracer_bias_2 is None
        ):
            raise ValueError(
                "tracer_bias_2 is not set, so 'auto_2' / 'cross' observables cannot be compiled"
            )
        ells_t = tuple(int(e) for e in ells)
        if len(ells_t) == 0:
            raise ValueError("ells must be non-empty")

        # Ensure model kmode/mumode are synced to field grid
        box_ndim = tuple(int(n) for n in ps.box_ndim)
        rfft_shape = (box_ndim[0], box_ndim[1], box_ndim[2] // 2 + 1)
        if (
            ps._kmode is None
            or tuple(np.asarray(ps._kmode).shape) != rfft_shape
            or ps._mumode is None
            or tuple(np.asarray(ps._mumode).shape) != rfft_shape
        ):
            ps.propagate_field_k_to_model()

        mu_for_bins = ps.mu_mode if mu_conv == "fiducial" else ps.mumode

        # Build sparse binning operators for each ell
        bin_ops = []
        for ell in ells_t:
            if mode_s == "1d":
                op = ps._get_1d_binning_operator(
                    k1dbins=k1dbins,
                    k1dweights=k1dweights,
                    k_xyz_min=k_xyz_min,
                    k_xyz_max=k_xyz_max,
                    k_perppara_min=k_perppara_min,
                    k_perppara_max=k_perppara_max,
                    multipole_ell=ell,
                    mu_model=mu_for_bins,
                )
            else:
                op = ps._get_cy_binning_operator(
                    kperpbins=kperpbins,
                    kparabins=kparabins,
                    kcyweights=kcyweights,
                    multipole_ell=ell,
                    mu_model=mu_for_bins,
                )
            bin_ops.append(op)

        bin_shape = bin_ops[0].bin_shape
        n_bins_ell = int(np.prod(bin_shape))
        k_eff = bin_ops[0].k_eff.copy() if mode_s == "1d" else None
        nmodes = bin_ops[0].nmodes.copy()

        # Check beam / sampling / compensation flags per observable
        inc_beam = np.asarray(ps.include_beam, dtype=int)
        inc_samp = np.asarray(ps.include_sky_sampling, dtype=int)
        inc_comp = np.asarray(ps.compensate, dtype=int)
        has_beam = ps.sigma_beam_ch is not None
        sigma_beam_mpc_fid = float(ps.sigma_beam_in_mpc) if has_beam else 0.0
        sigma_beam_ch_fid = float(np.mean(ps.sigma_beam_ch)) if has_beam else None
        sigma_beam_mpc_per_unit = (
            float(
                np.mean(
                    ps.astropy_cosmo_true.comoving_distance(ps.z_ch).to("Mpc").value
                )
                * (1.0 * ps.beam_unit).to("rad").value
            )
            if has_beam
            else None
        )

        beam_exps = []
        samp_exps = []
        comp_exps = []
        for c_obs in canon_obs:
            if c_obs == "auto_1":
                beam_exps.append(int(inc_beam[0]) * 2 if has_beam else 0)
                samp_exps.append(int(inc_samp[0]) * 2)
                comp_exps.append(int(inc_comp[0]) * 2)
            elif c_obs == "auto_2":
                beam_exps.append(int(inc_beam[1]) * 2 if has_beam else 0)
                samp_exps.append(int(inc_samp[1]) * 2)
                comp_exps.append(int(inc_comp[1]) * 2)
            else:
                beam_exps.append(int(inc_beam[0] + inc_beam[1]) if has_beam else 0)
                samp_exps.append(int(inc_samp[0] + inc_samp[1]))
                comp_exps.append(int(inc_comp[0] + inc_comp[1]))

        if isinstance(vary_beam, str):
            if vary_beam.lower() != "auto":
                raise ValueError(
                    f"vary_beam must be 'auto', True, or False, got {vary_beam!r}"
                )
            vary_beam_b = any(be > 0 for be in beam_exps) and sigma_beam_mpc_fid > 0.0
        else:
            vary_beam_b = bool(vary_beam)
        vary_ap_b = bool(vary_ap)

        # Shared fiducial 3D Fourier grid arrays
        nx, ny, nz_rfft = rfft_shape
        n_xy = nx * ny
        k_perp_fid_2d = np.asarray(ps.k_perp, dtype=float)
        k_para_fid = np.asarray(ps.k_para, dtype=float).ravel()
        k_perp_sq_flat = (k_perp_fid_2d * k_perp_fid_2d).ravel()

        need_kp_uniq = vary_beam_b or vary_ap_b
        if need_kp_uniq:
            kp_sq_uniq, kp_inv = np.unique(k_perp_sq_flat, return_inverse=True)
            n_kp_u = int(kp_sq_uniq.size)
            # Sparse (n_kp_u, n_xy) grouping indicator matrix
            g_kp = csr_matrix(
                (np.ones(n_xy, dtype=float), (kp_inv, np.arange(n_xy, dtype=int))),
                shape=(n_kp_u, n_xy),
                dtype=float,
            )
        else:
            kp_sq_uniq = None
            g_kp = None

        # Precompute fixed observational factors on rfft_shape
        b_comp_3d = np.broadcast_to(
            np.asarray(ps.gridding_compensation(), dtype=float), rfft_shape
        )
        if ps.has_resol:
            k_x = np.asarray(ps.k_vec[0], dtype=float)[:, None, None]
            k_y = np.asarray(ps.k_vec[1], dtype=float)[None, :, None]
            b_samp_xy_3d = np.broadcast_to(
                np.nan_to_num(
                    step_window_attenuation(k_x, ps.sampling_resol[0], 1)
                    * step_window_attenuation(k_y, ps.sampling_resol[1], 1)
                ),
                rfft_shape,
            )
            sampling_resol_z = float(ps.sampling_resol[2])
            b_samp_full_3d = np.broadcast_to(
                np.asarray(ps.map_sampling(), dtype=float), rfft_shape
            )
        else:
            b_samp_xy_3d = np.ones(rfft_shape, dtype=float)
            sampling_resol_z = None
            b_samp_full_3d = np.ones(rfft_shape, dtype=float)

        b_beam_fid_3d = (
            np.broadcast_to(np.asarray(ps.beam_attenuation(), dtype=float), rfft_shape)
            if has_beam
            else np.ones(rfft_shape, dtype=float)
        )

        # Cosmology / RSD scalars
        kaiser_rsd = bool(ps.kaiser_rsd)
        fog_profile = str(ps.fog_profile)
        dv_to_dr = float(ps.deltav_to_deltar(1.0))
        omega_hi_fid = float(ps.omega_hi_z_mean)
        f_growth = float(ps.f_growth_true)
        alpha_perp_fid = float(ps.alpha_perp)
        alpha_parallel_fid = float(ps.alpha_parallel)
        sigma_r_z1 = float(ps.deltaz_to_deltar(ps.sigma_z_1))
        sigma_r_z2 = float(ps.deltaz_to_deltar(ps.sigma_z_2))

        if vary_ap_b:
            k_arr, pk_arr_no_ap = _extract_matter_power_table(ps)
            pk_mm_fid_3d = None
            mu_fid_3d = None
            z1_fid_3d = None
            z2_fid_3d = None
        else:
            k_arr, pk_arr_no_ap = None, None
            pk_mm_fid_3d = np.asarray(ps.auto_power_matter_model_r, dtype=float)
            mu_fid_3d = np.asarray(ps.mumode, dtype=float)
            kmode_fid_3d = np.asarray(ps.kmode, dtype=float)
            z1_fid_3d = (
                np.asarray(
                    ps.fog_gaussian(sigma_r_z1, kmode=kmode_fid_3d, mumode=mu_fid_3d),
                    dtype=float,
                )
                if kaiser_rsd
                else np.ones(rfft_shape, dtype=float)
            )
            z2_fid_3d = (
                np.asarray(
                    ps.fog_gaussian(sigma_r_z2, kmode=kmode_fid_3d, mumode=mu_fid_3d),
                    dtype=float,
                )
                if kaiser_rsd
                else np.ones(rfft_shape, dtype=float)
            )

        # Resolve optional transfer multiplier per observable block
        n_rows_per_obs = len(ells_t) * n_bins_ell
        n_total_out = len(obs_labels) * n_rows_per_obs
        transfer_blocks: list[NDArray[np.floating] | None] = []
        if transfer is None:
            transfer_blocks = [None] * len(obs_labels)
        elif isinstance(transfer, dict):
            for lbl, c_obs in zip(obs_labels, canon_obs):
                t_val = transfer.get(lbl, transfer.get(c_obs))
                if t_val is None:
                    transfer_blocks.append(None)
                else:
                    t_arr = np.asarray(t_val, dtype=float).ravel()
                    if t_arr.size == n_bins_ell and len(ells_t) > 1:
                        t_arr = np.tile(t_arr, len(ells_t))
                    if t_arr.size != n_rows_per_obs:
                        raise ValueError(
                            f"transfer for {lbl!r} has length {t_arr.size}, "
                            f"expected {n_rows_per_obs}"
                        )
                    transfer_blocks.append(t_arr)
        else:
            t_arr = np.asarray(transfer, dtype=float).ravel()
            if t_arr.size == n_total_out:
                for i in range(len(obs_labels)):
                    transfer_blocks.append(
                        t_arr[i * n_rows_per_obs : (i + 1) * n_rows_per_obs].copy()
                    )
            elif t_arr.size == n_rows_per_obs:
                transfer_blocks = [t_arr.copy() for _ in obs_labels]
            elif t_arr.size == n_bins_ell:
                tiled = np.tile(t_arr, len(ells_t))
                transfer_blocks = [tiled.copy() for _ in obs_labels]
            else:
                raise ValueError(
                    f"transfer length ({t_arr.size}) does not match n_total_out "
                    f"({n_total_out}), n_rows_per_obs ({n_rows_per_obs}), or n_bins ({n_bins_ell})"
                )

        # Helper to fetch combined real-space weights per tracer matching model.py
        def _tracer_weights(idx: int):
            if (
                getattr(ps, f"weights_grid_{idx}", None) is None
                and getattr(ps, f"weights_field_{idx}", None) is None
            ):
                return None
            wg = ps.get_weights_none_to_one(f"weights_grid_{idx}")
            wf = ps.get_weights_none_to_one(f"weights_field_{idx}")
            return np.asarray(wf * wg, dtype=float)

        w_tot_1 = _tracer_weights(1)
        w_tot_2 = _tracer_weights(2)

        # Compile each observable block via exact Parseval adjoint of get_modelpk_conv
        blocks: list[dict[str, Any]] = []
        w_kernel_cache: dict[str, NDArray[np.floating] | None] = {}

        for obs_i, (lbl, c_obs, b_exp, s_exp, c_exp, tf_vec) in enumerate(
            zip(
                obs_labels,
                canon_obs,
                beam_exps,
                samp_exps,
                comp_exps,
                transfer_blocks,
            )
        ):
            if c_obs not in w_kernel_cache:
                if c_obs == "auto_1":
                    w_kernel_cache[c_obs] = precompute_window_conv_kernel(
                        w_tot_1, w_tot_1, renorm=True
                    )
                elif c_obs == "auto_2":
                    w_kernel_cache[c_obs] = precompute_window_conv_kernel(
                        w_tot_2, w_tot_2, renorm=True
                    )
                else:
                    w_kernel_cache[c_obs] = precompute_window_conv_kernel(
                        w_tot_1, w_tot_2, renorm=True
                    )
            w_real = w_kernel_cache[c_obs]

            # Build exact adjoint kernel K_adj[row, nx, ny, nz_rfft] for all (ell, bin)
            k_adj_rows = np.zeros((n_rows_per_obs,) + rfft_shape, dtype=float)
            empty_rows = np.zeros(n_rows_per_obs, dtype=bool)
            row_ptr = 0
            for op in bin_ops:
                w_sum_flat = op.weight_sum.ravel()
                for b_idx in range(n_bins_ell):
                    if w_sum_flat[b_idx] == 0.0:
                        empty_rows[row_ptr] = True
                    else:
                        u_row = op.matrix.getrow(b_idx).toarray().reshape(rfft_shape)
                        k_adj_rows[row_ptr] = adjoint_window_conv_kernel(
                            u_row, w_real, box_ndim
                        )
                    row_ptr += 1

            if tf_vec is not None:
                k_adj_rows *= tf_vec[:, None, None, None]

            # Response of a unit constant power cube (exact window-convolved shot noise)
            shot_resp = np.sum(k_adj_rows, axis=(1, 2, 3))

            amp_fid, omega_hi_power = _mean_amp_scaling(ps, c_obs, include_mean_amp)

            # Fixed 3D observational factors (excluding beam if vary_beam or vary_ap)
            fixed_3d = np.ones(rfft_shape, dtype=float)
            if c_exp > 0:
                fixed_3d = fixed_3d * (b_comp_3d**c_exp)
            if vary_ap_b:
                if s_exp > 0 and ps.has_resol:
                    fixed_3d = fixed_3d * (b_samp_xy_3d**s_exp)
                k_weighted = (k_adj_rows * fixed_3d[None, ...]).reshape(
                    n_rows_per_obs, n_xy, nz_rfft
                )
                # Compress (n_xy) -> (n_kp_u) via sparse indicator G
                k_cyl = np.empty((n_rows_per_obs, g_kp.shape[0], nz_rfft), dtype=float)
                for r_i in range(n_rows_per_obs):
                    k_cyl[r_i] = g_kp @ k_weighted[r_i]
                block = {
                    "label": lbl,
                    "canonical": c_obs,
                    "n_rows": n_rows_per_obs,
                    "empty_mask": empty_rows,
                    "amp_fid": amp_fid,
                    "omega_hi_power": omega_hi_power,
                    "beam_exp": b_exp,
                    "samp_exp": s_exp if ps.has_resol else 0,
                    "shot_resp": shot_resp,
                    "k_cyl": k_cyl,
                    "m_0": None,
                    "m_2": None,
                    "m_4": None,
                }
            else:
                if s_exp > 0 and ps.has_resol:
                    fixed_3d = fixed_3d * (b_samp_full_3d**s_exp)
                if (not vary_beam_b) and b_exp > 0:
                    fixed_3d = fixed_3d * (b_beam_fid_3d**b_exp)

                if c_obs == "auto_1":
                    z_prod = z1_fid_3d * z1_fid_3d
                elif c_obs == "auto_2":
                    z_prod = z2_fid_3d * z2_fid_3d
                else:
                    z_prod = z1_fid_3d * z2_fid_3d
                base_3d = pk_mm_fid_3d * z_prod * fixed_3d

                def _contract_3d(weight_3d):
                    prod = (k_adj_rows * weight_3d[None, ...]).reshape(
                        n_rows_per_obs, n_xy, nz_rfft
                    )
                    if vary_beam_b:
                        out = np.empty(
                            (n_rows_per_obs, g_kp.shape[0], nz_rfft), dtype=float
                        )
                        for r_i in range(n_rows_per_obs):
                            out[r_i] = g_kp @ prod[r_i]
                        return out
                    return np.sum(prod, axis=1)

                m_0 = _contract_3d(base_3d)
                if kaiser_rsd:
                    mu2 = mu_fid_3d * mu_fid_3d
                    m_2 = _contract_3d(base_3d * mu2)
                    m_4 = _contract_3d(base_3d * (mu2 * mu2))
                else:
                    m_2 = None
                    m_4 = None

                block = {
                    "label": lbl,
                    "canonical": c_obs,
                    "n_rows": n_rows_per_obs,
                    "empty_mask": empty_rows,
                    "amp_fid": amp_fid,
                    "omega_hi_power": omega_hi_power,
                    "beam_exp": b_exp,
                    "samp_exp": 0,
                    "shot_resp": shot_resp,
                    "k_cyl": None,
                    "m_0": m_0,
                    "m_2": m_2,
                    "m_4": m_4,
                }
            blocks.append(block)

        return cls(
            mode=mode_s,
            observables=obs_labels,
            canonical_observables=canon_obs,
            ells=ells_t,
            bin_shape=bin_shape,
            k_eff=k_eff,
            nmodes=nmodes,
            vary_beam=vary_beam_b,
            vary_ap=vary_ap_b,
            kaiser_rsd=kaiser_rsd,
            fog_profile=fog_profile,
            dv_to_dr=dv_to_dr,
            omega_hi_fid=omega_hi_fid,
            tracer_bias_1=float(ps.tracer_bias_1),
            tracer_bias_2=(
                None if ps.tracer_bias_2 is None else float(ps.tracer_bias_2)
            ),
            cross_coeff=float(ps.cross_coeff),
            sigma_v_1=float(ps.sigma_v_1),
            sigma_v_2=float(ps.sigma_v_2),
            sigma_r_z1=sigma_r_z1,
            sigma_r_z2=sigma_r_z2,
            f_growth=f_growth,
            alpha_perp_fid=alpha_perp_fid,
            alpha_parallel_fid=alpha_parallel_fid,
            sigma_beam_mpc_fid=sigma_beam_mpc_fid,
            sigma_beam_ch_fid=sigma_beam_ch_fid,
            sigma_beam_mpc_per_unit=sigma_beam_mpc_per_unit,
            include_mean_amp=include_mean_amp,
            mu_convention=mu_conv,
            sampling_resol_z=sampling_resol_z,
            k_para_fid=k_para_fid,
            k_perp_sq_uniq=kp_sq_uniq,
            k_arr=k_arr,
            pk_arr_no_ap=pk_arr_no_ap,
            blocks=blocks,
        )

    def _format_output(
        self, flat_batch: NDArray[np.floating], single: bool, return_dict: bool
    ):
        if not return_dict:
            return flat_batch[0] if single else flat_batch
        n_batch = flat_batch.shape[0]
        n_bins = self.n_bins_per_block
        out_dict: dict[Any, NDArray[np.floating]] = {}
        ptr = 0
        for blk in self.blocks:
            lbl = blk["label"]
            n_r = blk["n_rows"]
            sub = flat_batch[:, ptr : ptr + n_r]
            ptr += n_r
            if len(self.ells) == 1:
                arr = sub.reshape((n_batch,) + self.bin_shape)
                out_dict[lbl] = arr[0] if single else arr
            else:
                for e_i, ell in enumerate(self.ells):
                    arr = sub[:, e_i * n_bins : (e_i + 1) * n_bins].reshape(
                        (n_batch,) + self.bin_shape
                    )
                    out_dict[(lbl, ell)] = arr[0] if single else arr
        return out_dict

    def _eval_batch_internal(
        self,
        batch_n: int,
        bcast: dict[str, NDArray[np.floating]],
    ) -> NDArray[np.floating]:
        if batch_n == 0:
            return np.zeros((0, self.n_out_total), dtype=float)

        om = bcast["omega_hi"]
        b1 = bcast["tracer_bias_1"]
        b2 = bcast["tracer_bias_2"]
        rc = bcast["cross_coeff"]
        sv1 = bcast["sigma_v_1"]
        sv2 = bcast["sigma_v_2"]
        fg = bcast["f_growth"]
        bs = bcast["beam_scale"]
        a_perp = bcast["alpha_perp"]
        a_par = bcast["alpha_parallel"]
        sn_map = {
            "auto_1": bcast["shot_noise_1"],
            "auto_2": bcast["shot_noise_2"],
            "cross": bcast["cross_shot_noise"],
        }

        out_all = np.empty((batch_n, self.n_out_total), dtype=float)
        ptr = 0

        if not self.vary_ap:
            kpar_sq = self.k_para_true_fid_sq[None, :]
            if self.kaiser_rsd:
                fog1 = _fog_eval(kpar_sq, sv1[:, None], self.dv_to_dr, self.fog_profile)
                fog2 = _fog_eval(kpar_sq, sv2[:, None], self.dv_to_dr, self.fog_profile)
            else:
                fog1 = None
                fog2 = None

            beam_cache: dict[int, NDArray[np.floating]] = {}
            if self.vary_beam and self.k_perp_sq_uniq is not None:
                sb2 = (
                    bs[:, None] * (self.sigma_beam_mpc_fid / self.alpha_perp_fid)
                ) ** 2
                arg_b = -0.5 * sb2[:, :, None] * self.k_perp_sq_uniq[None, None, :]
                # Base exp(-0.5 * k_perp_true^2 * sigma_b^2) of shape (N, n_kp_u)
                beam_base = np.exp(arg_b[:, 0, :])
            else:
                beam_base = None

            for blk in self.blocks:
                c_obs = blk["canonical"]
                n_r = blk["n_rows"]
                amp = _amp_scale(
                    om, blk["amp_fid"], self.omega_hi_fid, blk["omega_hi_power"]
                )
                c0, c2, c4 = _kaiser_coeffs(c_obs, self.kaiser_rsd, b1, b2, rc, fg)

                if self.kaiser_rsd:
                    if c_obs == "auto_1":
                        fog = fog1 * fog1
                    elif c_obs == "auto_2":
                        fog = fog2 * fog2
                    else:
                        fog = fog1 * fog2
                    w0 = (amp * c0)[:, None] * fog
                    w2 = (amp * c2)[:, None] * fog
                    w4 = (amp * c4)[:, None] * fog
                else:
                    w0 = (amp * c0)[:, None] * np.ones(
                        (1, self.k_para_fid.size), dtype=float
                    )
                    w2 = None
                    w4 = None

                if not self.vary_beam:
                    # Tier 1: pure (N, n_kz) @ (n_kz, n_r) BLAS GEMM!
                    res = w0 @ blk["m_0"].T
                    if self.kaiser_rsd:
                        res = res + (w2 @ blk["m_2"].T) + (w4 @ blk["m_4"].T)
                else:
                    # Tier 2: contract unique k_perp with beam^b_exp, then k_z with fog
                    b_exp = int(blk["beam_exp"])
                    if b_exp == 0 or beam_base is None:
                        b_fac = np.ones(
                            (batch_n, self.k_perp_sq_uniq.size), dtype=float
                        )
                    else:
                        if b_exp not in beam_cache:
                            beam_cache[b_exp] = (
                                beam_base if b_exp == 1 else beam_base**b_exp
                            )
                        b_fac = beam_cache[b_exp]
                    # Contract (n_r, n_kp, n_kz) with b_fac (N, n_kp) and w (N, n_kz)
                    res = np.einsum("rpk,np,nk->nr", blk["m_0"], b_fac, w0)
                    if self.kaiser_rsd:
                        res = (
                            res
                            + np.einsum("rpk,np,nk->nr", blk["m_2"], b_fac, w2)
                            + np.einsum("rpk,np,nk->nr", blk["m_4"], b_fac, w4)
                        )

                sn_vals = sn_map[c_obs]
                if np.any(sn_vals != 0.0):
                    res = res + sn_vals[:, None] * blk["shot_resp"][None, :]
                if np.any(blk["empty_mask"]):
                    res[:, blk["empty_mask"]] = np.nan
                out_all[:, ptr : ptr + n_r] = res
                ptr += n_r
            return out_all

        # Tier 3: Full exact Alcock-Paczynski on compressed (n_kp_uniq, n_kz) grid (ZERO 3D FFTs)
        kp_sq_fid = self.k_perp_sq_uniq  # (n_kp_u,)
        kz_fid = self.k_para_fid  # (n_kz,)
        n_kp_u = kp_sq_fid.size
        n_kz = kz_fid.size

        # Broadcast to (N, n_kp_u, n_kz)
        kp_true_sq = kp_sq_fid[None, :, None] / (a_perp[:, None, None] ** 2)
        kz_true = kz_fid[None, None, :] / a_par[:, None, None]
        kz_true_sq = kz_true * kz_true
        k_true = np.sqrt(kp_true_sq + kz_true_sq)
        with np.errstate(divide="ignore", invalid="ignore"):
            mu_true = np.where(k_true > 0.0, kz_true / k_true, 0.0)
        mu_true = np.clip(mu_true, -1.0, 1.0)
        mu_true_sq = mu_true * mu_true

        ap_amp = 1.0 / (a_perp * a_perp * a_par)  # (N,)
        pk_mm = _eval_loglog_power(k_true, self.k_arr, self.pk_arr_no_ap) * (
            ap_amp[:, None, None]
        )

        if self.kaiser_rsd:
            fog1 = _fog_eval(
                kz_true_sq, sv1[:, None, None], self.dv_to_dr, self.fog_profile
            )
            fog2 = _fog_eval(
                kz_true_sq, sv2[:, None, None], self.dv_to_dr, self.fog_profile
            )
            z1 = (
                np.exp(-0.5 * (self.sigma_r_z1**2) * kz_true_sq)
                if self.sigma_r_z1 != 0.0
                else 1.0
            )
            z2 = (
                np.exp(-0.5 * (self.sigma_r_z2**2) * kz_true_sq)
                if self.sigma_r_z2 != 0.0
                else 1.0
            )
        else:
            fog1 = fog2 = z1 = z2 = None

        # Beam on k_perp_true (N, n_kp_u, 1)
        if self._any_beam_active:
            sb_mpc = bs[:, None, None] * self.sigma_beam_mpc_fid
            beam_base = np.exp(-0.5 * kp_true_sq * (sb_mpc * sb_mpc))
        else:
            beam_base = None

        # Radial map_sampling factor if active (matches PowerSpectrum.map_sampling)
        if self.sampling_resol_z is not None and any(
            int(b["samp_exp"]) > 0 for b in self.blocks
        ):
            k_fid = np.sqrt(kp_sq_fid[None, :, None] + (kz_fid * kz_fid)[None, None, :])
            k_para_samp = k_fid * mu_true
            b_samp_z = np.nan_to_num(
                step_window_attenuation(k_para_samp, self.sampling_resol_z, 1)
            )
        else:
            b_samp_z = None

        for blk in self.blocks:
            c_obs = blk["canonical"]
            n_r = blk["n_rows"]
            amp = _amp_scale(
                om, blk["amp_fid"], self.omega_hi_fid, blk["omega_hi_power"]
            )
            c0, c2, c4 = _kaiser_coeffs(c_obs, self.kaiser_rsd, b1, b2, rc, fg)

            if self.kaiser_rsd:
                kaiser = (
                    c0[:, None, None]
                    + c2[:, None, None] * mu_true_sq
                    + c4[:, None, None] * (mu_true_sq * mu_true_sq)
                )
                if c_obs == "auto_1":
                    p_grid = pk_mm * kaiser * (fog1 * fog1) * (z1 * z1)
                elif c_obs == "auto_2":
                    p_grid = pk_mm * kaiser * (fog2 * fog2) * (z2 * z2)
                else:
                    p_grid = pk_mm * kaiser * (fog1 * fog2) * (z1 * z2)
            else:
                p_grid = pk_mm * c0[:, None, None]

            p_grid = p_grid * amp[:, None, None]
            b_exp = int(blk["beam_exp"])
            if b_exp > 0 and beam_base is not None:
                p_grid = p_grid * (beam_base if b_exp == 1 else beam_base**b_exp)
            s_exp = int(blk["samp_exp"])
            if s_exp > 0 and b_samp_z is not None:
                p_grid = p_grid * (b_samp_z if s_exp == 1 else b_samp_z**s_exp)

            # Single BLAS GEMM: (N, n_kp_u * n_kz) @ (n_kp_u * n_kz, n_r)
            p_flat = p_grid.reshape(batch_n, n_kp_u * n_kz)
            k_flat = blk["k_cyl"].reshape(n_r, n_kp_u * n_kz)
            res = p_flat @ k_flat.T

            sn_vals = sn_map[c_obs]
            if np.any(sn_vals != 0.0):
                res = res + sn_vals[:, None] * blk["shot_resp"][None, :]
            if np.any(blk["empty_mask"]):
                res[:, blk["empty_mask"]] = np.nan
            out_all[:, ptr : ptr + n_r] = res
            ptr += n_r
        return out_all

    def predict(
        self,
        *,
        omega_hi: float | None = None,
        tracer_bias_1: float | None = None,
        tracer_bias_2: float | None = None,
        cross_coeff: float | None = None,
        sigma_v_1: float | None = None,
        sigma_v_2: float | None = None,
        f_growth: float | None = None,
        beam_scale: float | None = None,
        sigma_beam_ch: float | None = None,
        alpha_perp: float | None = None,
        alpha_parallel: float | None = None,
        shot_noise_1: float = 0.0,
        shot_noise_2: float = 0.0,
        cross_shot_noise: float = 0.0,
        return_dict: bool = False,
    ):
        """Evaluate the compiled model at a single parameter point.

        Omitted parameters default to their compiled fiducial values.
        """
        bs = _resolve_beam_scale_input(
            beam_scale,
            sigma_beam_ch,
            self.sigma_beam_ch_fid,
            self.sigma_beam_mpc_fid,
            self.sigma_beam_mpc_per_unit,
            self.vary_beam,
            self._any_beam_active,
        )
        ap_val = self.alpha_perp_fid if alpha_perp is None else float(alpha_perp)
        al_val = (
            self.alpha_parallel_fid if alpha_parallel is None else float(alpha_parallel)
        )
        if (
            not np.isfinite(ap_val)
            or ap_val <= 0.0
            or not np.isfinite(al_val)
            or al_val <= 0.0
        ):
            raise ValueError("alpha_perp and alpha_parallel must be finite and > 0")
        if (not self.vary_ap) and (
            ap_val != self.alpha_perp_fid or al_val != self.alpha_parallel_fid
        ):
            raise ValueError(
                "Cannot vary alpha_perp / alpha_parallel when compiled with vary_ap=False; "
                "recompile with vary_ap=True"
            )
        b2_default = 0.0 if self.tracer_bias_2 is None else self.tracer_bias_2
        bcast = {
            "omega_hi": np.array(
                [self.omega_hi_fid if omega_hi is None else float(omega_hi)]
            ),
            "tracer_bias_1": np.array(
                [self.tracer_bias_1 if tracer_bias_1 is None else float(tracer_bias_1)]
            ),
            "tracer_bias_2": np.array(
                [b2_default if tracer_bias_2 is None else float(tracer_bias_2)]
            ),
            "cross_coeff": np.array(
                [self.cross_coeff if cross_coeff is None else float(cross_coeff)]
            ),
            "sigma_v_1": np.array(
                [self.sigma_v_1 if sigma_v_1 is None else float(sigma_v_1)]
            ),
            "sigma_v_2": np.array(
                [self.sigma_v_2 if sigma_v_2 is None else float(sigma_v_2)]
            ),
            "f_growth": np.array(
                [self.f_growth if f_growth is None else float(f_growth)]
            ),
            "beam_scale": np.array([float(bs)]),
            "alpha_perp": np.array([ap_val]),
            "alpha_parallel": np.array([al_val]),
            "shot_noise_1": np.array([float(shot_noise_1)]),
            "shot_noise_2": np.array([float(shot_noise_2)]),
            "cross_shot_noise": np.array([float(cross_shot_noise)]),
        }
        flat = self._eval_batch_internal(1, bcast)
        return self._format_output(flat, single=True, return_dict=return_dict)

    def predict_batch(
        self,
        *,
        omega_hi=None,
        tracer_bias_1=None,
        tracer_bias_2=None,
        cross_coeff=None,
        sigma_v_1=None,
        sigma_v_2=None,
        f_growth=None,
        beam_scale=None,
        sigma_beam_ch=None,
        alpha_perp=None,
        alpha_parallel=None,
        shot_noise_1=0.0,
        shot_noise_2=0.0,
        cross_shot_noise=0.0,
        return_dict: bool = False,
    ):
        """Vectorized evaluation for a batch of ``N`` parameter points.

        Each parameter may be ``None`` (compiled fiducial), a scalar, or a 1D
        array of common length ``N``.
        """
        bs = _resolve_beam_scale_input(
            beam_scale,
            sigma_beam_ch,
            self.sigma_beam_ch_fid,
            self.sigma_beam_mpc_fid,
            self.sigma_beam_mpc_per_unit,
            self.vary_beam,
            self._any_beam_active,
        )
        b2_default = 0.0 if self.tracer_bias_2 is None else self.tracer_bias_2
        raw = {
            "omega_hi": self.omega_hi_fid if omega_hi is None else omega_hi,
            "tracer_bias_1": (
                self.tracer_bias_1 if tracer_bias_1 is None else tracer_bias_1
            ),
            "tracer_bias_2": b2_default if tracer_bias_2 is None else tracer_bias_2,
            "cross_coeff": self.cross_coeff if cross_coeff is None else cross_coeff,
            "sigma_v_1": self.sigma_v_1 if sigma_v_1 is None else sigma_v_1,
            "sigma_v_2": self.sigma_v_2 if sigma_v_2 is None else sigma_v_2,
            "f_growth": self.f_growth if f_growth is None else f_growth,
            "beam_scale": bs,
            "alpha_perp": self.alpha_perp_fid if alpha_perp is None else alpha_perp,
            "alpha_parallel": (
                self.alpha_parallel_fid if alpha_parallel is None else alpha_parallel
            ),
            "shot_noise_1": shot_noise_1,
            "shot_noise_2": shot_noise_2,
            "cross_shot_noise": cross_shot_noise,
        }
        batch_n, bcast = _resolve_batch_params(raw)
        if batch_n > 0:
            ap_arr = bcast["alpha_perp"]
            al_arr = bcast["alpha_parallel"]
            if (
                not np.all(np.isfinite(ap_arr))
                or np.any(ap_arr <= 0.0)
                or not np.all(np.isfinite(al_arr))
                or np.any(al_arr <= 0.0)
            ):
                raise ValueError(
                    "alpha_perp and alpha_parallel values must be finite and > 0"
                )
            if (not self.vary_ap) and (
                np.any(ap_arr != self.alpha_perp_fid)
                or np.any(al_arr != self.alpha_parallel_fid)
            ):
                raise ValueError(
                    "Cannot vary alpha_perp / alpha_parallel when compiled with vary_ap=False; "
                    "recompile with vary_ap=True"
                )
        flat = self._eval_batch_internal(batch_n, bcast)
        return self._format_output(flat, single=False, return_dict=return_dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize all compiled arrays and metadata to a plain Python dict."""
        blocks_copy = []
        for blk in self.blocks:
            b_out = dict(blk)
            for k in ("empty_mask", "shot_resp", "k_cyl", "m_0", "m_2", "m_4"):
                if b_out[k] is not None:
                    b_out[k] = b_out[k].copy()
            blocks_copy.append(b_out)
        return {
            "mode": self.mode,
            "observables": self.observables,
            "canonical_observables": self.canonical_observables,
            "ells": self.ells,
            "bin_shape": self.bin_shape,
            "k_eff": None if self.k_eff is None else self.k_eff.copy(),
            "nmodes": self.nmodes.copy(),
            "vary_beam": self.vary_beam,
            "vary_ap": self.vary_ap,
            "kaiser_rsd": self.kaiser_rsd,
            "fog_profile": self.fog_profile,
            "dv_to_dr": self.dv_to_dr,
            "omega_hi_fid": self.omega_hi_fid,
            "tracer_bias_1": self.tracer_bias_1,
            "tracer_bias_2": self.tracer_bias_2,
            "cross_coeff": self.cross_coeff,
            "sigma_v_1": self.sigma_v_1,
            "sigma_v_2": self.sigma_v_2,
            "sigma_r_z1": self.sigma_r_z1,
            "sigma_r_z2": self.sigma_r_z2,
            "f_growth": self.f_growth,
            "alpha_perp_fid": self.alpha_perp_fid,
            "alpha_parallel_fid": self.alpha_parallel_fid,
            "sigma_beam_mpc_fid": self.sigma_beam_mpc_fid,
            "sigma_beam_ch_fid": self.sigma_beam_ch_fid,
            "sigma_beam_mpc_per_unit": self.sigma_beam_mpc_per_unit,
            "include_mean_amp": self.include_mean_amp,
            "mu_convention": self.mu_convention,
            "sampling_resol_z": self.sampling_resol_z,
            "k_para_fid": self.k_para_fid.copy(),
            "k_perp_sq_uniq": (
                None if self.k_perp_sq_uniq is None else self.k_perp_sq_uniq.copy()
            ),
            "k_arr": None if self.k_arr is None else self.k_arr.copy(),
            "pk_arr_no_ap": (
                None if self.pk_arr_no_ap is None else self.pk_arr_no_ap.copy()
            ),
            "blocks": blocks_copy,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CompiledPowerSpectrumModel":
        """Reconstruct a :class:`CompiledPowerSpectrumModel` from :meth:`to_dict`."""
        return cls(**payload)

    def verify_against_power_spectrum(
        self,
        ps,
        *,
        test_points: Sequence[dict[str, float]] | None = None,
        k1dbins=None,
        k1dweights=None,
        k_xyz_min=None,
        k_xyz_max=None,
        k_perppara_min=None,
        k_perppara_max=None,
        kperpbins=None,
        kparabins=None,
        kcyweights=None,
        rtol: float = 1e-11,
        atol: float = 1e-15,
    ) -> float:
        """Verify compiled predictions against ``ps.get_1d_power`` / ``ps.get_cy_power``.

        Temporarily mutates ``ps`` at ``test_points`` (restoring all state in a
        ``finally`` block) and checks agreement within ``rtol`` / ``atol``.
        """
        if test_points is None:
            pts: list[dict[str, float]] = [
                {},
                {
                    "omega_hi": self.omega_hi_fid * 1.3,
                    "tracer_bias_1": self.tracer_bias_1 * 1.2,
                    "sigma_v_1": self.sigma_v_1 + 80.0,
                },
            ]
            if self.vary_beam and self._any_beam_active:
                pts[-1]["beam_scale"] = 1.15
            if self.tracer_bias_2 is not None:
                pt2: dict[str, float] = {
                    "omega_hi": self.omega_hi_fid * 0.75,
                    "tracer_bias_2": self.tracer_bias_2 * 0.85,
                    "cross_coeff": max(0.2, self.cross_coeff * 0.85),
                    "sigma_v_2": self.sigma_v_2 + 60.0,
                }
                if self.vary_beam and self._any_beam_active:
                    pt2["beam_scale"] = 0.88
                pts.append(pt2)
            test_points = pts

        saved = (
            (
                np.array(ps.omega_hi, copy=True)
                if isinstance(ps.omega_hi, np.ndarray)
                else ps.omega_hi
            ),
            ps.tracer_bias_1,
            ps.tracer_bias_2,
            ps.cross_coeff,
            ps.sigma_v_1,
            ps.sigma_v_2,
            None if ps.sigma_beam_ch is None else np.array(ps.sigma_beam_ch, copy=True),
        )
        base_beam = saved[6]
        max_rel_err = 0.0
        mu_ref = ps.mu_mode if self.mu_convention == "fiducial" else ps.mumode
        try:
            for pt in test_points:
                pred = self.predict(**pt)
                ps.omega_hi = pt.get("omega_hi", self.omega_hi_fid)
                ps.tracer_bias_1 = pt.get("tracer_bias_1", self.tracer_bias_1)
                if "tracer_bias_2" in pt or self.tracer_bias_2 is not None:
                    ps.tracer_bias_2 = pt.get("tracer_bias_2", self.tracer_bias_2)
                ps.cross_coeff = pt.get("cross_coeff", self.cross_coeff)
                ps.sigma_v_1 = pt.get("sigma_v_1", self.sigma_v_1)
                ps.sigma_v_2 = pt.get("sigma_v_2", self.sigma_v_2)
                if base_beam is not None:
                    if "sigma_beam_ch" in pt:
                        ps.sigma_beam_ch = float(pt["sigma_beam_ch"])
                    else:
                        ps.sigma_beam_ch = base_beam * float(pt.get("beam_scale", 1.0))

                ref_parts = []
                for c_obs in self.canonical_observables:
                    if c_obs == "auto_1":
                        p3d = ps.auto_power_tracer_1_model
                    elif c_obs == "auto_2":
                        p3d = ps.auto_power_tracer_2_model
                    else:
                        p3d = ps.cross_power_tracer_model
                    if not self.include_mean_amp:
                        amp_w, _ = _mean_amp_scaling(ps, c_obs, True)
                        p3d = p3d / amp_w
                    for ell in self.ells:
                        if self.mode == "1d":
                            p1d, _, _ = ps.get_1d_power(
                                p3d,
                                k1dbins=k1dbins,
                                k1dweights=k1dweights,
                                k_xyz_min=k_xyz_min,
                                k_xyz_max=k_xyz_max,
                                k_perppara_min=k_perppara_min,
                                k_perppara_max=k_perppara_max,
                                multipole_ell=ell,
                                mu_model=mu_ref,
                            )
                            ref_parts.append(p1d.ravel())
                        else:
                            pcy, _ = ps.get_cy_power(
                                p3d,
                                kperpbins=kperpbins,
                                kparabins=kparabins,
                                kcyweights=kcyweights,
                                multipole_ell=ell,
                                mu_model=mu_ref,
                            )
                            ref_parts.append(pcy.ravel())
                ref = np.concatenate(ref_parts)
                finite = np.isfinite(ref)
                assert np.array_equal(finite, np.isfinite(pred))
                if np.any(finite):
                    diff = float(np.max(np.abs(pred[finite] - ref[finite])))
                    scale = max(float(np.max(np.abs(ref[finite]))), atol)
                    rel = diff / scale
                    max_rel_err = max(max_rel_err, rel)
                    if diff > atol + rtol * scale:
                        raise AssertionError(
                            f"CompiledPowerSpectrumModel mismatch at {pt!r}: "
                            f"max abs diff {diff:.3e}, rel {rel:.3e} > {rtol:.3e}"
                        )
        finally:
            (
                ps.omega_hi,
                ps.tracer_bias_1,
                ps.tracer_bias_2,
                ps.cross_coeff,
                ps.sigma_v_1,
                ps.sigma_v_2,
                orig_beam,
            ) = saved
            ps.sigma_beam_ch = orig_beam
        return max_rel_err


class CompiledMultipoleModel:
    r"""Standalone, pickle-safe vectorized evaluator for :class:`~meer21cm.multipole_model.WindowedMultipoleModel`.

    Compiled via :meth:`~meer21cm.multipole_model.WindowedMultipoleModel.compile_model`
    or :meth:`from_multipole_model`. Evaluates continuous Gauss--Legendre
    multipole theory optionally convolved with a
    :class:`~meer21cm.smooth_window.DiscreteShellWindowMatrix` in sub-millisecond
    time with zero ``astropy`` / ``CAMB`` references, supporting both fixed AP
    (``vary_ap=False``) and full Alcock--Paczynski distortions
    (``vary_ap=True``).
    """

    def __init__(
        self,
        *,
        which: str,
        ells: tuple[int, ...],
        k_in: NDArray[np.floating],
        k_out: NDArray[np.floating] | None,
        nmodes: NDArray[np.floating] | None,
        mu_nodes: NDArray[np.floating],
        mu_weights: NDArray[np.floating],
        leg_proj: NDArray[np.floating],
        window_matrix: NDArray[np.floating] | None,
        vary_ap: bool,
        include_mean_amp: bool,
        amp_fid: float,
        omega_hi_fid: float,
        omega_hi_power: int,
        tracer_bias_1: float,
        tracer_bias_2: float | None,
        cross_coeff: float,
        sigma_v_1: float,
        sigma_v_2: float,
        sigma_r_z1: float,
        sigma_r_z2: float,
        f_growth: float,
        kaiser_rsd: bool,
        fog_profile: str,
        dv_to_dr: float,
        alpha_perp_fid: float,
        alpha_parallel_fid: float,
        k_arr: NDArray[np.floating] | None,
        pk_arr_no_ap: NDArray[np.floating] | None,
        pm_0: NDArray[np.floating] | None,
        pm_2: NDArray[np.floating] | None,
        pm_4: NDArray[np.floating] | None,
    ):
        self.which = str(which).lower()
        self.ells = tuple(int(e) for e in ells)
        self.k_in = np.asarray(k_in, dtype=float)
        self.k_out = None if k_out is None else np.asarray(k_out, dtype=float)
        self.nmodes = None if nmodes is None else np.asarray(nmodes, dtype=float)
        self.mu_nodes = np.asarray(mu_nodes, dtype=float)
        self.mu_weights = np.asarray(mu_weights, dtype=float)
        self.leg_proj = np.asarray(leg_proj, dtype=float)  # (n_ell, n_mu)
        self.window_matrix = (
            None if window_matrix is None else np.asarray(window_matrix, dtype=float)
        )
        self.vary_ap = bool(vary_ap)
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
        self.sigma_r_z1 = float(sigma_r_z1)
        self.sigma_r_z2 = float(sigma_r_z2)
        self.f_growth = float(f_growth)
        self.kaiser_rsd = bool(kaiser_rsd)
        self.fog_profile = str(fog_profile)
        self.dv_to_dr = float(dv_to_dr)
        self.alpha_perp_fid = float(alpha_perp_fid)
        self.alpha_parallel_fid = float(alpha_parallel_fid)
        self.k_arr = None if k_arr is None else np.asarray(k_arr, dtype=float)
        self.pk_arr_no_ap = (
            None if pk_arr_no_ap is None else np.asarray(pk_arr_no_ap, dtype=float)
        )
        self.pm_0 = None if pm_0 is None else np.asarray(pm_0, dtype=float)
        self.pm_2 = None if pm_2 is None else np.asarray(pm_2, dtype=float)
        self.pm_4 = None if pm_4 is None else np.asarray(pm_4, dtype=float)
        self.kpar_fid_sq = (self.k_in[:, None] * self.mu_nodes[None, :]) ** 2
        self.n_ell = len(self.ells)
        self.n_in = int(self.k_in.size)
        if self.window_matrix is not None:
            self.n_out_per_ell = int(self.window_matrix.shape[0] // self.n_ell)
            self.n_out_total = int(self.window_matrix.shape[0])
        else:
            self.n_out_per_ell = self.n_in
            self.n_out_total = self.n_ell * self.n_in

    @classmethod
    def from_multipole_model(
        cls,
        wmm,
        *,
        which: str = "auto_1",
        k_in: ArrayLike | None = None,
        ells: Sequence[int] | None = None,
        nmu: int = 64,
        apply_window: bool = True,
        include_mean_amp: bool = True,
        vary_ap: bool = False,
    ) -> "CompiledMultipoleModel":
        """Compile a :class:`CompiledMultipoleModel` from a :class:`~meer21cm.multipole_model.WindowedMultipoleModel`."""
        which_s = _canonical_observable(which)
        if which_s in ("auto_2", "cross") and wmm.tracer_bias_2 is None:
            raise ValueError(
                "tracer_bias_2 is not set, so 'auto_2' / 'cross' multipoles cannot be compiled"
            )
        ells_t = tuple(int(e) for e in (wmm.window_ells if ells is None else ells))
        if len(ells_t) == 0:
            raise ValueError("ells must be non-empty")
        k_in_src = wmm.k_in_window if k_in is None else k_in
        if k_in_src is None:
            raise ValueError(
                "k_in is required when no DiscreteShellWindowMatrix is attached"
            )
        k_in_arr = np.asarray(k_in_src, dtype=float).ravel()
        if k_in_arr.size == 0:
            raise ValueError("k_in must be non-empty")
        nmu_i = int(nmu)
        if nmu_i < 4:
            raise ValueError(f"nmu must be >= 4, got {nmu!r}")

        mu_nodes, mu_w = np.polynomial.legendre.leggauss(nmu_i)
        leg_proj = np.array(
            [
                (2 * ell + 1) / 2.0 * eval_legendre(ell, mu_nodes) * mu_w
                for ell in ells_t
            ],
            dtype=float,
        )

        win_mat = None
        k_out = None
        nmodes = None
        if apply_window and wmm.window_matrix is not None:
            win_mat = np.asarray(wmm.window_matrix, dtype=float).copy()
            if win_mat.shape[1] != len(ells_t) * k_in_arr.size:
                raise ValueError(
                    f"window_matrix column count ({win_mat.shape[1]}) does not match "
                    f"len(ells) * len(k_in) ({len(ells_t) * k_in_arr.size})"
                )
            if wmm.k_out is not None:
                k_out = np.asarray(wmm.k_out, dtype=float).copy()
            if (
                getattr(wmm, "_window_matrix_obj", None) is not None
                and wmm._window_matrix_obj.nmodes is not None
            ):
                nmodes = np.asarray(wmm._window_matrix_obj.nmodes, dtype=float).copy()

        kaiser_rsd = bool(wmm.kaiser_rsd)
        fog_profile = str(wmm.fog_profile)
        dv_to_dr = float(wmm.deltav_to_deltar(1.0))
        omega_hi_fid = float(wmm.omega_hi_z_mean)
        amp_fid, omega_hi_power = _mean_amp_scaling(wmm, which_s, include_mean_amp)
        sigma_r_z1 = float(wmm.deltaz_to_deltar(wmm.sigma_z_1))
        sigma_r_z2 = float(wmm.deltaz_to_deltar(wmm.sigma_z_2))
        alpha_perp_fid = float(wmm.alpha_perp)
        alpha_parallel_fid = float(wmm.alpha_parallel)
        vary_ap_b = bool(vary_ap)

        if vary_ap_b:
            k_arr, pk_arr_no_ap = _extract_matter_power_table(wmm)
            pm_0 = pm_2 = pm_4 = None
        else:
            k_arr = pk_arr_no_ap = None
            k_mesh = np.broadcast_to(k_in_arr[:, None], (k_in_arr.size, nmu_i))
            mu_mesh = np.broadcast_to(mu_nodes[None, :], (k_in_arr.size, nmu_i))
            pk_mm = np.asarray(wmm.matter_power_spectrum_fnc(k_mesh), dtype=float)
            if kaiser_rsd:
                kpar_sq = (k_mesh * mu_mesh) ** 2
                z1 = np.exp(-0.5 * (sigma_r_z1**2) * kpar_sq)
                z2 = np.exp(-0.5 * (sigma_r_z2**2) * kpar_sq)
                if which_s == "auto_1":
                    pk_base = pk_mm * (z1 * z1)
                elif which_s == "auto_2":
                    pk_base = pk_mm * (z2 * z2)
                else:
                    pk_base = pk_mm * (z1 * z2)
                mu2 = mu_mesh * mu_mesh
                pm_0 = pk_base
                pm_2 = pk_base * mu2
                pm_4 = pm_2 * mu2
            else:
                pm_0 = pk_mm
                pm_2 = None
                pm_4 = None

        return cls(
            which=which_s,
            ells=ells_t,
            k_in=k_in_arr,
            k_out=k_out,
            nmodes=nmodes,
            mu_nodes=mu_nodes,
            mu_weights=mu_w,
            leg_proj=leg_proj,
            window_matrix=win_mat,
            vary_ap=vary_ap_b,
            include_mean_amp=include_mean_amp,
            amp_fid=amp_fid,
            omega_hi_fid=omega_hi_fid,
            omega_hi_power=omega_hi_power,
            tracer_bias_1=float(wmm.tracer_bias_1),
            tracer_bias_2=(
                None if wmm.tracer_bias_2 is None else float(wmm.tracer_bias_2)
            ),
            cross_coeff=float(wmm.cross_coeff),
            sigma_v_1=float(wmm.sigma_v_1),
            sigma_v_2=float(wmm.sigma_v_2),
            sigma_r_z1=sigma_r_z1,
            sigma_r_z2=sigma_r_z2,
            f_growth=float(wmm.f_growth_true),
            kaiser_rsd=kaiser_rsd,
            fog_profile=fog_profile,
            dv_to_dr=dv_to_dr,
            alpha_perp_fid=alpha_perp_fid,
            alpha_parallel_fid=alpha_parallel_fid,
            k_arr=k_arr,
            pk_arr_no_ap=pk_arr_no_ap,
            pm_0=pm_0,
            pm_2=pm_2,
            pm_4=pm_4,
        )

    def _eval_batch_internal(
        self, batch_n: int, bcast: dict[str, NDArray[np.floating]]
    ) -> NDArray[np.floating]:
        if batch_n == 0:
            return np.zeros((0, self.n_out_total), dtype=float)

        om = bcast["omega_hi"]
        b1 = bcast["tracer_bias_1"]
        b2 = bcast["tracer_bias_2"]
        rc = bcast["cross_coeff"]
        sv1 = bcast["sigma_v_1"]
        sv2 = bcast["sigma_v_2"]
        fg = bcast["f_growth"]
        a_perp = bcast["alpha_perp"]
        a_par = bcast["alpha_parallel"]
        sn = bcast["shot_noise"]

        amp = _amp_scale(om, self.amp_fid, self.omega_hi_fid, self.omega_hi_power)
        c0, c2, c4 = _kaiser_coeffs(self.which, self.kaiser_rsd, b1, b2, rc, fg)

        if not self.vary_ap:
            if self.kaiser_rsd:
                kpar_sq = self.kpar_fid_sq[None, :, :]
                fog1 = _fog_eval(
                    kpar_sq, sv1[:, None, None], self.dv_to_dr, self.fog_profile
                )
                fog2 = _fog_eval(
                    kpar_sq, sv2[:, None, None], self.dv_to_dr, self.fog_profile
                )
                fog = (
                    fog1 * fog1
                    if self.which == "auto_1"
                    else (fog2 * fog2 if self.which == "auto_2" else fog1 * fog2)
                )
                p_kmu = (
                    c0[:, None, None] * self.pm_0[None, :, :]
                    + c2[:, None, None] * self.pm_2[None, :, :]
                    + c4[:, None, None] * self.pm_4[None, :, :]
                ) * (amp[:, None, None] * fog)
            else:
                p_kmu = (amp * c0)[:, None, None] * self.pm_0[None, :, :]
        else:
            # Exact continuous AP integral on Gauss-Legendre fiducial mu_nodes
            mu_fid = self.mu_nodes[None, None, :]  # (1, 1, n_mu)
            mu_fid_sq = mu_fid * mu_fid
            q_ap = (a_perp / a_par)[:, None, None]  # alpha_perp / alpha_parallel
            fac = np.sqrt(1.0 + mu_fid_sq * (q_ap * q_ap - 1.0))  # (N, 1, n_mu)
            k_true = (self.k_in[None, :, None] / a_perp[:, None, None]) * fac
            mu_true = np.clip((mu_fid * q_ap) / fac, -1.0, 1.0)
            mu_true_sq = mu_true * mu_true
            kpar_true_sq = (k_true * mu_true) ** 2

            ap_amp = 1.0 / (a_perp * a_perp * a_par)
            pk_mm = _eval_loglog_power(k_true, self.k_arr, self.pk_arr_no_ap) * (
                ap_amp[:, None, None]
            )
            if self.kaiser_rsd:
                fog1 = _fog_eval(
                    kpar_true_sq, sv1[:, None, None], self.dv_to_dr, self.fog_profile
                )
                fog2 = _fog_eval(
                    kpar_true_sq, sv2[:, None, None], self.dv_to_dr, self.fog_profile
                )
                z1 = (
                    np.exp(-0.5 * (self.sigma_r_z1**2) * kpar_true_sq)
                    if self.sigma_r_z1 != 0.0
                    else 1.0
                )
                z2 = (
                    np.exp(-0.5 * (self.sigma_r_z2**2) * kpar_true_sq)
                    if self.sigma_r_z2 != 0.0
                    else 1.0
                )
                kaiser = (
                    c0[:, None, None]
                    + c2[:, None, None] * mu_true_sq
                    + c4[:, None, None] * (mu_true_sq * mu_true_sq)
                )
                if self.which == "auto_1":
                    p_kmu = pk_mm * kaiser * (fog1 * fog1) * (z1 * z1)
                elif self.which == "auto_2":
                    p_kmu = pk_mm * kaiser * (fog2 * fog2) * (z2 * z2)
                else:
                    p_kmu = pk_mm * kaiser * (fog1 * fog2) * (z1 * z2)
                p_kmu = p_kmu * amp[:, None, None]
            else:
                p_kmu = pk_mm * (amp * c0)[:, None, None]

        if np.any(sn != 0.0):
            p_kmu = p_kmu + sn[:, None, None]

        # Project over mu_nodes -> (N, n_ell, n_in) -> flatten (N, n_ell * n_in)
        p_ell_in = np.einsum("nim,em->nei", p_kmu, self.leg_proj).reshape(
            batch_n, self.n_ell * self.n_in
        )
        if self.window_matrix is not None:
            return p_ell_in @ self.window_matrix.T
        return p_ell_in

    def _format_output(
        self, flat_batch: NDArray[np.floating], single: bool, return_dict: bool
    ):
        if not return_dict:
            return flat_batch[0] if single else flat_batch
        out = {}
        n_o = self.n_out_per_ell
        for e_i, ell in enumerate(self.ells):
            arr = flat_batch[:, e_i * n_o : (e_i + 1) * n_o]
            out[ell] = arr[0] if single else arr
        return out

    def predict(
        self,
        *,
        omega_hi: float | None = None,
        tracer_bias_1: float | None = None,
        tracer_bias_2: float | None = None,
        cross_coeff: float | None = None,
        sigma_v_1: float | None = None,
        sigma_v_2: float | None = None,
        f_growth: float | None = None,
        alpha_perp: float | None = None,
        alpha_parallel: float | None = None,
        shot_noise: float = 0.0,
        return_dict: bool = False,
    ):
        """Evaluate multipole predictions for a single parameter point."""
        ap_val = self.alpha_perp_fid if alpha_perp is None else float(alpha_perp)
        al_val = (
            self.alpha_parallel_fid if alpha_parallel is None else float(alpha_parallel)
        )
        if (
            not np.isfinite(ap_val)
            or ap_val <= 0.0
            or not np.isfinite(al_val)
            or al_val <= 0.0
        ):
            raise ValueError("alpha_perp and alpha_parallel must be finite and > 0")
        if (not self.vary_ap) and (
            ap_val != self.alpha_perp_fid or al_val != self.alpha_parallel_fid
        ):
            raise ValueError(
                "Cannot vary alpha_perp / alpha_parallel when compiled with vary_ap=False; "
                "recompile with vary_ap=True"
            )
        b2_default = 0.0 if self.tracer_bias_2 is None else self.tracer_bias_2
        bcast = {
            "omega_hi": np.array(
                [self.omega_hi_fid if omega_hi is None else float(omega_hi)]
            ),
            "tracer_bias_1": np.array(
                [self.tracer_bias_1 if tracer_bias_1 is None else float(tracer_bias_1)]
            ),
            "tracer_bias_2": np.array(
                [b2_default if tracer_bias_2 is None else float(tracer_bias_2)]
            ),
            "cross_coeff": np.array(
                [self.cross_coeff if cross_coeff is None else float(cross_coeff)]
            ),
            "sigma_v_1": np.array(
                [self.sigma_v_1 if sigma_v_1 is None else float(sigma_v_1)]
            ),
            "sigma_v_2": np.array(
                [self.sigma_v_2 if sigma_v_2 is None else float(sigma_v_2)]
            ),
            "f_growth": np.array(
                [self.f_growth if f_growth is None else float(f_growth)]
            ),
            "alpha_perp": np.array([ap_val]),
            "alpha_parallel": np.array([al_val]),
            "shot_noise": np.array([float(shot_noise)]),
        }
        flat = self._eval_batch_internal(1, bcast)
        return self._format_output(flat, single=True, return_dict=return_dict)

    def predict_batch(
        self,
        *,
        omega_hi=None,
        tracer_bias_1=None,
        tracer_bias_2=None,
        cross_coeff=None,
        sigma_v_1=None,
        sigma_v_2=None,
        f_growth=None,
        alpha_perp=None,
        alpha_parallel=None,
        shot_noise=0.0,
        return_dict: bool = False,
    ):
        """Vectorized multipole prediction for a batch of ``N`` parameter points."""
        b2_default = 0.0 if self.tracer_bias_2 is None else self.tracer_bias_2
        raw = {
            "omega_hi": self.omega_hi_fid if omega_hi is None else omega_hi,
            "tracer_bias_1": (
                self.tracer_bias_1 if tracer_bias_1 is None else tracer_bias_1
            ),
            "tracer_bias_2": b2_default if tracer_bias_2 is None else tracer_bias_2,
            "cross_coeff": self.cross_coeff if cross_coeff is None else cross_coeff,
            "sigma_v_1": self.sigma_v_1 if sigma_v_1 is None else sigma_v_1,
            "sigma_v_2": self.sigma_v_2 if sigma_v_2 is None else sigma_v_2,
            "f_growth": self.f_growth if f_growth is None else f_growth,
            "alpha_perp": self.alpha_perp_fid if alpha_perp is None else alpha_perp,
            "alpha_parallel": (
                self.alpha_parallel_fid if alpha_parallel is None else alpha_parallel
            ),
            "shot_noise": shot_noise,
        }
        batch_n, bcast = _resolve_batch_params(raw)
        if batch_n > 0:
            ap_arr = bcast["alpha_perp"]
            al_arr = bcast["alpha_parallel"]
            if (
                not np.all(np.isfinite(ap_arr))
                or np.any(ap_arr <= 0.0)
                or not np.all(np.isfinite(al_arr))
                or np.any(al_arr <= 0.0)
            ):
                raise ValueError(
                    "alpha_perp and alpha_parallel values must be finite and > 0"
                )
            if (not self.vary_ap) and (
                np.any(ap_arr != self.alpha_perp_fid)
                or np.any(al_arr != self.alpha_parallel_fid)
            ):
                raise ValueError(
                    "Cannot vary alpha_perp / alpha_parallel when compiled with vary_ap=False; "
                    "recompile with vary_ap=True"
                )
        flat = self._eval_batch_internal(batch_n, bcast)
        return self._format_output(flat, single=False, return_dict=return_dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize all compiled arrays and metadata to a plain Python dict."""
        return {
            "which": self.which,
            "ells": self.ells,
            "k_in": self.k_in.copy(),
            "k_out": None if self.k_out is None else self.k_out.copy(),
            "nmodes": None if self.nmodes is None else self.nmodes.copy(),
            "mu_nodes": self.mu_nodes.copy(),
            "mu_weights": self.mu_weights.copy(),
            "leg_proj": self.leg_proj.copy(),
            "window_matrix": (
                None if self.window_matrix is None else self.window_matrix.copy()
            ),
            "vary_ap": self.vary_ap,
            "include_mean_amp": self.include_mean_amp,
            "amp_fid": self.amp_fid,
            "omega_hi_fid": self.omega_hi_fid,
            "omega_hi_power": self.omega_hi_power,
            "tracer_bias_1": self.tracer_bias_1,
            "tracer_bias_2": self.tracer_bias_2,
            "cross_coeff": self.cross_coeff,
            "sigma_v_1": self.sigma_v_1,
            "sigma_v_2": self.sigma_v_2,
            "sigma_r_z1": self.sigma_r_z1,
            "sigma_r_z2": self.sigma_r_z2,
            "f_growth": self.f_growth,
            "kaiser_rsd": self.kaiser_rsd,
            "fog_profile": self.fog_profile,
            "dv_to_dr": self.dv_to_dr,
            "alpha_perp_fid": self.alpha_perp_fid,
            "alpha_parallel_fid": self.alpha_parallel_fid,
            "k_arr": None if self.k_arr is None else self.k_arr.copy(),
            "pk_arr_no_ap": (
                None if self.pk_arr_no_ap is None else self.pk_arr_no_ap.copy()
            ),
            "pm_0": None if self.pm_0 is None else self.pm_0.copy(),
            "pm_2": None if self.pm_2 is None else self.pm_2.copy(),
            "pm_4": None if self.pm_4 is None else self.pm_4.copy(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "CompiledMultipoleModel":
        """Reconstruct a :class:`CompiledMultipoleModel` from :meth:`to_dict`."""
        return cls(**payload)

    def verify_against_multipole_model(
        self,
        wmm,
        *,
        test_points: Sequence[dict[str, float]] | None = None,
        rtol: float = 1e-11,
        atol: float = 1e-15,
    ) -> float:
        """Verify compiled predictions against ``wmm.get_model_multipoles``."""
        if test_points is None:
            pts: list[dict[str, float]] = [
                {},
                {
                    "omega_hi": self.omega_hi_fid * 1.3,
                    "tracer_bias_1": self.tracer_bias_1 * 1.25,
                    "sigma_v_1": self.sigma_v_1 + 100.0,
                },
            ]
            if self.tracer_bias_2 is not None:
                pts.append(
                    {
                        "omega_hi": self.omega_hi_fid * 0.7,
                        "tracer_bias_2": self.tracer_bias_2 * 0.85,
                        "cross_coeff": max(0.2, self.cross_coeff * 0.8),
                        "sigma_v_2": self.sigma_v_2 + 75.0,
                    }
                )
            test_points = pts

        saved = (
            (
                np.array(wmm.omega_hi, copy=True)
                if isinstance(wmm.omega_hi, np.ndarray)
                else wmm.omega_hi
            ),
            wmm.tracer_bias_1,
            wmm.tracer_bias_2,
            wmm.cross_coeff,
            wmm.sigma_v_1,
            wmm.sigma_v_2,
        )
        apply_win = self.window_matrix is not None
        max_rel_err = 0.0
        try:
            for pt in test_points:
                pred = self.predict(**pt)
                wmm.omega_hi = pt.get("omega_hi", self.omega_hi_fid)
                wmm.tracer_bias_1 = pt.get("tracer_bias_1", self.tracer_bias_1)
                if "tracer_bias_2" in pt or self.tracer_bias_2 is not None:
                    wmm.tracer_bias_2 = pt.get("tracer_bias_2", self.tracer_bias_2)
                wmm.cross_coeff = pt.get("cross_coeff", self.cross_coeff)
                wmm.sigma_v_1 = pt.get("sigma_v_1", self.sigma_v_1)
                wmm.sigma_v_2 = pt.get("sigma_v_2", self.sigma_v_2)
                res = wmm.get_model_multipoles(
                    which=self.which,
                    k_in=self.k_in,
                    ells=self.ells,
                    nmu=self.mu_nodes.size,
                    apply_window=apply_win,
                )
                ref = np.concatenate([res["P_ell"][ell] for ell in self.ells])
                if not self.include_mean_amp:
                    amp_w, _ = _mean_amp_scaling(wmm, self.which, True)
                    ref = ref / amp_w
                diff = float(np.max(np.abs(pred - ref)))
                scale = max(float(np.max(np.abs(ref))), atol)
                rel = diff / scale
                max_rel_err = max(max_rel_err, rel)
                if diff > atol + rtol * scale:
                    raise AssertionError(
                        f"CompiledMultipoleModel mismatch at {pt!r}: "
                        f"max abs diff {diff:.3e}, rel {rel:.3e} > {rtol:.3e}"
                    )
        finally:
            (
                wmm.omega_hi,
                wmm.tracer_bias_1,
                wmm.tracer_bias_2,
                wmm.cross_coeff,
                wmm.sigma_v_1,
                wmm.sigma_v_2,
            ) = saved
        return max_rel_err
