#!/usr/bin/env python3
"""Replicate the paper validation mocks (func_00, func_fullsim, func_nobeam).

Uses Option 1 cached matrices/kernels (``box_to_sky_matrix``, ``sky_to_box_matrix``,
``prepare_beam_fft``, ``lognormal_kernel_cache``, ``dndz_box_weight``) and saves
per-seed unbeam-convolved HI maps, beam-convolved HI maps, and galaxy catalogues
so rerunning with/without beam or changed analysis settings (``--from-cache``)
is fast without regenerating mocks.
"""

from __future__ import annotations

import argparse
import gc
import os
import pickle
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.signal.windows as windows
from astropy.cosmology import Planck18
from scipy.interpolate import interp1d

from meer21cm import MockSimulation
from meer21cm.grid import (
    project_particle_to_regular_grid,
    shot_noise_correction_from_gridding,
)
from meer21cm.mock import prepare_lognormal_kernel
from meer21cm.power import get_shot_noise_galaxy
from meer21cm.telescope import dish_beam_sigma, prepare_beam_fft, weighted_convolution
from meer21cm.util import create_wcs, pca_clean, redshift_to_freq

VAL_DIR = Path(__file__).resolve().parent

# Paper validation survey parameters (WCS 120 x 40 x 742, z in [0.6, 0.8])
NUM_PIX_X, NUM_PIX_Y, PIX_RESOL = 120, 40, 0.5
RA_CR, DEC_CR = 150.0, -2.5
RA_RANGE, DEC_RANGE = (125.0, 175.0), (-10.1, 5.0)
NU_MIN = float(redshift_to_freq(0.8))
NU_MAX = float(redshift_to_freq(0.6))
NU_RESOL = 132812.5
NUM_CH = int((NU_MAX - NU_MIN) / NU_RESOL)
NU_ARR = np.linspace(NU_MIN, NU_MIN + (NUM_CH - 1) * NU_RESOL, NUM_CH)
N_GAL = 771875.0 / 4.0 / 1e9  # DESI DR1 LRG2 comoving density [Mpc^-3]
K1DBINS = np.linspace(0.003, 0.2, 25)[1:]
KPERPBINS = np.linspace(0.0, 0.048, 17)[2:]
KPARABINS = np.linspace(0.0, 0.5, 51)

_W: dict = {}


def _save_npz(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp.npz")
    os.close(fd)
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _load_dndz(path: Path):
    d = np.load(path)
    z_bin = d["z_bin"]
    z_cen = 0.5 * (z_bin[:-1] + z_bin[1:])
    nz = d["z_count"] / Planck18.differential_comoving_volume(z_cen).value
    return interp1d(z_cen, nz, kind="linear", bounds_error=False, fill_value=0.0)


def _geo(reduced: bool) -> dict:
    if not reduced:
        return dict(
            nx=NUM_PIX_X,
            ny=NUM_PIX_Y,
            resol=PIX_RESOL,
            ra_range=RA_RANGE,
            dec_range=DEC_RANGE,
            nu=NU_ARR.copy(),
            sim_upres=1.0 / 3.0,
            ps_down_t=3.0,
            ps_down_r=6.0,
            tf_upres=2.0,
            n_gal=N_GAL,
        )
    nu_r = np.linspace(NU_MIN, NU_MAX, 48)
    return dict(
        nx=24,
        ny=16,
        resol=1.0,
        ra_range=(140.0, 160.0),
        dec_range=(-9.0, 4.0),
        nu=nu_r,
        sim_upres=0.5,
        ps_down_t=2.0,
        ps_down_r=2.0,
        tf_upres=1.5,
        n_gal=N_GAL * 4.0,
    )


def _make_mock(geo: dict, dndz_fn, grid_scheme: str, batch_number: int = 8):
    wproj = create_wcs(RA_CR, DEC_CR, [geo["nx"], geo["ny"]], geo["resol"])
    m = MockSimulation(
        wproj=wproj,
        num_pix_x=geo["nx"],
        num_pix_y=geo["ny"],
        ra_range=geo["ra_range"],
        dec_range=geo["dec_range"],
        nu=geo["nu"],
        sigma_beam_ch=dish_beam_sigma(13.5, geo["nu"]),
        discrete_source_dndz=dndz_fn,
        seed=0,
        tracer_bias_1=1.0,
        tracer_bias_2=1.0,
        mean_amp_1="average_hi_temp",
        omega_hi=5e-4,
        sigma_v_1=100.0,
        sigma_v_2=100.0,
        grid_scheme=grid_scheme,
        k1dbins=K1DBINS,
        kperpbins=KPERPBINS,
        kparabins=KPARABINS,
        batch_number=batch_number,
    )
    m.taper_func = windows.blackmanharris
    return m


def _warm_and_prune(sm: MockSimulation) -> None:
    """Warm lognormal kernel + dndz weights, then release setup-only 3D cubes."""
    key = ("rsd", 1.0, 100.0, 0.0, sm.real_dtype)
    sm.lognormal_kernel_cache[key] = prepare_lognormal_kernel(
        sm.box_ndim, sm.box_len, sm.auto_power_tracer_1_model_noobs
    )
    _ = sm.tot_num_source_in_box
    _ = sm.dndz_renorm
    _ = sm.dndz_box_weight
    for attr in (
        "_kmode",
        "_mumode",
        "_k_mode",
        "_mu_mode",
        "_k_perp",
        "_auto_power_matter_model_r",
        "_auto_power_matter_model",
        "_auto_power_tracer_1_model_noobs",
        "_auto_power_tracer_2_model_noobs",
        "_cross_power_tracer_model_noobs",
        "_box_voxel_redshift",
    ):
        if hasattr(sm, attr):
            setattr(sm, attr, None)
    gc.collect()


def _init_worker(
    geo: dict,
    dndz_path: str,
    fg_beam_path: str,
    grid_scheme: str,
    n_fg: int,
    from_cache: bool,
    include_box: bool,
) -> None:
    dndz_fn = _load_dndz(Path(dndz_path))

    # Estimation box instance (shared cached sky_to_box_matrix)
    est = _make_mock(geo, dndz_fn, grid_scheme, batch_number=1)
    est.W_HI = np.ones_like(est.W_HI, dtype=bool)
    est.w_HI = np.ones_like(est.w_HI, dtype=float)
    trim_sel = np.asarray(
        est.skymap.trim_selector(est.ra_range, est.dec_range), dtype=float
    )[:, :, None]
    est.trim_map_to_range()
    orig_mask = est.W_HI.copy()
    est.num_discrete_source = int(est.survey_volume * geo["n_gal"])
    est.downres_factor_transverse = geo["ps_down_t"]
    est.downres_factor_radial = geo["ps_down_r"]
    est.get_enclosing_box()
    gmat = est.sky_to_box_matrix
    counts_box = est.counts_in_box.copy()
    dndz_box = np.asarray(
        est.discrete_source_dndz(est._box_voxel_redshift), dtype=float
    )

    est.field_1 = np.zeros(est.box_ndim)
    est.weights_1 = counts_box.astype(np.float32)
    est.apply_taper_to_field(1, axis=[0, 1, 2])
    w1_tap = est.weights_1.copy()

    est.field_2 = np.zeros(est.box_ndim)
    est.weights_field_2 = dndz_box
    est.weights_grid_2 = ((dndz_box > 0) * counts_box).astype(float)
    est.apply_taper_to_field(2, axis=[0, 1, 2])
    w2_tap = est.weights_grid_2.copy()

    est.include_sky_sampling = [True, False]
    est.compensate = [True, True]
    est.include_beam = [True, False]
    sn_mas = shot_noise_correction_from_gridding(est.box_ndim, est.grid_scheme)

    sim, pmat, bfft = None, None, None
    tf_sim, tf_pmat, tf_bfft = None, None, None
    if not from_cache:
        for role, down in (("sim", geo["sim_upres"]), ("tf", 1.0 / geo["tf_upres"])):
            sm = _make_mock(geo, dndz_fn, grid_scheme, batch_number=8)
            sm._matter_power_spectrum_fnc = est.matter_power_spectrum_fnc
            sm.W_HI = np.ones_like(sm.W_HI, dtype=bool)
            sm.w_HI = np.ones_like(sm.w_HI, dtype=float)
            sm.num_discrete_source = int(sm.survey_volume * geo["n_gal"])
            sm.downres_factor_transverse = down
            sm.downres_factor_radial = down
            sm.get_enclosing_box()
            pm = sm.box_to_sky_matrix
            cnt = np.asarray(pm.sum(axis=1)).reshape(
                (geo["nx"], geo["ny"], geo["nu"].size)
            )
            bf = prepare_beam_fft(sm.beam_image, (cnt > 0).astype(sm.real_dtype))
            _warm_and_prune(sm)
            if role == "sim":
                sim, pmat, bfft = sm, pm, bf
            else:
                tf_sim, tf_pmat, tf_bfft = sm, pm, bf

    box_mock, bw1, bw2, bdndz = None, None, None, None
    if include_box:
        box_mock = _make_mock(geo, dndz_fn, grid_scheme, batch_number=1)
        box_mock._matter_power_spectrum_fnc = est.matter_power_spectrum_fnc
        box_mock.W_HI = np.ones_like(box_mock.W_HI, dtype=bool)
        box_mock.w_HI = np.ones_like(box_mock.w_HI, dtype=float)
        box_mock.trim_map_to_range()
        box_mock.num_discrete_source = int(box_mock.survey_volume * geo["n_gal"])
        box_mock.get_enclosing_box()
        box_mock.field_1 = np.zeros(box_mock.box_ndim)
        box_mock.weights_1 = np.ones(box_mock.box_ndim)
        box_mock.apply_taper_to_field(1, axis=[0, 1, 2])
        bw1 = box_mock.weights_1.copy()
        bdndz = np.asarray(
            box_mock.discrete_source_dndz(box_mock._box_voxel_redshift), dtype=float
        )
        box_mock.field_2 = np.zeros(box_mock.box_ndim)
        box_mock.weights_field_2 = bdndz
        box_mock.weights_grid_2 = np.ones(box_mock.box_ndim)
        box_mock.apply_taper_to_field(2, axis=[0, 1, 2])
        bw2 = box_mock.weights_grid_2.copy()
        box_mock.compensate = [False, False]
        box_mock.include_beam = [False, False]
        box_mock.include_sky_sampling = [False, False]
        _ = box_mock.mock_tracer_field_1
        _ = box_mock.dndz_box_weight

    _W.update(
        est=est,
        gmat=gmat,
        trim_sel=trim_sel,
        orig_mask=orig_mask,
        dndz_box=dndz_box,
        w1_tap=w1_tap,
        w2_tap=w2_tap,
        sn_mas=sn_mas,
        fg_beam=np.load(fg_beam_path),
        n_fg=int(n_fg),
        sim=sim,
        pmat=pmat,
        bfft=bfft,
        tf_sim=tf_sim,
        tf_pmat=tf_pmat,
        tf_bfft=tf_bfft,
        box_mock=box_mock,
        bw1=bw1,
        bw2=bw2,
        bdndz=bdndz,
        from_cache=from_cache,
    )


def _gen_or_load_mock(seed: int, cache_path: Path, sm, pmat, bfft):
    if _W["from_cache"] or cache_path.exists():
        d = np.load(cache_path)
        return (
            d["hi_nobeam"].astype(np.float64),
            d["hi_beam"].astype(np.float64),
            (
                d["ra_gal"].astype(np.float64),
                d["dec_gal"].astype(np.float64),
                d["z_gal"].astype(np.float64),
            ),
        )
    sm.seed = int(seed)
    field1 = sm.mock_tracer_field_1
    hi_nb = sm.propagate_mock_field_to_data(field1, beam=False, projection_matrix=pmat)
    hi_bm, _ = weighted_convolution(
        hi_nb, None, None, return_weights=False, beam_fft=bfft
    )
    # Equal-bias single-seed tracer 2 is bit-for-bit identical to tracer 1
    sm._mock_tracer_field_2 = sm._mock_tracer_field_1
    sm.propagate_mock_tracer_to_gal_cat()
    est = _W["est"]
    est._ra_gal, est._dec_gal, est._z_gal, est._weights_gal = (
        sm._ra_gal,
        sm._dec_gal,
        sm._z_gal,
        None,
    )
    est._clean_tagged_cache("gal_cat")
    est.trim_gal_to_range()
    gal = (est.ra_gal.copy(), est.dec_gal.copy(), est.z_gal.copy())
    sm.clean_cache(sm.seed_dep_attr)

    hi_nb_m = hi_nb * _W["orig_mask"]
    hi_bm_m = hi_bm * _W["orig_mask"]
    _save_npz(
        cache_path,
        hi_nobeam=hi_nb_m.astype(np.float32),
        hi_beam=hi_bm_m.astype(np.float32),
        ra_gal=gal[0].astype(np.float32),
        dec_gal=gal[1].astype(np.float32),
        z_gal=gal[2].astype(np.float32),
    )
    return hi_nb_m, hi_bm_m, gal


def _grid_hi(hi_map: np.ndarray) -> np.ndarray:
    est = _W["est"]
    est.data = hi_map * _W["trim_sel"]
    rg, _, _ = est.grid_data_to_field(gridding_matrix=_W["gmat"])
    return rg


def _set_fields(f1: np.ndarray, f2: np.ndarray | None = None) -> None:
    est = _W["est"]
    est.field_1 = f1
    est.weights_field_1 = None
    est.weights_grid_1 = _W["w1_tap"]
    est.unitless_1 = False
    est.mean_center_1 = False
    if f2 is not None:
        est.field_2 = f2
        est.weights_field_2 = _W["dndz_box"]
        est.weights_grid_2 = _W["w2_tap"]
        est.mean_center_2 = True
        est.unitless_2 = True


def _run_seed(args_tuple: tuple[int, str, bool]) -> tuple[int, float, bool]:
    seed, out_str, resume = args_tuple
    out_dir = Path(out_str)
    ps_path = out_dir / "spectra" / f"full_sim_seed_{seed:04d}.npz"
    if resume and ps_path.exists():
        return seed, 0.0, True

    t0 = time.perf_counter()
    est = _W["est"]
    n_fg = _W["n_fg"]
    w_pca = est.W_HI.astype(float)

    # 1. Generate or load cached sky maps (no-beam + beam) & galaxy catalogue
    hi_nb, hi_bm, gal = _gen_or_load_mock(
        seed,
        out_dir / "mocks" / f"mock_seed_{seed:04d}.npz",
        _W["sim"],
        _W["pmat"],
        _W["bfft"],
    )
    est._ra_gal, est._dec_gal, est._z_gal, est._weights_gal = (
        gal[0],
        gal[1],
        gal[2],
        None,
    )
    est._clean_tagged_cache("gal_cat")
    gal_rg, _, _ = est.grid_gal_to_field()
    shot = (
        get_shot_noise_galaxy(gal_rg, est.box_len, _W["w2_tap"], _W["dndz_box"])
        * _W["sn_mas"]
    )

    # 2. No-beam curved-sky power (func_nobeam.py)
    _set_fields(_grid_hi(hi_nb), gal_rg)
    phi3d_nobeam = est.auto_power_3d_1.astype(np.float32)
    pcross3d_nobeam = est.cross_power_3d.astype(np.float32)

    # 3. Beam-convolved uncleaned + PCA-cleaned power (func_fullsim.py)
    _set_fields(_grid_hi(hi_bm), gal_rg)
    phi3d = est.auto_power_3d_1.astype(np.float32)
    pg3d = (est.auto_power_3d_2 - shot).astype(np.float32)
    pcross3d = est.cross_power_3d.astype(np.float32)

    tot_map = _W["fg_beam"] + hi_bm
    res_map, a_mat = pca_clean(
        tot_map, n_fg, weights=w_pca, mean_center=True, return_A=True, ignore_nan=True
    )
    r_mat = (np.eye(est.nu.size) - a_mat @ a_mat.T).astype(np.float32)
    _set_fields(_grid_hi(res_map), gal_rg)
    phiclean3d = est.auto_power_3d_1.astype(np.float32)
    pxclean3d = est.cross_power_3d.astype(np.float32)

    # 4. Mock-injection Transfer Function (project_combined=True, subtract_cleaned_data=True)
    tf_seed = seed + 10000
    _, tf_hi_bm, tf_gal = _gen_or_load_mock(
        tf_seed,
        out_dir / "tf_mocks" / f"tf_seed_{tf_seed:05d}.npz",
        _W["tf_sim"],
        _W["tf_pmat"],
        _W["tf_bfft"],
    )
    est._ra_gal, est._dec_gal, est._z_gal, est._weights_gal = (
        tf_gal[0],
        tf_gal[1],
        tf_gal[2],
        None,
    )
    est._clean_tagged_cache("gal_cat")
    tf_gal_rg, _, _ = est.grid_gal_to_field()
    tf_hi_rg_b = _grid_hi(tf_hi_bm)
    _set_fields(tf_hi_rg_b, tf_gal_rg)
    tf_cross_before = est.cross_power_3d.astype(np.float32)
    tf_auto_before = est.auto_power_3d_1.astype(np.float32)

    cleaned_inj = pca_clean(
        tot_map + tf_hi_bm, n_fg, weights=w_pca, mean_center=True, ignore_nan=True
    )
    tf_hi_rg_a = _grid_hi(cleaned_inj - res_map)
    _set_fields(tf_hi_rg_a, tf_gal_rg)
    tf_cross_after = est.cross_power_3d.astype(np.float32)

    _set_fields(tf_hi_rg_b)
    est.field_2 = tf_hi_rg_a
    est.weights_field_2 = None
    est.weights_grid_2 = _W["w1_tap"]
    est.unitless_2 = False
    est.mean_center_2 = False
    tf_auto_after = est.cross_power_3d.astype(np.float32)

    extra = {}
    if _W["box_mock"] is not None:
        bm = _W["box_mock"]
        bm.seed = int(seed)
        bm.field_1 = bm.mock_tracer_field_1
        bm.weights_field_1 = None
        bm.weights_grid_1 = _W["bw1"]
        extra["phi3d_box"] = bm.auto_power_3d_1.astype(np.float32)
        bm._mock_tracer_field_2 = bm._mock_tracer_field_1
        _, _, gcnt = project_particle_to_regular_grid(
            bm.mock_tracer_position_in_box, bm.box_len, bm.box_ndim, grid_scheme="nnb"
        )
        bm.field_2 = gcnt
        bm.weights_field_2 = _W["bdndz"]
        bm.weights_grid_2 = _W["bw2"]
        bm.mean_center_2 = True
        bm.unitless_2 = True
        sn_b = get_shot_noise_galaxy(gcnt, bm.box_len, _W["bw2"], _W["bdndz"])
        extra["pg3d_box"] = (bm.auto_power_3d_2 - sn_b).astype(np.float32)
        extra["pcross3d_box"] = bm.cross_power_3d.astype(np.float32)

    _save_npz(
        ps_path,
        seed=np.array([seed], dtype=np.int32),
        phi3d=phi3d,
        pg3d=pg3d,
        pcross3d=pcross3d,
        phi3d_nobeam=phi3d_nobeam,
        pcross3d_nobeam=pcross3d_nobeam,
        phiclean3d=phiclean3d,
        pxclean3d=pxclean3d,
        R_mat=r_mat,
        tf_cross_before=tf_cross_before,
        tf_cross_after=tf_cross_after,
        tf_auto_before=tf_auto_before,
        tf_auto_after=tf_auto_after,
        **extra,
    )
    return seed, time.perf_counter() - t0, False


def _prepare_assets(
    out_dir: Path, geo: dict, dndz_path: Path, fg_path: Path, grid_scheme: str
) -> Path:
    """Precompute beam-convolved foregrounds, 3D theory models, and CompiledPowerSpectrumModel once."""
    fg_beam_path = out_dir / "fg_map_beam.npy"
    models_path = out_dir / "reference_models.npz"
    if fg_beam_path.exists() and models_path.exists():
        return fg_beam_path

    out_dir.mkdir(parents=True, exist_ok=True)
    dndz_fn = _load_dndz(dndz_path)
    est = _make_mock(geo, dndz_fn, grid_scheme, batch_number=1)
    est.W_HI = np.ones_like(est.W_HI, dtype=bool)
    est.w_HI = np.ones_like(est.w_HI, dtype=float)
    trim_sel = np.asarray(
        est.skymap.trim_selector(est.ra_range, est.dec_range), dtype=float
    )[:, :, None]

    expected = (geo["nx"], geo["ny"], geo["nu"].size)
    if fg_path.exists():
        fg = np.load(fg_path)
    else:
        fg = np.empty((0,))
    if fg.shape != expected:
        if expected[2] == NUM_CH:
            from meer21cm.fg import ForegroundSimulation

            fgsim = ForegroundSimulation(
                hp_nside=128,
                wproj=est.wproj,
                num_pix_x=geo["nx"],
                num_pix_y=geo["ny"],
                backend="pysm",
            )
            fg = np.asarray(fgsim.fg_wcs_cube(geo["nu"]), dtype=np.float64)
        else:
            x = np.linspace(-1.0, 1.0, geo["nx"])[:, None, None]
            f_r = (geo["nu"] / 408e6)[None, None, :]
            fg = 25.0 * (1.0 + 0.3 * np.cos(1.5 * x)) * (f_r ** (-2.75 + 0.1 * x))
    bfft_fg = prepare_beam_fft(est.beam_image, np.ones_like(fg, dtype=est.real_dtype))
    fg_beam, _ = weighted_convolution(
        fg, None, None, return_weights=False, beam_fft=bfft_fg
    )
    fd, tmp_fg = tempfile.mkstemp(dir=out_dir, suffix=".tmp.npy")
    os.close(fd)
    np.save(tmp_fg, fg_beam * trim_sel)
    os.replace(tmp_fg, fg_beam_path)

    est.trim_map_to_range()
    est.num_discrete_source = int(est.survey_volume * geo["n_gal"])
    est.downres_factor_transverse = geo["ps_down_t"]
    est.downres_factor_radial = geo["ps_down_r"]
    est.get_enclosing_box()
    cnt = est.counts_in_box.copy()
    dndz_box = np.asarray(
        est.discrete_source_dndz(est._box_voxel_redshift), dtype=float
    )
    est.field_1 = np.zeros(est.box_ndim)
    est.weights_1 = cnt.astype(np.float32)
    est.apply_taper_to_field(1, axis=[0, 1, 2])
    est.field_2 = np.zeros(est.box_ndim)
    est.weights_field_2 = dndz_box
    est.weights_grid_2 = ((dndz_box > 0) * cnt).astype(float)
    est.apply_taper_to_field(2, axis=[0, 1, 2])
    est.include_sky_sampling = [True, False]
    est.compensate = [True, True]
    est.include_beam = [True, False]

    phimod3d = est.auto_power_tracer_1_model.copy()
    pgmod3d = est.auto_power_tracer_2_model.copy()
    pcrossmod3d = est.cross_power_tracer_model.copy()

    # Compile and verify CompiledPowerSpectrumModel for fast downstream fitting
    kvec = est.k_vec
    k_sq = (
        (np.abs(kvec[0]) < 0.04)[:, None, None]
        * (np.abs(kvec[1]) < 0.04)[None, :, None]
        * np.ones_like(kvec[2], dtype=bool)[None, None, :]
    ).astype(float)
    k_sq[0, :, :] = k_sq[:, 0, :] = k_sq[:, :, 0] = 0.0
    est.k1dweights = k_sq
    compiled = est.compile_model(
        observables=("hi-auto", "gg-auto", "cross"), vary_beam=False, vary_ap=False
    )
    comp_err = float(compiled.verify_against_power_spectrum(est))
    fd, tmp_pkl = tempfile.mkstemp(dir=out_dir, suffix=".tmp.pkl")
    with os.fdopen(fd, "wb") as fh:
        pickle.dump(compiled, fh)
    os.replace(tmp_pkl, out_dir / "compiled_model.pkl")

    est.include_beam = [False, False]
    phimod3d_nobeam = est.auto_power_tracer_1_model.copy()
    pcrossmod3d_nobeam = est.cross_power_tracer_model.copy()

    _save_npz(
        models_path,
        phimod3d=phimod3d,
        pgmod3d=pgmod3d,
        pcrossmod3d=pcrossmod3d,
        phimod3d_nobeam=phimod3d_nobeam,
        pcrossmod3d_nobeam=pcrossmod3d_nobeam,
        k_mode=est.k_mode,
        k_perp=est.k_perp,
        k_para=est.k_para,
        k_weights_square=k_sq,
        compiled_max_rel_err=np.array([comp_err]),
    )
    print(
        f"[Assets] Prepared models & fg_map_beam | compiled_err={comp_err:.2e}",
        flush=True,
    )
    return fg_beam_path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--dndz-file", type=Path, default=VAL_DIR / "LRGELG_dndz.npz")
    p.add_argument("--fg-map", type=Path, default=VAL_DIR / "fg_map.npy")
    p.add_argument("--seed-start", type=int, default=0)
    p.add_argument("--seed-end", type=int, default=512)
    p.add_argument("--n-workers", type=int, default=4)
    p.add_argument("--grid-scheme", type=str, default="cic")
    p.add_argument("--n-fg", type=int, default=5)
    p.add_argument(
        "--from-cache",
        action="store_true",
        help="Reuse saved maps/catalogues in output-dir.",
    )
    p.add_argument("--no-box", action="store_true", help="Skip func_00 box-only power.")
    p.add_argument(
        "--resume", action="store_true", help="Skip seeds with existing spectra output."
    )
    p.add_argument(
        "--reduced-grid",
        action="store_true",
        help="Small WCS grid for local smoke test.",
    )
    args = p.parse_args()

    t0 = time.perf_counter()
    geo = _geo(args.reduced_grid)
    fg_beam_path = _prepare_assets(
        args.output_dir, geo, args.dndz_file, args.fg_map, args.grid_scheme
    )
    tasks = [
        (s, str(args.output_dir), args.resume)
        for s in range(args.seed_start, args.seed_end)
    ]
    initargs = (
        geo,
        str(args.dndz_file),
        str(fg_beam_path),
        args.grid_scheme,
        args.n_fg,
        args.from_cache,
        not args.no_box,
    )
    if args.n_workers <= 1:
        _init_worker(*initargs)
        results = [_run_seed(t) for t in tasks]
    else:
        with Pool(
            processes=args.n_workers, initializer=_init_worker, initargs=initargs
        ) as pool:
            results = list(pool.map(_run_seed, tasks))

    done = [dt for _, dt, skip in results if not skip]
    mean_dt = float(np.mean(done)) if done else 0.0
    print(
        f"[Validation] Seeds [{args.seed_start}, {args.seed_end}) finished in "
        f"{time.perf_counter() - t0:.1f}s ({len(done)} computed, "
        f"{len(results) - len(done)} skipped, mean {mean_dt:.2f}s/seed)",
        flush=True,
    )


if __name__ == "__main__":
    main()
