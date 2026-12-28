"""Unit and regression tests for `m25_biharmonic_stack`."""
from __future__ import annotations

import numpy as np

from m25_biharmonic_stack import (
    apply_m25_stencil_fp32,
    m25_stack_cube,
    measure_median_fwhm_1x,
    parse_siril_h_row,
    siril_h_to_affine_2x,
)
from m25_biharmonic_stack.cli import build_parser
from m25_biharmonic_stack.core import _accum_m25_tile_from_cube, _lap_neumann_fp32


def _forward_sbox_rgbb(scene_rgb: np.ndarray, affines: np.ndarray, gain: np.ndarray, h1: int, w1: int) -> np.ndarray:
    """Exact 2x2 photosite pixel-box forward sampling for an RGGB Bayer cube."""
    nf = affines.shape[0]
    _, h2, w2 = scene_rgb.shape
    cube = np.zeros((nf, h1, w1), dtype=np.float64)
    for k in range(nf):
        for v in range(h1):
            v2 = v & 1
            for u in range(w1):
                u2 = u & 1
                c = 0 if (v2 == 0 and u2 == 0) else (2 if (v2 == 1 and u2 == 1) else 1)
                M = affines[k, c]
                x2 = M[0, 0] * u + M[0, 1] * v + M[0, 2]
                y2 = M[1, 0] * u + M[1, 1] * v + M[1, 2]
                ux, uy = x2 - 0.5, y2 - 0.5
                ix, iy = int(np.floor(ux)), int(np.floor(uy))
                if ix < 0 or iy < 0 or ix >= w2 - 2 or iy >= h2 - 2:
                    continue
                tx, ty = ux - ix, uy - iy
                wx = np.array([0.5 * (1.0 - tx), 0.5, 0.5 * tx])
                wy = np.array([0.5 * (1.0 - ty), 0.5, 0.5 * ty])
                patch = scene_rgb[c, iy : iy + 3, ix : ix + 3]
                cube[k, v, u] = gain[k, c] * float(wy @ patch @ wx)
    return cube


def _direct_normal_matvec_fp64(
    vec: np.ndarray, affines: np.ndarray, gain: np.ndarray, sig: np.ndarray, h1: int, w1: int, c_idx: int
) -> np.ndarray:
    """Direct reference evaluation of S_box^T W S_box vec in float64."""
    nf = affines.shape[0]
    h2, w2 = vec.shape
    out = np.zeros((h2, w2), dtype=np.float64)
    for k in range(nf):
        M = affines[k, c_idx]
        wf = (gain[k, c_idx] / sig[k, c_idx]) ** 2
        for v in range(h1):
            v2 = v & 1
            for u in range(w1):
                u2 = u & 1
                ch = 0 if (v2 == 0 and u2 == 0) else (2 if (v2 == 1 and u2 == 1) else 1)
                if ch != c_idx:
                    continue
                x2 = M[0, 0] * u + M[0, 1] * v + M[0, 2]
                y2 = M[1, 0] * u + M[1, 1] * v + M[1, 2]
                ux, uy = x2 - 0.5, y2 - 0.5
                ix, iy = int(np.floor(ux)), int(np.floor(uy))
                if ix < 0 or iy < 0 or ix >= w2 - 2 or iy >= h2 - 2:
                    continue
                tx, ty = ux - ix, uy - iy
                wx = np.array([0.5 * (1.0 - tx), 0.5, 0.5 * tx])
                wy = np.array([0.5 * (1.0 - ty), 0.5, 0.5 * ty])
                wmat = np.outer(wy, wx)
                pred = float(np.sum(wmat * vec[iy : iy + 3, ix : ix + 3]))
                out[iy : iy + 3, ix : ix + 3] += wf * pred * wmat
    return out


def test_stencil_matches_normal_equations() -> None:
    rng = np.random.default_rng(7)
    nf, h1, w1 = 8, 24, 24
    h2, w2 = 2 * h1, 2 * w1
    affines = np.zeros((nf, 3, 2, 3), dtype=np.float64)
    for k in range(nf):
        dx, dy = rng.uniform(-1.2, 1.2, 2)
        for c in range(3):
            affines[k, c] = [[2.0, 0.0, 0.5 + dx], [0.0, 2.0, 0.5 + dy]]
    sky = np.zeros((nf, 3), dtype=np.float64)
    gain = rng.uniform(0.85, 1.15, (nf, 3))
    sig = rng.uniform(0.01, 0.02, (nf, 3))
    cube = rng.normal(0.0, 0.01, (nf, h1, w1)).astype(np.float32)
    bm = np.zeros((h1, w1), dtype=np.uint8)
    p_init = np.zeros((h2, w2), dtype=np.float64)
    idx = np.arange(nf, dtype=np.int32)

    # Disable clipping and Huber downweighting to verify pure quadratic normal-equation identity
    M25, _, _ = _accum_m25_tile_from_cube(
        cube, bm, 0, 0, idx, affines, sky, gain, sig, p_init, 1, 0, 0, h2, w2, 1e6, 0.0, 0.0, 0, 0, 1, 1
    )
    vec = rng.uniform(0.0, 1.0, (h2, w2)).astype(np.float32)
    y_stencil = apply_m25_stencil_fp32(M25, vec).astype(np.float64)
    y_direct = _direct_normal_matvec_fp64(vec.astype(np.float64), affines, gain, sig, h1, w1, 1)
    rel_err = float(np.linalg.norm(y_stencil - y_direct) / np.linalg.norm(y_direct))
    assert rel_err < 1e-6


def test_laplacian_and_biharmonic_symmetry_and_dc_conservation() -> None:
    rng = np.random.default_rng(13)
    x = rng.normal(0.0, 1.0, (48, 48)).astype(np.float32)
    y = rng.normal(0.0, 1.0, (48, 48)).astype(np.float32)
    w4 = rng.uniform(0.015, 0.22, (48, 48)).astype(np.float32)
    ones = np.ones((48, 48), dtype=np.float32)

    # Constant sky lies in nullspace and DC sum is conserved identically
    assert float(np.max(np.abs(_lap_neumann_fp32(ones)))) == 0.0
    Lx = _lap_neumann_fp32(x)
    assert abs(float(np.sum(Lx, dtype=np.float64))) < 1e-4

    # Symmetry and positive semi-definiteness of L and L W4 L
    Ly = _lap_neumann_fp32(y)
    assert abs(float(np.sum(x * Ly, dtype=np.float64) - np.sum(y * Lx, dtype=np.float64))) < 1e-4
    Bx = _lap_neumann_fp32(w4 * Lx)
    By = _lap_neumann_fp32(w4 * Ly)
    assert abs(float(np.sum(x * By, dtype=np.float64) - np.sum(y * Bx, dtype=np.float64))) < 1e-3
    assert float(np.sum(x * Bx, dtype=np.float64)) >= 0.0


def test_m25_stack_cube_reconstruction_and_tiling() -> None:
    rng = np.random.default_rng(29)
    h1, w1 = 64, 64
    h2, w2 = 128, 128
    yy, xx = np.mgrid[:h2, :w2].astype(np.float64)
    # Smooth diffuse nebula + bright Gaussian stars
    base = 0.02 * np.exp(-((xx - 64.0) ** 2 + (yy - 64.0) ** 2) / (2.0 * 24.0**2))
    for sx, sy, amp in ((42.0, 48.0, 0.12), (84.0, 76.0, 0.15), (60.0, 92.0, 0.10)):
        base += amp * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * 1.4**2))
    scene = np.stack([base * 1.02, base, base * 0.96], axis=0)

    nf = 16
    affines = np.zeros((nf, 3, 2, 3), dtype=np.float64)
    for k in range(nf):
        dx, dy = rng.uniform(-1.5, 1.5, 2)
        for c in range(3):
            affines[k, c] = [[2.0, 0.0, 0.5 + dx], [0.0, 2.0, 0.5 + dy]]
    sky = np.full((nf, 3), 0.005, dtype=np.float64)
    gain = np.ones((nf, 3), dtype=np.float64)
    sig = np.full((nf, 3), 0.0004, dtype=np.float64)
    clean_cube = _forward_sbox_rgbb(scene, affines, gain, h1, w1)
    noisy_cube = (clean_cube + 0.005 + rng.normal(0.0, 0.0004, clean_cube.shape)).astype(np.float32)

    drz_init = (scene + 0.005).astype(np.float32)
    out_mono, info_mono = m25_stack_cube(
        noisy_cube, 0, 0, affines, sky, gain, sig,
        y0_2x=0, x0_2x=0, out_h=h2, out_w=w2, drz_init=drz_init,
        mode="biharm-adapt", tile_inner=256, pad_px=16, n_cg=24,
    )
    out_tiled, info_tiled = m25_stack_cube(
        noisy_cube, 0, 0, affines, sky, gain, sig,
        y0_2x=0, x0_2x=0, out_h=h2, out_w=w2, drz_init=drz_init,
        mode="biharm-adapt", tile_inner=64, pad_px=24, n_cg=24,
    )

    assert out_mono.shape == (3, h2, w2)
    assert info_mono["negative_px"] == 0
    assert info_tiled["n_tiles"] == 4
    # Interior seam parity between tiled and monolithic solves
    inner = slice(20, 108)
    seam_diff = np.abs(out_tiled[:, inner, inner] - out_mono[:, inner, inner])
    assert float(np.median(seam_diff)) < 2e-5
    # Global flux conservation in interior
    flux_ratio = float(np.sum(out_mono[1, inner, inner] - 0.005) / np.sum(scene[1, inner, inner]))
    assert abs(flux_ratio - 1.0) < 0.03

    out_bi, info_bi = m25_stack_cube(
        noisy_cube, 0, 0, affines, sky, gain, sig,
        y0_2x=0, x0_2x=0, out_h=h2, out_w=w2, drz_init=drz_init,
        mode="biharm", tile_inner=256, pad_px=16, n_cg=24,
    )
    assert info_bi["resolved_mode"] == "biharm"
    assert np.all(np.isfinite(out_bi))


def test_siril_helpers_and_cli_parser() -> None:
    row = "R0 1 H 1.0 0.0 2.5 0.0 1.0 -1.5 0.0 0.0 1.0"
    H = parse_siril_h_row(row)
    assert H.shape == (3, 3)
    assert abs(H[0, 2] - 2.5) < 1e-12
    M = siril_h_to_affine_2x(H, size_1x=100)
    assert M.shape == (2, 3)

    img = np.zeros((3, 128, 128), dtype=np.float32)
    assert measure_median_fwhm_1x(img) == 2.0

    args = build_parser().parse_args(["--seq", "reg.seq", "-o", "out.fits", "--mode", "auto"])
    assert args.mode == "auto"
    assert args.tile_inner == 960
    assert args.pad == 32
