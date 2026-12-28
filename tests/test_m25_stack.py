"""Unit and regression tests for `m25_biharmonic_stack`."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter

from m25_biharmonic_stack import (
    apply_m25_stencil_fp32,
    m25_stack_cube,
    m25_stack_from_files,
    siril_h_to_affine_2x,
    solve_m25_tile_cg,
)
from m25_biharmonic_stack.cli import main as cli_main
from m25_biharmonic_stack.core import (
    _accum_m25_tile_from_cube,
    _lap_neumann_fp32,
)


def _forward_sbox_bayer(
    scene_rgb: np.ndarray,
    affines_ch: np.ndarray,
    frame_gain: np.ndarray,
    h1: int,
    w1: int,
) -> np.ndarray:
    """Exact 2x2 photosite pixel-box forward sampling on an RGGB Bayer sensor."""
    nf = affines_ch.shape[0]
    h2, w2 = scene_rgb.shape[1], scene_rgb.shape[2]
    out = np.zeros((nf, h1, w1), dtype=np.float64)
    for k in range(nf):
        for v in range(h1):
            v2 = v & 1
            for u in range(w1):
                u2 = u & 1
                c = 0 if (v2 == 0 and u2 == 0) else (2 if (v2 == 1 and u2 == 1) else 1)
                M = affines_ch[k, c]
                x2 = M[0, 0] * u + M[0, 1] * v + M[0, 2]
                y2 = M[1, 0] * u + M[1, 1] * v + M[1, 2]
                ux = x2 - 0.5
                uy = y2 - 0.5
                ix = int(np.floor(ux))
                iy = int(np.floor(uy))
                if ix < 0 or iy < 0 or ix >= w2 - 2 or iy >= h2 - 2:
                    continue
                tx = ux - ix
                ty = uy - iy
                wx = (0.5 * (1.0 - tx), 0.5, 0.5 * tx)
                wy = (0.5 * (1.0 - ty), 0.5, 0.5 * ty)
                val = 0.0
                for a in range(3):
                    for b in range(3):
                        val += wy[a] * wx[b] * scene_rgb[c, iy + a, ix + b]
                out[k, v, u] = frame_gain[k, c] * val
    return out


def _make_dithered_bayer_dataset(
    h1: int = 48,
    w1: int = 48,
    n_frames: int = 16,
    noise_sig: float = 0.002,
    seed: int = 17,
):
    rng = np.random.default_rng(seed)
    h2, w2 = 2 * h1, 2 * w1
    yy, xx = np.mgrid[:h2, :w2].astype(np.float64)
    cy, cx = h2 * 0.5, w2 * 0.5
    rr = np.hypot((xx - cx) / (h2 * 0.30), (yy - cy) / (h2 * 0.30))
    base = 0.05 * np.exp(-1.1 * rr * rr) * (1.0 + 0.35 * np.sin(xx * 0.35) * np.cos(yy * 0.30))
    # Add compact Gaussian stars (FWHM_2x ~ 3.2 px -> FWHM_1x ~ 1.6 px)
    stars = np.zeros((h2, w2), dtype=np.float64)
    for sy, sx, fl in ((24.3, 28.7, 0.45), (38.1, 62.4, 0.38), (64.6, 36.2, 0.50), (66.2, 68.8, 0.42)):
        stars += fl * np.exp(-0.5 * ((xx - sx) ** 2 + (yy - sy) ** 2) / (1.35**2))
    scene_g = np.maximum(gaussian_filter(base, 1.0) + stars, 0.0)
    scene_rgb = np.stack([scene_g * 1.05, scene_g, scene_g * 0.92], axis=0)

    affines_ch = np.zeros((n_frames, 3, 2, 3), dtype=np.float64)
    shifts_1x = rng.uniform(-1.5, 1.5, size=(n_frames, 2))
    shifts_1x[0] = 0.0
    for k in range(n_frames):
        dx2, dy2 = 2.0 * shifts_1x[k, 0], 2.0 * shifts_1x[k, 1]
        M = np.array([[2.0, 0.0, 0.5 + dx2], [0.0, 2.0, 0.5 + dy2]], dtype=np.float64)
        affines_ch[k, :] = M

    frame_gain = np.ones((n_frames, 3), dtype=np.float64)
    frame_sky = np.full((n_frames, 3), 0.02, dtype=np.float64)
    frame_sig = np.full((n_frames, 3), noise_sig, dtype=np.float64)

    clean_cube = _forward_sbox_bayer(scene_rgb, affines_ch, frame_gain, h1, w1)
    noisy_cube = (clean_cube + 0.02 + rng.normal(0.0, noise_sig, clean_cube.shape)).astype(np.float32)

    # Simple drizzle-like smooth initialization (blurred noisy reference)
    drz_init = np.stack([gaussian_filter(scene_rgb[c], 1.2) + 0.02 for c in range(3)], axis=0).astype(np.float32)
    return scene_rgb, noisy_cube, affines_ch, frame_sky, frame_gain, frame_sig, drz_init


def test_m25_stencil_matches_matrix_free_normal_operator() -> None:
    """Verify M25 * x reproduces S_box^T W S_box x to float32 machine precision."""
    scene_rgb, cube, affines_ch, frame_sky, frame_gain, frame_sig, drz_init = _make_dithered_bayer_dataset(
        h1=32, w1=32, n_frames=10, noise_sig=0.002, seed=101
    )
    h1, w1 = 32, 32
    h2, w2 = 64, 64
    all_idx = np.arange(10, dtype=np.int32)
    bad_mask = np.zeros((h1, w1), dtype=np.uint8)
    p_init = np.maximum(drz_init[1].astype(np.float64) - 0.02, 0.0)

    # Disable clipping and Huber to test pure exact linear normal operator
    M25, _, _ = _accum_m25_tile_from_cube(
        cube, bad_mask, 0, 0, all_idx, affines_ch, frame_sky, frame_gain, frame_sig,
        p_init, 1, 0, 0, h2, w2, 1e9, 0.0, 0.0, 0, 0, 1, 1,
    )

    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 1.0, (h2, w2)).astype(np.float32)
    y_stencil = apply_m25_stencil_fp32(M25, x)

    # Direct S_box^T W S_box x via explicit forward + adjoint loop in float64
    y_direct = np.zeros((h2, w2), dtype=np.float64)
    w_f = 1.0 / (0.002**2)
    for k in range(10):
        M = affines_ch[k, 1]
        for v in range(h1):
            for u in range(w1):
                if ((v & 1) == 0 and (u & 1) == 0) or ((v & 1) == 1 and (u & 1) == 1):
                    continue
                x2 = M[0, 0] * u + M[0, 1] * v + M[0, 2]
                y2 = M[1, 0] * u + M[1, 1] * v + M[1, 2]
                ux, uy = x2 - 0.5, y2 - 0.5
                ix, iy = int(np.floor(ux)), int(np.floor(uy))
                if ix < 0 or iy < 0 or ix >= w2 - 2 or iy >= h2 - 2:
                    continue
                tx, ty = ux - ix, uy - iy
                wx = (0.5 * (1.0 - tx), 0.5, 0.5 * tx)
                wy = (0.5 * (1.0 - ty), 0.5, 0.5 * ty)
                pred = 0.0
                for a in range(3):
                    for b in range(3):
                        pred += wy[a] * wx[b] * float(x[iy + a, ix + b])
                for a in range(3):
                    for b in range(3):
                        y_direct[iy + a, ix + b] += w_f * (wy[a] * wx[b]) * pred

    rel_err = float(np.linalg.norm(y_stencil.astype(np.float64) - y_direct) / np.linalg.norm(y_direct))
    assert rel_err < 1e-6


def test_neumann_laplacian_symmetry_and_dc_conservation() -> None:
    """Verify Neumann Laplacian L is symmetric PSD with L @ 1 == 0 and 1^T @ L == 0."""
    rng = np.random.default_rng(202)
    u = rng.normal(0.0, 1.0, (40, 44)).astype(np.float32)
    v = rng.normal(0.0, 1.0, (40, 44)).astype(np.float32)
    ones = np.ones((40, 44), dtype=np.float32)

    assert float(np.max(np.abs(_lap_neumann_fp32(ones)))) == 0.0
    assert abs(float(np.sum(_lap_neumann_fp32(u)))) < 1e-4

    # Symmetry <Lu, v> == <u, Lv> and PSD <Lu, u> >= 0
    lhs = float(np.sum(_lap_neumann_fp32(u).astype(np.float64) * v.astype(np.float64)))
    rhs = float(np.sum(u.astype(np.float64) * _lap_neumann_fp32(v).astype(np.float64)))
    assert abs(lhs - rhs) / max(abs(lhs), 1.0) < 1e-6
    quad = float(np.sum(u.astype(np.float64) * _lap_neumann_fp32(u).astype(np.float64)))
    assert quad > 0.0


def test_m25_stack_cube_accuracy_and_zero_seam_tiling() -> None:
    """Verify biharm-adapt/biharm reconstruction accuracy, zero negative pixels, and tile-seam parity."""
    scene_rgb, cube, affines_ch, frame_sky, frame_gain, frame_sig, drz_init = _make_dithered_bayer_dataset(
        h1=48, w1=48, n_frames=16, noise_sig=0.0015, seed=303
    )
    h2, w2 = 96, 96

    out_mono, info_mono = m25_stack_cube(
        cube, 0, 0, affines_ch, frame_sky, frame_gain, frame_sig,
        y0_2x=0, x0_2x=0, out_h=h2, out_w=w2, drz_init=drz_init,
        mode="biharm-adapt", tile_inner=128, pad_px=32, n_cg=36,
    )
    out_tiled, info_tiled = m25_stack_cube(
        cube, 0, 0, affines_ch, frame_sky, frame_gain, frame_sig,
        y0_2x=0, x0_2x=0, out_h=h2, out_w=w2, drz_init=drz_init,
        mode="biharm-adapt", tile_inner=48, pad_px=24, n_cg=36,
    )
    out_biharm, info_biharm = m25_stack_cube(
        cube, 0, 0, affines_ch, frame_sky, frame_gain, frame_sig,
        y0_2x=0, x0_2x=0, out_h=h2, out_w=w2, drz_init=drz_init,
        mode="biharm", tile_inner=128, pad_px=32, n_cg=36,
    )

    assert info_mono["negative_px"] == 0
    assert info_biharm["negative_px"] == 0
    assert info_tiled["n_tiles"] == 4
    assert np.all(np.isfinite(out_mono))

    # Interior accuracy against ground truth (avoiding 8 px dither margin)
    sl = (slice(None), slice(12, -12), slice(12, -12))
    truth = scene_rgb[sl] + 0.02
    rmse_m25 = float(np.sqrt(np.mean((out_mono[sl] - truth) ** 2)))
    rmse_init = float(np.sqrt(np.mean((drz_init[sl] - truth) ** 2)))
    assert rmse_m25 < rmse_init

    # Tiled vs. monolithic seam parity inside interior
    seam_diff = np.abs(out_tiled[sl] - out_mono[sl])
    assert float(np.median(seam_diff)) < 1e-4


def test_streaming_files_and_cli_smoke() -> None:
    """Verify full m25_stack_from_files and CLI end-to-end on synthetic FITS frames."""
    _, cube, _, _, _, _, _ = _make_dithered_bayer_dataset(h1=40, w1=40, n_frames=6, noise_sig=0.002, seed=404)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        frame_paths = []
        rows = []
        files_map = {}
        ids = []
        for k in range(cube.shape[0]):
            p = tmp_path / f"frame_{k:02d}.fits"
            fits.PrimaryHDU(cube[k]).writeto(p, overwrite=True)
            frame_paths.append(p)
            ids.append(k + 1)
            rows.append("R0 0.0 0.0 0.0 1.0 0 H 1 0 0 0 1 0 0 0 1")
            files_map[str(k + 1)] = {"input": str(p)}

        manifest = tmp_path / "inputs.json"
        manifest.write_text(json.dumps({"ids": ids, "rows": rows, "files": files_map}), encoding="utf-8")
        out_fits = tmp_path / "out_m25.fits"
        out_json = tmp_path / "out_info.json"

        rc = cli_main([
            "--inputs-json", str(manifest),
            "-o", str(out_fits),
            "--json", str(out_json),
            "--mode", "biharm",
            "--no-rgb-affine",
            "--quiet",
        ])
        assert rc == 0
        with fits.open(out_fits, memmap=False) as hdul:
            data = hdul[0].data.copy()
        assert data.shape == (3, 80, 80)
        assert int(np.sum(data < 0.0)) == 0
        info = json.loads(out_json.read_text(encoding="utf-8"))
        assert info["resolved_mode"] == "biharm"
        assert info["n_frames"] == 6


def test_siril_homography_helper() -> None:
    H = np.eye(3, dtype=np.float64)
    M = siril_h_to_affine_2x(H, size_1x=100)
    assert np.allclose(M[:, :2], np.diag([2.0, 2.0]))
    assert np.allclose(M[:, 2], [0.5, 0.5])


if __name__ == "__main__":
    for _fn in (
        test_m25_stencil_matches_matrix_free_normal_operator,
        test_neumann_laplacian_symmetry_and_dc_conservation,
        test_m25_stack_cube_accuracy_and_zero_seam_tiling,
        test_streaming_files_and_cli_smoke,
        test_siril_homography_helper,
    ):
        _fn()
        print(f"PASS: {_fn.__name__}")
