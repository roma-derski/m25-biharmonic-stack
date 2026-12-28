r"""Addition 1 (`01_idrizzle_synthetic_and_scaling.py`):
Academic `iDrizzle` (Fruchter 2011) Baseline, Exact `M25` Stencil Parity Proof,
Controlled Synthetic Ground-Truth Accuracy (Undersampled vs. Well-Sampled + `0.3x sigma` LSB Streams),
and `O(1)`-in-`N` vs. `O(N)` Wall-Clock Scaling Benchmark (`N = 20, 50, 100, 200`).

Methods compared with IDENTICAL `@nb.njit(parallel=True)` kernels and thread pools:
  1. `drizzle_pf050`        : Standard 2x CFA Drizzle (`pixfrac = 0.50`, bilinear drop)
  2. `drizzle_pf025`        : Tight 2x CFA Drizzle (`pixfrac = 0.25`, box drop)
  3. `idrizzle_k6`          : Classic Fruchter (2011) Landweber `iDrizzle` (`K = 6` iters, `S_box`)
  4. `idrizzle_k15`         : Classic Fruchter (2011) Landweber `iDrizzle` (`K = 15` iters, `S_box`)
  5. `idrizzle_k36`         : Classic Fruchter (2011) Landweber `iDrizzle` (`K = 36` iters, unregularized)
  6. `idrizzle_biharm_adapt`: Matrix-free `O(N)`-per-CG-iter SPD Biharmonic-Adapt (parity & speed control!)
  7. `m25_biharm_adapt`     : Production `astro-open/m25_stack.py` (`biharm-adapt`, `O(1)` per CG iter)
  8. `m25_biharm`           : Production `astro-open/m25_stack.py` (`biharm`, uniform `L^2`, `O(1)` per CG iter)

Outputs:
  - `E:\dev\astro-open\paper_m25_stack\idrizzle_synthetic_scaling_metrics.json`
  - `E:\dev\astro-open\paper_m25_stack\idrizzle_scaling_plot_arrays.npz`
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numba as nb
import numpy as np
from scipy.fft import irfft2, rfft2
from scipy.ndimage import gaussian_filter, gaussian_filter1d

RESULTS_DIR = Path(__file__).resolve().parent / "results"
OUT_DIR = RESULTS_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)


from m25_biharmonic_stack import core as m25s

ARCSEC_PER_PX2X = 2.9806269463936603


# =============================================================================
# 1. FAIR NUMBA PARALLEL KERNELS: S_box FORWARD, ADJOINT, iDRIZZLE, & PF=0.25
# =============================================================================
@nb.njit(parallel=True)
def forward_sbox_bayer_cube(
    scene_rgb: np.ndarray,
    affines_ch: np.ndarray,
    frame_gain: np.ndarray,
    h1: int,
    w1: int,
    y0_2x: int,
    x0_2x: int,
) -> np.ndarray:
    """Exact `2x2` photosite pixel-box forward sampling `y_k = g_k * S_box,k x` for RGGB Bayer frames."""
    nf = affines_ch.shape[0]
    h2, w2 = scene_rgb.shape[1], scene_rgb.shape[2]
    out = np.zeros((nf, h1, w1), dtype=np.float64)
    for k in nb.prange(nf):
        for v in range(h1):
            v2 = v & 1
            for u in range(w1):
                u2 = u & 1
                c = 0 if (v2 == 0 and u2 == 0) else (2 if (v2 == 1 and u2 == 1) else 1)
                M = affines_ch[k, c]
                x2 = M[0, 0] * u + M[0, 1] * v + M[0, 2] - x0_2x
                y2 = M[1, 0] * u + M[1, 1] * v + M[1, 2] - y0_2x
                ux = x2 - 0.5
                uy = y2 - 0.5
                ix = int(np.floor(ux))
                iy = int(np.floor(uy))
                if ix < 0 or iy < 0 or ix >= w2 - 2 or iy >= h2 - 2:
                    continue
                tx = ux - ix
                ty = uy - iy
                wx0, wx1, wx2 = 0.5 * (1.0 - tx), 0.5, 0.5 * tx
                wy0, wy1, wy2 = 0.5 * (1.0 - ty), 0.5, 0.5 * ty
                sc = scene_rgb[c]
                val = (
                    wy0 * (wx0 * sc[iy, ix] + wx1 * sc[iy, ix + 1] + wx2 * sc[iy, ix + 2])
                    + wy1 * (wx0 * sc[iy + 1, ix] + wx1 * sc[iy + 1, ix + 1] + wx2 * sc[iy + 1, ix + 2])
                    + wy2 * (wx0 * sc[iy + 2, ix] + wx1 * sc[iy + 2, ix + 1] + wx2 * sc[iy + 2, ix + 2])
                )
                out[k, v, u] = frame_gain[k, c] * val
    return out


@nb.njit(parallel=True)
def drizzle_pixfrac_cube_channel(
    cube: np.ndarray,
    affines_ch: np.ndarray,
    frame_sky: np.ndarray,
    frame_gain: np.ndarray,
    frame_sig: np.ndarray,
    c_idx: int,
    h2: int,
    w2: int,
    y0_2x: int,
    x0_2x: int,
    pixfrac: float,
) -> np.ndarray:
    """Exact square-kernel CFA Drizzle for one channel with configurable `pixfrac in (0, 0.5]`."""
    nf, h1, w1 = cube.shape
    inv_2pf = 1.0 / (2.0 * pixfrac)
    n_threads = nb.get_num_threads()
    num_t = np.zeros((n_threads, h2, w2), dtype=np.float64)
    wt_t = np.zeros((n_threads, h2, w2), dtype=np.float64)
    chunk = (nf + n_threads - 1) // n_threads
    for tid in nb.prange(n_threads):
        f0 = tid * chunk
        f1 = min(nf, f0 + chunk)
        for k in range(f0, f1):
            M = affines_ch[k, c_idx]
            m00, m01, m02 = M[0, 0], M[0, 1], M[0, 2]
            m10, m11, m12 = M[1, 0], M[1, 1], M[1, 2]
            bg = frame_sky[k, c_idx]
            gf = frame_gain[k, c_idx]
            sf = frame_sig[k, c_idx]
            wf = (gf / max(sf, 1e-10)) ** 2
            img = cube[k]
            for v in range(h1):
                v2 = v & 1
                for u in range(w1):
                    u2 = u & 1
                    ch = 0 if (v2 == 0 and u2 == 0) else (2 if (v2 == 1 and u2 == 1) else 1)
                    if ch != c_idx:
                        continue
                    x2 = m00 * u + m01 * v + m02 - x0_2x
                    y2 = m10 * u + m11 * v + m12 - y0_2x
                    ix = int(np.floor(x2))
                    iy = int(np.floor(y2))
                    if ix < 0 or iy < 0 or ix >= w2 - 1 or iy >= h2 - 1:
                        continue
                    wx0 = max(0.0, min(x2 + pixfrac, ix + 0.5) - max(x2 - pixfrac, ix - 0.5)) * inv_2pf
                    wx1 = 1.0 - wx0
                    wy0 = max(0.0, min(y2 + pixfrac, iy + 0.5) - max(y2 - pixfrac, iy - 0.5)) * inv_2pf
                    wy1 = 1.0 - wy0
                    val = (img[v, u] - bg) / gf
                    vw = wf * val
                    w00, w01, w10, w11 = wy0 * wx0, wy0 * wx1, wy1 * wx0, wy1 * wx1
                    num_t[tid, iy, ix] += vw * w00
                    num_t[tid, iy, ix + 1] += vw * w01
                    num_t[tid, iy + 1, ix] += vw * w10
                    num_t[tid, iy + 1, ix + 1] += vw * w11
                    wt_t[tid, iy, ix] += wf * w00
                    wt_t[tid, iy, ix + 1] += wf * w01
                    wt_t[tid, iy + 1, ix] += wf * w10
                    wt_t[tid, iy + 1, ix + 1] += wf * w11
    num = np.zeros((h2, w2), dtype=np.float64)
    wt = np.zeros((h2, w2), dtype=np.float64)
    for tid in range(n_threads):
        num += num_t[tid]
        wt += wt_t[tid]
    out = np.zeros((h2, w2), dtype=np.float32)
    for y in range(h2):
        for x in range(w2):
            out[y, x] = np.float32(num[y, x] / wt[y, x]) if wt[y, x] > 1e-18 else np.float32(0.0)
    return out


@nb.njit(parallel=True)
def sbox_normal_matvec_fp32(
    v_2x: np.ndarray,
    cube: np.ndarray,
    affines_ch: np.ndarray,
    frame_sky: np.ndarray,
    frame_gain: np.ndarray,
    frame_sig: np.ndarray,
    c_idx: int,
    y0_2x: int,
    x0_2x: int,
    apply_to_data: bool,
    residual_mode: bool,
) -> np.ndarray:
    """Matrix-free `O(N)` scatter-gather pass across all `N` raw frames:
      - If `residual_mode=True`  : computes `S_box^T W (y - b - g * S_box v)` (classic `iDrizzle` gradient!)
      - If `apply_to_data=True`  : computes `S_box^T W (y - b)` (RHS)
      - Else                     : computes `S_box^T W S_box v` (matrix-free CG matvec!)
    Uses the exact same row-partitioned zero-copy parallel loop as `_accum_m25_tile_from_cube`!
    """
    nf, h1, w1 = cube.shape
    h2, w2 = v_2x.shape
    n_threads = nb.get_num_threads()
    out = np.zeros((h2, w2), dtype=np.float32)
    row_chunk = (h2 + n_threads - 1) // n_threads
    for tid in nb.prange(n_threads):
        ry0 = tid * row_chunk
        ry1 = min(h2, ry0 + row_chunk)
        if ry0 >= ry1:
            continue
        wx = np.empty(3, dtype=np.float64)
        wy = np.empty(3, dtype=np.float64)
        for k in range(nf):
            M = affines_ch[k, c_idx]
            m00, m01, m02 = M[0, 0], M[0, 1], M[0, 2]
            m10, m11, m12 = M[1, 0], M[1, 1], M[1, 2]
            bg = frame_sky[k, c_idx]
            gf = frame_gain[k, c_idx]
            sf = frame_sig[k, c_idx]
            w_f = 1.0 / max(sf * sf, 1e-18)
            img = cube[k]
            if abs(m11) > 1e-6:
                yu0 = m12 - y0_2x
                yu1 = m10 * (w1 - 1) + m12 - y0_2x
                y_u_min = yu0 if yu0 < yu1 else yu1
                y_u_max = yu1 if yu0 < yu1 else yu0
                va = (ry0 - 3.0 - y_u_max) / m11
                vb = (ry1 + 2.0 - y_u_min) / m11
                v_lo = int(np.floor(va if va < vb else vb))
                v_hi = int(np.ceil(vb if va < vb else va)) + 1
                lv0 = v_lo if v_lo > 0 else 0
                lv1 = v_hi if v_hi < h1 else h1
            else:
                lv0 = 0
                lv1 = h1
            for v in range(lv0, lv1):
                v2 = v & 1
                for u in range(w1):
                    u2 = u & 1
                    ch = 0 if (v2 == 0 and u2 == 0) else (2 if (v2 == 1 and u2 == 1) else 1)
                    if ch != c_idx:
                        continue
                    y2 = m10 * u + m11 * v + m12 - y0_2x
                    uy = y2 - 0.5
                    iy = int(np.floor(uy))
                    if iy < 0 or iy >= h2 - 2 or iy + 2 < ry0 or iy >= ry1:
                        continue
                    x2 = m00 * u + m01 * v + m02 - x0_2x
                    ux = x2 - 0.5
                    ix = int(np.floor(ux))
                    if ix < 0 or ix >= w2 - 2:
                        continue
                    tx = ux - ix
                    ty = uy - iy
                    wx[0] = 0.5 * (1.0 - tx)
                    wx[1] = 0.5
                    wx[2] = 0.5 * tx
                    wy[0] = 0.5 * (1.0 - ty)
                    wy[1] = 0.5
                    wy[2] = 0.5 * ty
                    if apply_to_data:
                        rhs_val = np.float32(w_f * gf * (img[v, u] - bg))
                    else:
                        pred = 0.0
                        for a in range(3):
                            ya = iy + a
                            wya = wy[a]
                            for b in range(3):
                                pred += wya * wx[b] * v_2x[ya, ix + b]
                        if residual_mode:
                            rhs_val = np.float32(w_f * gf * ((img[v, u] - bg) - gf * pred))
                        else:
                            rhs_val = np.float32(w_f * gf * gf * pred)
                    for a in range(3):
                        ya = iy + a
                        if ya < ry0 or ya >= ry1:
                            continue
                        wya = wy[a]
                        for b in range(3):
                            out[ya, ix + b] += rhs_val * np.float32(wya * wx[b])
    return out


@nb.njit(parallel=True)
def sbox_diag_and_rhs_fp64(
    cube: np.ndarray,
    affines_ch: np.ndarray,
    frame_sky: np.ndarray,
    frame_gain: np.ndarray,
    frame_sig: np.ndarray,
    c_idx: int,
    h2: int,
    w2: int,
    y0_2x: int,
    x0_2x: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact Jacobi diagonal `D = S_box^T W 1` (row-sum weight map) and `b = S_box^T W (y - b)`."""
    nf, h1, w1 = cube.shape
    n_threads = nb.get_num_threads()
    d_t = np.zeros((n_threads, h2, w2), dtype=np.float64)
    b_t = np.zeros((n_threads, h2, w2), dtype=np.float64)
    chunk = (nf + n_threads - 1) // n_threads
    for tid in nb.prange(n_threads):
        f0 = tid * chunk
        f1 = min(nf, f0 + chunk)
        wx = np.empty(3, dtype=np.float64)
        wy = np.empty(3, dtype=np.float64)
        for k in range(f0, f1):
            M = affines_ch[k, c_idx]
            m00, m01, m02 = M[0, 0], M[0, 1], M[0, 2]
            m10, m11, m12 = M[1, 0], M[1, 1], M[1, 2]
            bg = frame_sky[k, c_idx]
            gf = frame_gain[k, c_idx]
            sf = frame_sig[k, c_idx]
            w_f = 1.0 / max(sf * sf, 1e-18)
            img = cube[k]
            for v in range(h1):
                v2 = v & 1
                for u in range(w1):
                    u2 = u & 1
                    ch = 0 if (v2 == 0 and u2 == 0) else (2 if (v2 == 1 and u2 == 1) else 1)
                    if ch != c_idx:
                        continue
                    x2 = m00 * u + m01 * v + m02 - x0_2x
                    y2 = m10 * u + m11 * v + m12 - y0_2x
                    ux = x2 - 0.5
                    uy = y2 - 0.5
                    ix = int(np.floor(ux))
                    iy = int(np.floor(uy))
                    if ix < 0 or iy < 0 or ix >= w2 - 2 or iy >= h2 - 2:
                        continue
                    tx = ux - ix
                    ty = uy - iy
                    wx[0] = 0.5 * (1.0 - tx)
                    wx[1] = 0.5
                    wx[2] = 0.5 * tx
                    wy[0] = 0.5 * (1.0 - ty)
                    wy[1] = 0.5
                    wy[2] = 0.5 * ty
                    wt_m = w_f * gf * gf
                    wt_b = w_f * gf * (img[v, u] - bg)
                    for a in range(3):
                        ya = iy + a
                        wya = wy[a]
                        for b in range(3):
                            wab = wya * wx[b]
                            d_t[tid, ya, ix + b] += wt_m * wab
                            b_t[tid, ya, ix + b] += wt_b * wab
    D = np.zeros((h2, w2), dtype=np.float64)
    bv = np.zeros((h2, w2), dtype=np.float64)
    for tid in range(n_threads):
        D += d_t[tid]
        bv += b_t[tid]
    return D, bv


@nb.njit(parallel=True)
def sbox_normal_fp64_check(
    v_2x: np.ndarray,
    affines_ch: np.ndarray,
    frame_gain: np.ndarray,
    frame_sig: np.ndarray,
    c_idx: int,
    h1: int,
    w1: int,
) -> np.ndarray:
    """Float64 exact `S_box^T W S_box v` for verifying `M25` stencil parity to machine epsilon."""
    nf = affines_ch.shape[0]
    h2, w2 = v_2x.shape
    n_threads = nb.get_num_threads()
    acc_t = np.zeros((n_threads, h2, w2), dtype=np.float64)
    chunk = (nf + n_threads - 1) // n_threads
    for tid in nb.prange(n_threads):
        f0 = tid * chunk
        f1 = min(nf, f0 + chunk)
        wx = np.empty(3, dtype=np.float64)
        wy = np.empty(3, dtype=np.float64)
        for k in range(f0, f1):
            M = affines_ch[k, c_idx]
            gf = frame_gain[k, c_idx]
            sf = frame_sig[k, c_idx]
            wt_m = (gf * gf) / max(sf * sf, 1e-18)
            for v in range(h1):
                v2 = v & 1
                for u in range(w1):
                    u2 = u & 1
                    ch = 0 if (v2 == 0 and u2 == 0) else (2 if (v2 == 1 and u2 == 1) else 1)
                    if ch != c_idx:
                        continue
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
                    wx[0] = 0.5 * (1.0 - tx)
                    wx[1] = 0.5
                    wx[2] = 0.5 * tx
                    wy[0] = 0.5 * (1.0 - ty)
                    wy[1] = 0.5
                    wy[2] = 0.5 * ty
                    pred = 0.0
                    for a in range(3):
                        for b in range(3):
                            pred += wy[a] * wx[b] * v_2x[iy + a, ix + b]
                    rhs = wt_m * pred
                    for a in range(3):
                        for b in range(3):
                            acc_t[tid, iy + a, ix + b] += rhs * wy[a] * wx[b]
    out = np.zeros((h2, w2), dtype=np.float64)
    for tid in range(n_threads):
        out += acc_t[tid]
    return out


@nb.njit(parallel=True)
def build_m25_fp64_check(
    affines_ch: np.ndarray,
    frame_gain: np.ndarray,
    frame_sig: np.ndarray,
    c_idx: int,
    h1: int,
    w1: int,
    h2: int,
    w2: int,
) -> np.ndarray:
    """Float64 exact `M25` stencil builder for machine-precision parity check."""
    nf = affines_ch.shape[0]
    n_threads = nb.get_num_threads()
    M_t = np.zeros((n_threads, 25, h2, w2), dtype=np.float64)
    chunk = (nf + n_threads - 1) // n_threads
    for tid in nb.prange(n_threads):
        f0 = tid * chunk
        f1 = min(nf, f0 + chunk)
        wx = np.empty(3, dtype=np.float64)
        wy = np.empty(3, dtype=np.float64)
        w9 = np.empty(9, dtype=np.float64)
        for k in range(f0, f1):
            M = affines_ch[k, c_idx]
            gf = frame_gain[k, c_idx]
            sf = frame_sig[k, c_idx]
            wt_m = (gf * gf) / max(sf * sf, 1e-18)
            for v in range(h1):
                v2 = v & 1
                for u in range(w1):
                    u2 = u & 1
                    ch = 0 if (v2 == 0 and u2 == 0) else (2 if (v2 == 1 and u2 == 1) else 1)
                    if ch != c_idx:
                        continue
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
                    wx[0] = 0.5 * (1.0 - tx)
                    wx[1] = 0.5
                    wx[2] = 0.5 * tx
                    wy[0] = 0.5 * (1.0 - ty)
                    wy[1] = 0.5
                    wy[2] = 0.5 * ty
                    for a in range(3):
                        for b in range(3):
                            w9[a * 3 + b] = wy[a] * wx[b]
                    for p in range(9):
                        ap, bp = p // 3, p % 3
                        yp, xp = iy + ap, ix + bp
                        wp = wt_m * w9[p]
                        for q in range(9):
                            aq, bq = q // 3, q % 3
                            tap = (aq - ap + 2) * 5 + (bq - bp + 2)
                            M_t[tid, tap, yp, xp] += wp * w9[q]
    M25 = np.zeros((25, h2, w2), dtype=np.float64)
    for tid in range(n_threads):
        M25 += M_t[tid]
    return M25


def apply_m25_fp64_check(M25: np.ndarray, x: np.ndarray) -> np.ndarray:
    H, W = x.shape
    out = np.zeros((H, W), dtype=np.float64)
    for dy in range(-2, 3):
        ys = slice(max(0, -dy), H - max(0, dy))
        yd = slice(max(0, dy), H - max(0, -dy))
        for dx in range(-2, 3):
            xs = slice(max(0, -dx), W - max(0, dx))
            xd = slice(max(0, dx), W - max(0, -dx))
            out[ys, xs] += M25[(dy + 2) * 5 + (dx + 2), ys, xs] * x[yd, xd]
    return out


def run_idrizzle_landweber(
    cube: np.ndarray,
    affines_ch: np.ndarray,
    frame_sky: np.ndarray,
    frame_gain: np.ndarray,
    frame_sig: np.ndarray,
    init_rgb: np.ndarray,
    ref_sky: np.ndarray,
    y0_2x: int,
    x0_2x: int,
    checkpoints: Tuple[int, ...] = (6, 15, 36),
    step: float = 0.90,
) -> Dict[int, np.ndarray]:
    """Classic Fruchter (2011) Landweber `iDrizzle` scatter-gather reconstruction on raw CFA frames."""
    _, h2, w2 = init_rgb.shape
    max_k = max(checkpoints)
    snaps: Dict[int, np.ndarray] = {k: np.empty((3, h2, w2), dtype=np.float32) for k in checkpoints}
    for c in range(3):
        D, _ = sbox_diag_and_rhs_fp64(cube, affines_ch, frame_sky, frame_gain, frame_sig, c, h2, w2, y0_2x, x0_2x)
        inv_D = (np.float32(step) / np.maximum(D, 1e-12)).astype(np.float32)
        x = np.maximum(init_rgb[c].astype(np.float32) - np.float32(ref_sky[c]), np.float32(0.0))
        for it in range(1, max_k + 1):
            grad = sbox_normal_matvec_fp32(
                x, cube, affines_ch, frame_sky, frame_gain, frame_sig, c, y0_2x, x0_2x, False, True
            )
            x = np.maximum(x + inv_D * grad, np.float32(0.0))
            if it in snaps:
                snaps[it][c] = x + np.float32(ref_sky[c])
    return snaps


def solve_idrizzle_matrix_free_cg(
    cube: np.ndarray,
    affines_ch: np.ndarray,
    frame_sky: np.ndarray,
    frame_gain: np.ndarray,
    frame_sig: np.ndarray,
    init_net_c: np.ndarray,
    b_c: np.ndarray,
    D_c: np.ndarray,
    w_med: float,
    w4_map: np.ndarray,
    c_idx: int,
    y0_2x: int,
    x0_2x: int,
    lam2: float = 0.006,
    n_cg: int = 36,
) -> Tuple[np.ndarray, float]:
    """Matrix-free `O(N)`-per-iteration PCG solver for the EXACT same Biharmonic-Adapt system as `m25_stack.py`."""
    l2 = np.float32(lam2 * w_med)
    w4 = w4_map.astype(np.float32) * np.float32(w_med)
    inv_diag = np.float32(1.0) / np.maximum(D_c.astype(np.float32) + np.float32(4.0) * l2 + np.float32(20.0) * w4, np.float32(1e-12))

    def matvec(v: np.ndarray) -> np.ndarray:
        lv = m25s._lap_neumann_fp32(v)
        return (
            sbox_normal_matvec_fp32(v, cube, affines_ch, frame_sky, frame_gain, frame_sig, c_idx, y0_2x, x0_2x, False, False)
            + l2 * lv
            + m25s._lap_neumann_fp32(w4 * lv)
        )

    t_iter0 = time.perf_counter()
    x = np.maximum(init_net_c.astype(np.float32), np.float32(0.0))
    r = b_c.astype(np.float32) - matvec(x)
    z = inv_diag * r
    p = z.copy()
    rz_old = float(np.sum(r.astype(np.float64) * z.astype(np.float64)))
    b_norm2 = max(float(np.sum(b_c.astype(np.float64) ** 2)), 1e-24)
    n_done = 0
    for it in range(n_cg):
        Ap = matvec(p)
        denom = float(np.sum(p.astype(np.float64) * Ap.astype(np.float64)))
        if denom <= 1e-24:
            break
        alpha = np.float32(rz_old / denom)
        x = x + alpha * p
        r = r - alpha * Ap
        z = inv_diag * r
        rz_new = float(np.sum(r.astype(np.float64) * z.astype(np.float64)))
        n_done = it + 1
        if rz_new < 1e-10 * b_norm2:
            break
        p = z + np.float32(rz_new / max(rz_old, 1e-24)) * p
        rz_old = rz_new
    elapsed = time.perf_counter() - t_iter0
    return np.maximum(x, np.float32(0.0)), elapsed / max(n_done, 1)


# =============================================================================
# 2. SYNTHETIC ASTROPHYSICAL SCENE & GROUND-TRUTH EVALUATION
# =============================================================================
def make_synthetic_rgb_scene(size_2x: int = 512, seed: int = 20261227) -> Tuple[np.ndarray, np.ndarray, List[Tuple[float, float, float]]]:
    """Generate a high-resolution `2x`-grid positive RGB galaxy/dust-lane + starfield scene
    plus clean diffuse star-mask (`star_mask`) and true unsaturated star positions/fluxes.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size_2x, :size_2x].astype(np.float64)
    cy, cx = size_2x * 0.5, size_2x * 0.5
    dx, dy = (xx - cx) / (size_2x * 0.34), (yy - cy) / (size_2x * 0.34)
    rr = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)

    env = 0.018 * np.exp(-0.95 * rr * rr)
    spiral = 0.012 * np.exp(-1.15 * rr * rr) * (0.5 + 0.5 * np.cos(2.0 * th - 5.2 * np.log(rr + 0.16)))
    wn = rng.normal(0.0, 1.0, (size_2x, size_2x))
    ky = np.fft.fftfreq(size_2x)[:, None]
    kx = np.fft.rfftfreq(size_2x)[None, :]
    fr = np.hypot(ky, kx)
    filt = np.where(fr > 0, np.maximum(fr * size_2x, 1.0) ** (-1.15), 0.0) * np.exp(-((fr * 2.1) ** 4))
    turb = irfft2(rfft2(wn) * filt, s=(size_2x, size_2x))
    turb = (turb - np.mean(turb)) / max(np.std(turb), 1e-9)
    # Crisp dark dust lanes and bright H II knots
    dust = 1.0 - 0.58 * np.exp(-np.abs(turb) * 2.4) * np.exp(-0.7 * rr * rr)
    knots = 0.022 * np.maximum(turb - 1.15, 0.0) * np.exp(-0.55 * rr * rr)
    diff_g = np.maximum((env + spiral) * dust + knots, 0.0)
    # Realistic galaxy colors (slightly warmer bulge/arms, bluer knots)
    diff_r = np.maximum(diff_g * (1.06 + 0.10 * np.exp(-2.0 * rr * rr)) - 0.15 * knots, 0.0)
    diff_b = np.maximum(diff_g * (0.90 + 0.08 * (1.0 - np.exp(-1.5 * rr * rr))) + 0.35 * knots, 0.0)
    scene = np.stack([diff_r, diff_g, diff_b], axis=0)

    # Compact star field inside inner eval region with generous spacing
    star_mask = np.zeros((size_2x, size_2x), dtype=bool)
    stars: List[Tuple[float, float, float]] = []
    attempts = 0
    while len(stars) < 55 and attempts < 2000:
        attempts += 1
        sx = float(rng.uniform(44, size_2x - 44))
        sy = float(rng.uniform(44, size_2x - 44))
        if any(np.hypot(sx - px, sy - py) < 22.0 for px, py, _ in stars):
            continue
        fl = float(np.clip(0.35 * (rng.pareto(1.6) + 0.4), 0.15, 1.8))
        ix, iy = int(round(sx)), int(round(sy))
        y1, y2 = max(0, iy - 5), min(size_2x, iy + 6)
        x1, x2 = max(0, ix - 5), min(size_2x, ix + 6)
        g = np.exp(-0.5 * ((xx[y1:y2, x1:x2] - sx) ** 2 + (yy[y1:y2, x1:x2] - sy) ** 2) / (0.35 ** 2))
        g /= max(float(np.sum(g)), 1e-12)
        col = rng.uniform([0.85, 0.95, 0.80], [1.15, 1.05, 1.25])
        for c in range(3):
            scene[c, y1:y2, x1:x2] += fl * col[c] * g
        star_mask |= np.hypot(xx - sx, yy - sy) <= 9.0
        stars.append((sx, sy, fl * col[1]))
    return scene, star_mask, stars


def optical_convolve_rgb(scene_2x: np.ndarray, fwhm_1x_px: float) -> np.ndarray:
    """Convolve the `2x` sky scene with a round optical+seeing Moffat PSF (`beta = 3.2`).
    Matches `E_opt`: exact continuous optical PSF BEFORE `2x2` photosite box sampling `S_box`!
    """
    fwhm_2x = 2.0 * fwhm_1x_px
    beta = 3.2
    alpha = fwhm_2x / (2.0 * np.sqrt(2.0 ** (1.0 / beta) - 1.0))
    half = int(max(12, np.ceil(4.5 * fwhm_2x)))
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float64)
    k = (1.0 + (xx * xx + yy * yy) / (alpha * alpha)) ** (-beta)
    k /= np.sum(k)
    _, H, W = scene_2x.shape
    out = np.empty_like(scene_2x)
    kp = np.zeros((H, W), dtype=np.float64)
    kp[: k.shape[0], : k.shape[1]] = k
    kp = np.roll(np.roll(kp, -half, axis=0), -half, axis=1)
    Fk = rfft2(kp)
    for c in range(3):
        out[c] = np.maximum(irfft2(rfft2(scene_2x[c]) * Fk, s=(H, W)), 0.0)
    return out


def make_random_affines(nf: int, h1: int, w1: int, max_shift_1x: float = 6.0, max_rot_deg: float = 0.4, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    aff = np.zeros((nf, 3, 2, 3), dtype=np.float64)
    cx, cy = (w1 - 1) * 0.5, (h1 - 1) * 0.5
    for k in range(nf):
        ang = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg))
        ca, sa = np.cos(ang), np.sin(ang)
        sx = rng.uniform(-max_shift_1x, max_shift_1x)
        sy = rng.uniform(-max_shift_1x, max_shift_1x)
        M = np.zeros((2, 3), dtype=np.float64)
        M[0, 0] = 2.0 * ca
        M[0, 1] = -2.0 * sa
        M[0, 2] = 2.0 * (cx - ca * cx + sa * cy + sx) + 0.5
        M[1, 0] = 2.0 * sa
        M[1, 1] = 2.0 * ca
        M[1, 2] = 2.0 * (cy - sa * cx - ca * cy + sy) + 0.5
        for c in range(3):
            aff[k, c] = M
    return aff


def compute_truth_frc(est_l: np.ndarray, tru_l: np.ndarray, star_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Compute radial Truth-FRC(k) on star-masked diffuse structure against EXACT `S_true`."""
    H, W = est_l.shape
    ms = gaussian_filter(star_mask.astype(np.float64), 1.5)
    fe = (1.0 - ms) * est_l + ms * gaussian_filter(est_l, 5.0)
    ft = (1.0 - ms) * tru_l + ms * gaussian_filter(tru_l, 5.0)
    win = np.outer(np.hanning(H), np.hanning(W))
    Fe = rfft2((fe - np.mean(fe)) * win)
    Ft = rfft2((ft - np.mean(ft)) * win)
    ky = np.fft.fftfreq(H) * H
    kx = np.fft.rfftfreq(W) * W
    kr = np.hypot(ky[:, None], kx[None, :])
    k_bins = np.arange(8, H // 2 - 4, 4, dtype=np.float64)
    vals = []
    for kb in k_bins:
        mk = (kr >= kb - 2.0) & (kr < kb + 2.0)
        num = float(np.sum(np.real(Fe[mk] * np.conj(Ft[mk]))))
        den = max(np.sqrt(float(np.sum(np.abs(Fe[mk]) ** 2)) * float(np.sum(np.abs(Ft[mk]) ** 2))), 1e-30)
        vals.append(num / den)
    curve = gaussian_filter1d(np.array(vals, dtype=np.float64), 1.0)
    # Crossing frequency for FRC = 0.50 (higher k = sharper!)
    k50 = float(k_bins[-1])
    for i in range(len(k_bins) - 1):
        if curve[i] >= 0.50 and curve[i + 1] < 0.50:
            t = (curve[i] - 0.50) / max(curve[i] - curve[i + 1], 1e-12)
            k50 = float(k_bins[i] + t * (k_bins[i + 1] - k_bins[i]))
            break
    # Also compute FRC AUC over mid-to-high spatial frequencies (k in [24, 150])
    mk_auc = (k_bins >= 24) & (k_bins <= 150)
    auc = float(np.mean(curve[mk_auc]))
    return k_bins, curve, k50, auc


def score_against_truth(
    est_rgb: np.ndarray,
    opt_truth_rgb: np.ndarray,
    star_mask: np.ndarray,
    stars: List[Tuple[float, float, float]],
    sky_bg: np.ndarray,
    pad: int,
    ref_rmse: float | None = None,
    ref_sky_sig: float | None = None,
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Score reconstruction against EXACT optical ground truth `E_opt S_true` (pure stacker accuracy!)."""
    ec = est_rgb[:, pad:-pad, pad:-pad].astype(np.float64) - sky_bg[:, None, None]
    tc = opt_truth_rgb[:, pad:-pad, pad:-pad].astype(np.float64)
    el = m25s._luma(ec)
    tl = m25s._luma(tc)
    sm = star_mask[pad:-pad, pad:-pad]
    keep = ~sm

    # Diffuse RMSE, high-pass correlation, sky noise sigma (measured on residual `el - tl`)
    diff = el - tl
    rmse = float(np.sqrt(np.mean(diff[keep] ** 2)))
    peak_d = max(float(np.percentile(tl[keep], 99.5)), 1e-9)
    psnr = float(20.0 * np.log10(peak_d / max(rmse, 1e-12)))

    hp_e = el - gaussian_filter(el, 2.5)
    hp_t = tl - gaussian_filter(tl, 2.5)
    r_hp = float(np.corrcoef(hp_e[keep], hp_t[keep])[0, 1])

    # Pure high-frequency error noise (2x2 high-pass MAD of residual `el - tl` in quiet sky outer ring)
    sky_sig = float(m25s._mad_sigma((diff - gaussian_filter(diff, 1.5))[keep]))
    # Dark dust-lane / bright-disk noise ratio check
    k_bins, frc_c, k50, auc = compute_truth_frc(el, tl, sm)

    # Star photometry, W50, and Gibbs rim check
    flx_errs, w50s, rims = [], [], []
    oy, ox = np.mgrid[-10:11, -10:11]
    rr = np.hypot(ox, oy)
    ap_f = rr <= 6.0
    ap_rim = (rr >= 5.0) & (rr <= 8.0)
    ap_sky = (rr >= 8.5) & (rr <= 10.5)
    h_in, w_in = el.shape
    for sx, sy, _ in stars:
        lx, ly = int(round(sx)) - pad, int(round(sy)) - pad
        if lx < 12 or ly < 12 or lx >= w_in - 12 or ly >= h_in - 12:
            continue
        pe = ec[1, ly - 10 : ly + 11, lx - 10 : lx + 11]
        pt = tc[1, ly - 10 : ly + 11, lx - 10 : lx + 11]
        be = float(np.median(pe[ap_sky]))
        bt = float(np.median(pt[ap_sky]))
        fe_s = float(np.sum((pe - be)[ap_f]))
        ft_s = float(np.sum((pt - bt)[ap_f]))
        if ft_s > 0.05:
            flx_errs.append((fe_s / ft_s - 1.0) * 100.0)
        net = pe - be
        pk = float(net[10, 10])
        if pk > 0:
            area = float(np.sum(net >= 0.5 * pk))
            w50s.append(2.0 * np.sqrt(max(area, 1.0) / np.pi))
        rim_e = float(np.percentile(((pe - be) - (pt - bt))[ap_rim], 10))
        rims.append(rim_e / max(sky_sig, 1e-12))

    # Fine-band SNR on diffuse truth error (1.0-3.0 px band)
    be_f = gaussian_filter(el, 0.9) - gaussian_filter(el, 2.8)
    bt_f = gaussian_filter(tl, 0.9) - gaussian_filter(tl, 2.8)
    fine_err = float(np.std((be_f - bt_f)[keep]))
    fine_sig = float(np.std(bt_f[keep]))
    fine_snr = fine_sig / max(fine_err, 1e-12)

    rec = {
        "rmse": round(rmse, 7),
        "rmse_rel_drz": round(rmse / max(ref_rmse, 1e-12), 4) if ref_rmse else 1.0,
        "psnr_db": round(psnr, 2),
        "r_hp": round(r_hp, 4),
        "sky_noise_sig": round(sky_sig, 7),
        "noise_pct_vs_drz": round((sky_sig / max(ref_sky_sig, 1e-12) - 1.0) * 100.0, 2) if ref_sky_sig else 0.0,
        "fine_snr_true": round(fine_snr, 3),
        "truth_frc50_k": round(k50, 2),
        "truth_frc_auc": round(auc, 4),
        "star_flux_err_p50_pct": round(float(np.median(flx_errs)), 2) if flx_errs else 0.0,
        "star_w50_g_px2x": round(float(np.median(w50s)), 3) if w50s else 0.0,
        "star_rim_p10_sig": round(float(np.median(rims)), 2) if rims else 0.0,
        "_raw_rmse": rmse,
        "_raw_sky_sig": sky_sig,
    }
    return rec, k_bins, frc_c


def make_stream_2x(h2: int, w2: int, fwhm_arcmin: float, amp: float, angle_deg: float = 28.0) -> np.ndarray:
    sig_px = ((fwhm_arcmin * 60.0) / ARCSEC_PER_PX2X) / 2.35482
    yy, xx = np.mgrid[:h2, :w2].astype(np.float64)
    cy, cx = h2 * 0.5, w2 * 0.5
    th = np.deg2rad(angle_deg)
    d_perp = -(xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)
    d_par = (xx - cx) * np.cos(th) + (yy - cy) * np.sin(th)
    env = np.exp(-0.5 * (d_par / (0.34 * h2)) ** 4)
    return (amp * np.exp(-0.5 * (d_perp / sig_px) ** 2) * env).astype(np.float64)


def run_stackers_on_synthetic_cube(
    cube: np.ndarray,
    affines_ch: np.ndarray,
    frame_sky: np.ndarray,
    frame_gain: np.ndarray,
    frame_sig: np.ndarray,
    ref_sky: np.ndarray,
    h2: int,
    w2: int,
    n_cg: int = 36,
) -> Dict[str, np.ndarray]:
    """Run Drizzle(0.50), Drizzle(0.25), iDrizzle(K=6/15/36), iDrizzle-Biharm-Adapt(CG), M25 Biharm-Adapt, M25 Biharm."""
    nf = cube.shape[0]
    all_idx = np.arange(nf, dtype=np.int32)
    out: Dict[str, np.ndarray] = {}

    drz05 = np.empty((3, h2, w2), dtype=np.float32)
    drz025 = np.empty((3, h2, w2), dtype=np.float32)
    for c in range(3):
        drz05[c] = drizzle_pixfrac_cube_channel(cube, affines_ch, frame_sky, frame_gain, frame_sig, c, h2, w2, 0, 0, 0.50) + np.float32(ref_sky[c])
        drz025[c] = drizzle_pixfrac_cube_channel(cube, affines_ch, frame_sky, frame_gain, frame_sig, c, h2, w2, 0, 0, 0.25) + np.float32(ref_sky[c])
    out["drizzle_pf050"] = np.maximum(drz05, 0.0)
    out["drizzle_pf025"] = np.maximum(drz025, 0.0)

    idrz = run_idrizzle_landweber(cube, affines_ch, frame_sky, frame_gain, frame_sig, drz05, ref_sky, 0, 0, checkpoints=(6, 15, 36), step=0.90)
    out["idrizzle_k6"] = idrz[6]
    out["idrizzle_k15"] = idrz[15]
    out["idrizzle_k36"] = idrz[36]

    w4_map, wsnr_map, _ = m25s.build_global_snr_maps(drz05, ref_sky)
    ch_frac = (0.25, 0.50, 0.25)
    w_med_g = [float(np.sum((frame_gain[:, c] / np.maximum(frame_sig[:, c], 1e-10)) ** 2)) * ch_frac[c] * 0.25 for c in range(3)]

    m25_ba = np.empty((3, h2, w2), dtype=np.float32)
    m25_bh = np.empty((3, h2, w2), dtype=np.float32)
    idrz_ba = np.empty((3, h2, w2), dtype=np.float32)
    for c in range(3):
        p_init = np.maximum(drz05[c].astype(np.float64) - ref_sky[c], 0.0)
        bm_zero = np.zeros((cube.shape[1], cube.shape[2]), dtype=np.uint8)
        M25, b25, _ = m25s._accum_m25_tile_from_cube(
            cube, bm_zero, 0, 0, all_idx, affines_ch, frame_sky, frame_gain, frame_sig,
            p_init, c, 0, 0, h2, w2, 1.0e8, 0.0, 0.0, 0, 0, 1, 1,
        )
        m25_ba[c] = m25s.solve_m25_tile_cg(M25, b25, p_init, w_med_g[c], mode="biharm-adapt", w4_tile=w4_map, n_cg=n_cg) + np.float32(ref_sky[c])
        m25_bh[c] = m25s.solve_m25_tile_cg(M25, b25, p_init, w_med_g[c], mode="biharm", w4_tile=w4_map, n_cg=n_cg) + np.float32(ref_sky[c])

        # Matrix-free O(N) CG solving the EXACT same Biharmonic-Adapt system with matched exact diagonal (verifies exact equivalence!)
        sol_mf, _ = solve_idrizzle_matrix_free_cg(
            cube, affines_ch, frame_sky, frame_gain, frame_sig, p_init, b25, M25[12], w_med_g[c], w4_map, c, 0, 0, lam2=0.006, n_cg=n_cg
        )
        idrz_ba[c] = sol_mf + np.float32(ref_sky[c])

    out["idrizzle_biharm_adapt"] = np.maximum(idrz_ba, 0.0)
    out["m25_biharm_adapt"] = np.maximum(m25_ba, 0.0)
    out["m25_biharm"] = np.maximum(m25_bh, 0.0)
    return out


# =============================================================================
# 3. MAIN: PARITY + SYNTHETIC REGIMES + 0.3x LSB + O(1) vs O(N) SCALING
# =============================================================================
def main() -> None:
    t0 = time.perf_counter()
    print("=" * 116)
    print("[ADDITION 1: CLASSIC iDRIZZLE (FRUCHTER 2011) BASELINE, M25 PARITY, SYNTHETIC ACCURACY & O(1) vs O(N) SCALING]")
    print("=" * 116, flush=True)

    # 1. Exact M25 stencil vs matrix-free S_box^T W S_box parity proof in float64
    rng = np.random.default_rng(7)
    h1_p, w1_p, nf_p = 64, 64, 32
    h2_p, w2_p = 128, 128
    aff_p = make_random_affines(nf_p, h1_p, w1_p, max_shift_1x=4.0, seed=7)
    gain_p = rng.uniform(0.85, 1.15, (nf_p, 3))
    sig_p = rng.uniform(0.8e-4, 1.5e-4, (nf_p, 3))
    x_test = rng.normal(0.0, 1.0, (h2_p, w2_p))
    y_mf = sbox_normal_fp64_check(x_test, aff_p, gain_p, sig_p, 1, h1_p, w1_p)
    M25_p = build_m25_fp64_check(aff_p, gain_p, sig_p, 1, h1_p, w1_p, h2_p, w2_p)
    y_m25 = apply_m25_fp64_check(M25_p, x_test)
    rel_parity = float(np.linalg.norm(y_m25 - y_mf) / max(np.linalg.norm(y_mf), 1e-30))
    print(f"  [Parity Proof] ||M25*x - S_box^T W S_box x||_2 / ||S_box^T W S_box x||_2 = {rel_parity:.3e}", flush=True)
    assert rel_parity < 1e-14, f"Stencil parity failed: {rel_parity}"

    # 2. Controlled Synthetic Ground-Truth Benchmarks (Undersampled FWHM_1x=1.5 px vs Well-Sampled FWHM_1x=2.8 px)
    size_2x = 512
    size_1x = 256
    nf_syn = 64
    pad = 48
    scene_raw, star_mask, stars = make_synthetic_rgb_scene(size_2x=size_2x, seed=20261227)
    aff_syn = make_random_affines(nf_syn, size_1x, size_1x, max_shift_1x=6.0, max_rot_deg=0.4, seed=101)
    sky_val = 0.0020
    frame_sky = np.full((nf_syn, 3), sky_val, dtype=np.float64)
    ref_sky = np.full(3, sky_val, dtype=np.float64)
    gain_syn = rng.uniform(0.92, 1.08, (nf_syn, 3))
    sig_syn = np.full((nf_syn, 3), 1.6e-4, dtype=np.float64)

    regimes: Dict[str, Any] = {}
    plot_arrays: Dict[str, np.ndarray] = {}
    methods_order = [
        "drizzle_pf050", "drizzle_pf025",
        "idrizzle_k6", "idrizzle_k15", "idrizzle_k36",
        "idrizzle_biharm_adapt", "m25_biharm_adapt", "m25_biharm",
    ]

    for reg_key, fwhm_1x, label in (
        ("undersampled_fwhm1p5", 1.5, "Undersampled (FWHM_1x = 1.5 px, M31-like)"),
        ("wellsampled_fwhm2p8", 2.8, "Well-Sampled (FWHM_1x = 2.8 px, M33-like)"),
    ):
        opt_truth = optical_convolve_rgb(scene_raw, fwhm_1x)
        clean_cube = forward_sbox_bayer_cube(opt_truth, aff_syn, gain_syn, size_1x, size_1x, 0, 0)
        # Add realistic sky pedestal + Poisson-like scaled read noise (dominated by sky noise -> linear Gaussian)
        rng_n = np.random.default_rng(2026 if fwhm_1x < 2.0 else 2027)
        noise = rng_n.normal(0.0, 1.6e-4, clean_cube.shape)
        cube_noisy = (clean_cube + sky_val + noise).astype(np.float32)

        stacks = run_stackers_on_synthetic_cube(cube_noisy, aff_syn, frame_sky, gain_syn, sig_syn, ref_sky, size_2x, size_2x, n_cg=36)
        # Exact parity between matrix-free iDrizzle-Biharm-Adapt and M25 Biharm-Adapt
        d_eq = float(np.linalg.norm(stacks["m25_biharm_adapt"][1, pad:-pad, pad:-pad] - stacks["idrizzle_biharm_adapt"][1, pad:-pad, pad:-pad]))
        d_ref = float(np.linalg.norm(stacks["m25_biharm_adapt"][1, pad:-pad, pad:-pad] - ref_sky[1]))
        cg_parity = d_eq / max(d_ref, 1e-30)

        print(f"\n  [Synthetic Ground Truth: {label}] (N={nf_syn} raw Bayer, M25 vs iDrizzle-CG parity={cg_parity:.2e})")
        hdr = f"  {'Method':22s} | {'RMSE_rel':>8s} {'PSNR':>6s} {'r_HP':>6s} | {'Noise%':>7s} {'fSNR':>6s} | {'FRC50_k':>7s} {'AUC':>6s} | {'Flx%':>6s} {'W50':>5s} {'Rim':>6s}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        ref_rec, _, _ = score_against_truth(stacks["drizzle_pf050"], opt_truth, star_mask, stars, ref_sky, pad)
        reg_res: Dict[str, Any] = {"fwhm_1x_px": fwhm_1x, "m25_vs_idrizzle_cg_rel_diff": round(cg_parity, 7), "methods": {}}
        for mk in methods_order:
            rec, k_bins, frc_c = score_against_truth(
                stacks[mk], opt_truth, star_mask, stars, ref_sky, pad,
                ref_rmse=ref_rec["_raw_rmse"], ref_sky_sig=ref_rec["_raw_sky_sig"],
            )
            clean_rec = {k: v for k, v in rec.items() if not k.startswith("_")}
            reg_res["methods"][mk] = clean_rec
            plot_arrays[f"{reg_key}_k_bins"] = k_bins
            plot_arrays[f"{reg_key}_frc_{mk}"] = frc_c
            print(
                f"  {mk:22s} | {clean_rec['rmse_rel_drz']:8.4f} {clean_rec['psnr_db']:6.2f} {clean_rec['r_hp']:6.4f} | "
                f"{clean_rec['noise_pct_vs_drz']:+7.2f} {clean_rec['fine_snr_true']:6.3f} | "
                f"{clean_rec['truth_frc50_k']:7.2f} {clean_rec['truth_frc_auc']:6.4f} | "
                f"{clean_rec['star_flux_err_p50_pct']:+6.2f} {clean_rec['star_w50_g_px2x']:5.2f} {clean_rec['star_rim_p10_sig']:+6.2f}",
                flush=True,
            )
        regimes[reg_key] = reg_res

    # 3. Synthetic 0.3x sigma LSB Tidal-Stream Conservation (`1'`, `4'`, `16'` equivalent at 2.98"/px2x)
    print("\n  [Synthetic 0.3x sigma Raw-Bayer LSB Tidal-Stream Conservation (FWHM_1x = 1.5 px, N = 64)]")
    opt_truth_u = optical_convolve_rgb(scene_raw, 1.5)
    base_clean = forward_sbox_bayer_cube(opt_truth_u, aff_syn, gain_syn, size_1x, size_1x, 0, 0)
    rng_n = np.random.default_rng(2026)
    base_noisy = (base_clean + sky_val + rng_n.normal(0.0, 1.6e-4, base_clean.shape)).astype(np.float32)
    base_st = run_stackers_on_synthetic_cube(base_noisy, aff_syn, frame_sky, gain_syn, sig_syn, ref_sky, size_2x, size_2x, n_cg=36)
    # Measure exact stack background sigma on Drizzle(0.50)
    L_b0 = m25s._luma(base_st["drizzle_pf050"][:, pad:-pad, pad:-pad])
    sig_stack = m25s._mad_sigma((L_b0 - gaussian_filter(L_b0, 2.0))[~star_mask[pad:-pad, pad:-pad]])
    lsb_res: Dict[str, Any] = {"sig_stack_drz": round(sig_stack, 8), "scales": {}}
    lsb_methods = ("drizzle_pf050", "idrizzle_k15", "m25_biharm_adapt", "m25_biharm")
    print(f"  {'Scale':>7s} | {'Drz05 Flx%':>10s} | {'iDrz15 Flx%':>11s} | {'M25-BA Flx%':>11s} {'WR':>6s} | {'M25-Bi Flx%':>11s} {'WR':>6s}")
    print("  " + "-" * 78)
    for fw_am in (1.0, 4.0, 16.0):
        tmpl = make_stream_2x(size_2x, size_2x, fw_am, amp=0.30 * sig_stack, angle_deg=28.0)
        tmpl_rgb = np.stack([tmpl, tmpl, tmpl], axis=0)
        # Inject identically in physical raw Bayer frames via exact S_box
        inj_delta = forward_sbox_bayer_cube(tmpl_rgb, aff_syn, gain_syn, size_1x, size_1x, 0, 0).astype(np.float32)
        inj_st = run_stackers_on_synthetic_cube(base_noisy + inj_delta, aff_syn, frame_sky, gain_syn, sig_syn, ref_sky, size_2x, size_2x, n_cg=36)
        t_in = tmpl[pad:-pad, pad:-pad]
        m_core = t_in > 0.25 * float(np.max(t_in))
        m_pk = t_in > 0.85 * float(np.max(t_in))
        t_pk = float(np.mean(t_in[m_pk]))
        s_dict: Dict[str, Any] = {}
        for mk in lsb_methods:
            d = m25s._luma(inj_st[mk][:, pad:-pad, pad:-pad]) - m25s._luma(base_st[mk][:, pad:-pad, pad:-pad])
            flx_pct = 100.0 * float(np.sum(d[m_core])) / max(float(np.sum(t_in[m_core])), 1e-18)
            pk_pct = 100.0 * float(np.mean(d[m_pk])) / max(t_pk, 1e-18)
            s_dict[mk] = {"flux_pct": round(flx_pct, 2), "peak_pct": round(pk_pct, 2), "width_ratio": round(flx_pct / max(pk_pct, 1e-6), 4)}
        lsb_res["scales"][f"{int(fw_am)}arcmin"] = s_dict
        print(
            f"  {int(fw_am):5d}'  | {s_dict['drizzle_pf050']['flux_pct']:9.2f}% | "
            f"{s_dict['idrizzle_k15']['flux_pct']:10.2f}% | "
            f"{s_dict['m25_biharm_adapt']['flux_pct']:10.2f}% {s_dict['m25_biharm_adapt']['width_ratio']:6.4f} | "
            f"{s_dict['m25_biharm']['flux_pct']:10.2f}% {s_dict['m25_biharm']['width_ratio']:6.4f}",
            flush=True,
        )

    # 4. O(1)-in-N vs. O(N) Wall-Clock Scaling Benchmark (`N = 20, 50, 100, 200` on a production `1024x1024` 2x tile!)
    print("\n  [Wall-Clock Scaling Benchmark: 1024x1024 2x Output Tile (512x512 1x RGGB + margin), 3-Channel RGB, Same Numba Thread Pool]")
    tile_2x = 1024
    tile_1x = 560  # includes 24 px margin each side so zero out-of-bounds dithers
    y0_s, x0_s = 48, 48
    n_list = [20, 50, 100, 200, 400]
    n_cg_bench = 36
    n_idrz_bench = 20

    # Warm up JIT kernels once on N=4
    w_cube = np.random.default_rng(1).normal(0.002, 1.6e-4, (4, tile_1x, tile_1x)).astype(np.float32)
    w_aff = make_random_affines(4, tile_1x, tile_1x, max_shift_1x=5.0, seed=1)
    w_sky = np.full((4, 3), 0.002, dtype=np.float64)
    w_gain = np.ones((4, 3), dtype=np.float64)
    w_sig = np.full((4, 3), 1.6e-4, dtype=np.float64)
    w_init = np.full((tile_2x, tile_2x), 1e-4, dtype=np.float64)
    w_w4 = np.full((tile_2x, tile_2x), 0.1, dtype=np.float32)
    w_idx = np.arange(4, dtype=np.int32)
    bm_w = np.zeros((w_cube.shape[1], w_cube.shape[2]), dtype=np.uint8)
    _M, _b, _ = m25s._accum_m25_tile_from_cube(w_cube, bm_w, 0, 0, w_idx, w_aff, w_sky, w_gain, w_sig, w_init, 1, y0_s, x0_s, tile_2x, tile_2x, 3.8e5, 4.5, 0.0, 0, 0, 1, 1)
    _ = m25s.solve_m25_tile_cg(_M, _b, w_init, 1.0, mode="biharm-adapt", w4_tile=w_w4, n_cg=3)
    _ = sbox_normal_matvec_fp32(w_init.astype(np.float32), w_cube, w_aff, w_sky, w_gain, w_sig, 1, y0_s, x0_s, False, True)
    _ = sbox_diag_and_rhs_fp64(w_cube, w_aff, w_sky, w_gain, w_sig, 1, tile_2x, tile_2x, y0_s, x0_s)
    _ = drizzle_pixfrac_cube_channel(w_cube, w_aff, w_sky, w_gain, w_sig, 1, tile_2x, tile_2x, y0_s, x0_s, 0.50)

    scaling_rows: List[Dict[str, Any]] = []
    hdr_s = f"  {'N':>4s} | {'Drz_RGB':>7s} | {'M25_bld':>7s} {'M25_it':>8s} {'M25_tot':>7s} | {'iDrz_it':>8s} {'iDrz20':>7s} {'iDrzCG36':>8s} | {'IterX':>6s} {'TotX(20)':>8s} {'TotX(36)':>8s}"
    print(hdr_s)
    print("  " + "-" * (len(hdr_s) - 2))
    for nf_b in n_list:
        rng_b = np.random.default_rng(100 + nf_b)
        b_cube = rng_b.normal(0.002, 1.6e-4, (nf_b, tile_1x, tile_1x)).astype(np.float32)
        b_aff = make_random_affines(nf_b, tile_1x, tile_1x, max_shift_1x=5.0, seed=100 + nf_b)
        b_sky = np.full((nf_b, 3), 0.002, dtype=np.float64)
        b_gain = np.ones((nf_b, 3), dtype=np.float64)
        b_sig = np.full((nf_b, 3), 1.6e-4, dtype=np.float64)
        b_idx = np.arange(nf_b, dtype=np.int32)
        p_init = np.full((tile_2x, tile_2x), 1e-4, dtype=np.float64)
        p_init_32 = p_init.astype(np.float32)
        w4_b = np.full((tile_2x, tile_2x), 0.12, dtype=np.float32)
        w_med_b = float(nf_b) * 0.25 * 0.5 / (1.6e-4 ** 2)

        # Measure Drizzle (3 ch)
        td0 = time.perf_counter()
        for c in range(3):
            _ = drizzle_pixfrac_cube_channel(b_cube, b_aff, b_sky, b_gain, b_sig, c, tile_2x, tile_2x, y0_s, x0_s, 0.50)
        t_drz = time.perf_counter() - td0

        # Measure M25 build (3 ch) & CG solve (3 ch, n_cg=36 — strictly O(1) in N!)
        t_m25_build = 0.0
        t_m25_solve = 0.0
        for c in range(3):
            bm_b = np.zeros((b_cube.shape[1], b_cube.shape[2]), dtype=np.uint8)
            tb0 = time.perf_counter()
            M_c, b_c, _ = m25s._accum_m25_tile_from_cube(
                b_cube, bm_b, 0, 0, b_idx, b_aff, b_sky, b_gain, b_sig,
                p_init, c, y0_s, x0_s, tile_2x, tile_2x, 3.8e5, 4.5, 0.0, 0, 0, 1, 1,
            )
            t_m25_build += time.perf_counter() - tb0
            ts0 = time.perf_counter()
            _ = m25s.solve_m25_tile_cg(M_c, b_c, p_init, w_med_b, mode="biharm-adapt", w4_tile=w4_b, n_cg=n_cg_bench)
            t_m25_solve += time.perf_counter() - ts0
        t_m25_iter_rgb = t_m25_solve / n_cg_bench
        t_m25_total = t_m25_build + t_m25_solve

        # Measure iDrizzle diagonal init (3 ch) + 1 scatter-gather iter (3 ch, averaged over 4 iters for accuracy)
        t_idrz_init = 0.0
        t_idrz_iter_rgb = 0.0
        t_idrz_cg_iter_rgb = 0.0
        l2_s = np.float32(0.006 * w_med_b)
        w4_s = w4_b * np.float32(w_med_b)
        for c in range(3):
            ti0 = time.perf_counter()
            _, _ = sbox_diag_and_rhs_fp64(b_cube, b_aff, b_sky, b_gain, b_sig, c, tile_2x, tile_2x, y0_s, x0_s)
            t_idrz_init += time.perf_counter() - ti0
            tn0 = time.perf_counter()
            for _ in range(4):
                _ = sbox_normal_matvec_fp32(p_init_32, b_cube, b_aff, b_sky, b_gain, b_sig, c, y0_s, x0_s, False, True)
            t_idrz_iter_rgb += (time.perf_counter() - tn0) / 4.0
            tc0 = time.perf_counter()
            for _ in range(4):
                lv = m25s._lap_neumann_fp32(p_init_32)
                _ = (
                    sbox_normal_matvec_fp32(p_init_32, b_cube, b_aff, b_sky, b_gain, b_sig, c, y0_s, x0_s, False, False)
                    + l2_s * lv
                    + m25s._lap_neumann_fp32(w4_s * lv)
                )
            t_idrz_cg_iter_rgb += (time.perf_counter() - tc0) / 4.0
        t_idrz_tot20 = t_idrz_init + n_idrz_bench * t_idrz_iter_rgb
        t_idrz_cg36 = t_idrz_init + n_cg_bench * t_idrz_cg_iter_rgb

        row = {
            "n_frames": nf_b,
            "t_drizzle_rgb_s": round(t_drz, 3),
            "t_m25_build_rgb_s": round(t_m25_build, 3),
            "t_m25_solve36_rgb_s": round(t_m25_solve, 3),
            "t_m25_per_iter_rgb_ms": round(t_m25_iter_rgb * 1000.0, 2),
            "t_m25_total_rgb_s": round(t_m25_total, 3),
            "t_idrizzle_init_rgb_s": round(t_idrz_init, 3),
            "t_idrizzle_per_iter_rgb_ms": round(t_idrz_iter_rgb * 1000.0, 2),
            "t_idrizzle_cg_per_iter_rgb_ms": round(t_idrz_cg_iter_rgb * 1000.0, 2),
            "t_idrizzle_k20_total_rgb_s": round(t_idrz_tot20, 3),
            "t_idrizzle_cg36_total_rgb_s": round(t_idrz_cg36, 3),
            "iter_speedup_x": round(t_idrz_cg_iter_rgb / max(t_m25_iter_rgb, 1e-9), 2),
            "total_speedup_k20_x": round(t_idrz_tot20 / max(t_m25_total, 1e-9), 2),
            "total_speedup_cg36_x": round(t_idrz_cg36 / max(t_m25_total, 1e-9), 2),
            "est_36mp_49tiles_m25_min": round(49.0 * t_m25_total / 60.0, 2),
            "est_36mp_49tiles_idrz20_min": round(49.0 * t_idrz_tot20 / 60.0, 2),
            "est_36mp_49tiles_idrz_cg36_min": round(49.0 * t_idrz_cg36 / 60.0, 2),
        }
        scaling_rows.append(row)
        print(
            f"  {nf_b:4d} | {t_drz:6.2f}s | {t_m25_build:6.2f}s {t_m25_iter_rgb*1000:6.1f}ms {t_m25_total:6.2f}s | "
            f"{t_idrz_iter_rgb*1000:6.1f}ms {t_idrz_tot20:6.2f}s {t_idrz_cg36:7.2f}s | "
            f"{row['iter_speedup_x']:5.1f}x {row['total_speedup_k20_x']:7.2f}x {row['total_speedup_cg36_x']:7.2f}x",
            flush=True,
        )

    out_json = OUT_DIR / "idrizzle_synthetic_scaling_metrics.json"
    out_npz = OUT_DIR / "idrizzle_scaling_plot_arrays.npz"
    out_json.write_text(
        json.dumps(
            {
                "benchmark": "Addition 1: Classic iDrizzle (Fruchter 2011) Baseline, M25 Parity, Synthetic Accuracy & O(1) vs O(N) Scaling",
                "date": time.strftime("%Y-%m-%d"),
                "numba_threads": int(nb.get_num_threads()),
                "stencil_parity_fp64_rel_l2": rel_parity,
                "synthetic_regimes": regimes,
                "lsb_0p3sig_streams_fwhm1p5": lsb_res,
                "scaling_1024x1024_tile_rgb": scaling_rows,
                "elapsed_s": round(time.perf_counter() - t0, 1),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    np.savez_compressed(
        out_npz,
        n_frames=np.array([r["n_frames"] for r in scaling_rows]),
        t_m25_iter_ms=np.array([r["t_m25_per_iter_rgb_ms"] for r in scaling_rows]),
        t_idrz_iter_ms=np.array([r["t_idrizzle_per_iter_rgb_ms"] for r in scaling_rows]),
        t_idrz_cg_iter_ms=np.array([r["t_idrizzle_cg_per_iter_rgb_ms"] for r in scaling_rows]),
        t_m25_total_s=np.array([r["t_m25_total_rgb_s"] for r in scaling_rows]),
        t_idrz20_total_s=np.array([r["t_idrizzle_k20_total_rgb_s"] for r in scaling_rows]),
        t_idrz_cg36_total_s=np.array([r["t_idrizzle_cg36_total_rgb_s"] for r in scaling_rows]),
        **plot_arrays,
    )
    print(f"\nSaved Addition 1 -> {out_json} and {out_npz} ({time.perf_counter()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

