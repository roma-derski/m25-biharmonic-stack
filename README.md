# m25-biharmonic-stack

`m25-biharmonic-stack` implements **$O(1)$-in-$N$ Raw-CFA Pixel-Box Biharmonic Stacking via Static 25-Tap Stencil Folding** for dithered color-filter-array (CFA) astronomical exposures. It accompanies the *Research Notes of the AAS* (*RNAAS*) manuscript in [`paper/ms_rnaas.tex`](paper/ms_rnaas.tex).

## Overview

Dithered CFA image stacking typically uses heuristic Drizzle splatting (`pixfrac`), which leaves the finite photosite footprint uninverted, or iterative multi-frame solvers whose per-iteration cost and memory scale as $O(N)$ across $N$ exposures. `m25-biharmonic-stack` decouples exact $2\times2$ pixel-box inversion from optical PSF deconvolution:

- **Static 25-tap normal-equation folding (`M25`):** Each native CFA photosite integrates a separable $3\times3$ footprint on a $2\times$ grid, so $\mathbf{M}_{25} = \mathbf{S}_{\rm box}^{\mathsf{T}}\mathbf{W}\mathbf{S}_{\rm box}$ folds into a static symmetric $5\times5$ per-pixel stencil in one row-partitioned streaming pass (`2.46e-16` `float64` parity), cutting conjugate-gradient (CG) steps to $O(1)$ in $N$ (`10.4×–20.4×` faster per iteration at `N = 200–400` and `1.29×–1.70×` faster end-to-end than zero-copy matrix-free `iDrizzle-CG` across `N = 20–400`).
- **Flux-conserving biharmonic regularization:** Solves $(\mathbf{M}_{25} + \lambda_2 w_{\rm med}\mathbf{L} + w_{\rm med}\mathbf{L}\mathbf{W}_4(\mathbf{x})\mathbf{L})\hat{x}_c = \mathbf{b}_{25}$ with the symmetric Neumann discrete Laplacian ($\mathbf{L}\mathbf{1}=\mathbf{0}$), preserving DC photometry, $0.3\sigma$ low-surface-brightness streams (`99.8%–100.0%`), and intact optical PSFs for downstream deconvolvers.
- **Automatic sampling-regime selection (`--mode auto`):** Uses spatially weighted `biharm-adapt` for near-Nyquist stacks ($\mathrm{FWHM}_{1\times} \le 2.3\,$px) and uniform biharmonic $\mathbf{L}^2$ (`biharm`) for well-sampled stacks ($> 2.3\,$px).
- **Zero-seam 36 MP streaming:** Streams row strips (`< 1.8` GB RAM) with global $(\sigma_{\rm bg}, w_{\rm med}, \mathbf{W}_4)$ normalization and `32 px` hard-discard tile margins (`0.013σ` median seam error, `1.026` gradient ratio, `0` negative pixels, `4.8 min` for 36 Mpix).

## Installation

Install the core package:

```bash
pip install -e .
```

Install optional plotting and test dependencies:

```bash
pip install -e ".[dev]"
```

## Quick start

### Python API

```python
from pathlib import Path
from m25_biharmonic_stack import m25_stack_from_files, parse_siril_seq

ids, H_list, file_map = parse_siril_seq(Path("r_pp_light_.seq"))
frame_paths = [file_map[fid] for fid in ids]

stack_rgb, info, header = m25_stack_from_files(
    frame_paths,
    H_list,
    mode="auto",
    bayer_pattern="RGGB",
)
```

### Command-line interface

Stack a calibrated Siril `.seq` registration sequence directly to a 32-bit float RGB FITS file:

```bash
m25-stack --seq r_pp_light_.seq -o m25_stack.fits --mode auto --bayer RGGB --json m25_info.json
```

## Reproducing the manuscript benchmarks and figure

The repository includes unit tests, the archived scaling, synthetic, and real-sky benchmark outputs, the figure builder, and the *RNAAS* manuscript bundle:

1. Run the unit tests:
   ```bash
   pytest -v
   ```
2. Rebuild Figure 1 (`paper/fig1_m25_stack.pdf` and `paper/fig1_m25_stack.png`) from the archived benchmark results in `benchmarks/results/`:
   ```bash
   python benchmarks/build_rnaas_figure.py
   ```
3. Audit *RNAAS* word-count and visual-element compliance:
   ```bash
   python paper/check_rnaas_wordcount.py
   ```

| Benchmark | `M25` result | Reference comparison |
| --- | --- | --- |
| Stencil parity (`float64`) | `2.46e-16` rel. $L_2$ vs. $\mathbf{S}_{\rm box}^{\mathsf{T}}\mathbf{W}\mathbf{S}_{\rm box}x$ | Exact normal-equation equivalence |
| Per-iteration and end-to-end scaling (`1024×1024` RGB, `N = 20–400`) | `14.0–23.6 ms/iter` ($O(1)$ in $N$); `1.49–8.45 s` total | `10.4×–20.4×` faster/iter (`N = 200–400`), `1.29×–1.70×` faster end-to-end across all `N` vs. zero-copy `iDrizzle-CG`; `0.50 s` (`21.7×`) re-solves |
| Synthetic undersampled (`FWHM_1x = 1.5 px`, `N = 64`) | `0.532×` Drizzle RMSE (`+5.49 dB`), `-24.3%` sky noise | `iDrizzle` (`K = 6..36`) inflates noise `+23%–+123%` |
| Synthetic well-sampled (`FWHM_1x = 2.8 px`, `N = 64`) | Uniform `L^2`: `-29.0%` noise, Truth-`FRC_0.50` `k = 105.5` | `iDrizzle` worsens RMSE `1.03×–1.81×` (`+73%–+229%` noise) |
| `0.3σ` LSB tidal streams (`1′/4′/16′`) | `99.97% / 99.94% / 99.96%` (synthetic); `99.78%–99.93%` (real M31) | Width ratio `1.000` |
| Real M31 (`96/96`) raw and matched-PSF Lauer RL | Raw: `CPS_6" = 1.28×`, `-24.0%` noise (`dSNRg 1.30`); matched Lauer: `dSNRg 1.95` (`biharm-adapt`, `-44.2%` noise, `FRC_0.50 = 10.50″`) | `iDrizzle` raw `+135%/+205%` noise (`dSNRg 0.45/0.35`); matched Lauer Drizzle `1.85` and `iDrizzle` `1.30` |
| Real M31 (`96/96`) + `BXT ML5` (`0.50`) | `CPS_8"/6" = 1.33/2.31×`, `-22.8%` noise, `dSNRg 1.69`, `W50 = 3.71″` | Beats Drizzle `BXT (0.50–0.85)` Pareto frontier |
| Real M33 (`53/53`, `2.7 px`) + matched Lauer / `BXT` | Uniform `L^2` leads: `dSNRg 4.61` (matched Lauer, `-77.8%` noise, `+0.21%` flux) and `1.88` (`BXT`) | Drizzle `4.60` / `1.42`, `iDrizzle` `3.86`; `NGC 604` `99.6%–100.1%` |
| Live 36 MP tiled seam (`192` frames) | `0.013σ` median seam error, `1.026` grad ratio, `0` neg px | `5.91 s/tile` (`4.8 min` for 36 MP, `< 1.8 GB` RAM) |

## Archiving a release on GitHub and Zenodo

To mint a permanent Zenodo DOI before *RNAAS* submission:

1. Create the public GitHub repository `https://github.com/roma-derski/m25-biharmonic-stack` and push this folder (`git push -u origin main`).
2. Sign in to [Zenodo](https://zenodo.org) with GitHub, select **Sync now** under GitHub settings, and toggle `roma-derski/m25-biharmonic-stack` **ON**.
3. Publish GitHub release `v0.1.0` (tag `v0.1.0`). Zenodo reads [`CITATION.cff`](CITATION.cff) and [`LICENSE`](LICENSE) natively and mints a permanent DOI.
4. Add the minted Zenodo DOI to [`CITATION.cff`](CITATION.cff) and [`paper/ms_rnaas.tex`](paper/ms_rnaas.tex).

## License

This project is released under the [MIT License](LICENSE).
