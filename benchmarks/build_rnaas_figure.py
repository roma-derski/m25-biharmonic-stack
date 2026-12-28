"""Build the single publication-grade 2x2 multi-panel figure (`fig1_m25_stack.pdf` and `.png`)
from archived benchmark results in `benchmarks/results/`.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

REPO_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_DIR / "benchmarks" / "results"
PAPER_DIR = REPO_DIR / "paper"


def configure_aas_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
            "mathtext.fontset": "stix",
            "font.size": 8.0,
            "axes.labelsize": 8.2,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 7.4,
            "legend.fontsize": 6.4,
            "axes.linewidth": 0.75,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def main() -> None:
    configure_aas_style()
    add1 = json.loads((RESULTS_DIR / "idrizzle_synthetic_scaling_metrics.json").read_text(encoding="utf-8"))
    add2 = json.loads((RESULTS_DIR / "real_sky_open_deconv_metrics.json").read_text(encoding="utf-8"))
    s_arr = np.load(RESULTS_DIR / "idrizzle_scaling_plot_arrays.npz")
    r_arr = np.load(RESULTS_DIR / "real_sky_open_deconv_plot_arrays.npz")
    idea_b = json.loads((RESULTS_DIR / "idea_b_m25_solutions_metrics.json").read_text(encoding="utf-8"))["metrics"]
    cli_v = json.loads((RESULTS_DIR / "m25_stack_cli_verification.json").read_text(encoding="utf-8"))

    # Colorblind-safe Okabe-Ito publication palette
    C_M25A = "#009E73"   # M25 Biharm-Adapt (emerald)
    C_M25B = "#0072B2"   # M25 Uniform Biharm L^2 (blue)
    C_IDRZ = "#D55E00"   # Classic iDrizzle (vermilion)
    C_ICG  = "#CC79A7"   # Matrix-free iDrizzle-CG (magenta)
    C_DRZ  = "#555555"   # Drizzle pf=0.50 (charcoal)
    C_D25  = "#E69F00"   # Drizzle pf=0.25 (amber)

    fig, axes = plt.subplots(2, 2, figsize=(7.9, 6.35), dpi=300)
    plt.subplots_adjust(left=0.085, right=0.985, bottom=0.08, top=0.93, wspace=0.35, hspace=0.41)

    # =========================================================================
    # PANEL (a): O(1)-in-N vs. O(N) Per-Iteration Scaling + Single-Shot Inset
    # =========================================================================
    ax = axes[0, 0]
    ns = s_arr["n_frames"]
    t_m25_it = s_arr["t_m25_iter_ms"]
    t_idrz_it = s_arr["t_idrz_iter_ms"]
    t_icg_it = s_arr["t_idrz_cg_iter_ms"]

    ax.plot(ns, t_icg_it, "-^", color=C_ICG, lw=1.55, ms=4.3, label=r"Matrix-free $i$Drizzle-CG [$O(N)$]")
    ax.plot(ns, t_idrz_it, "--s", color=C_IDRZ, lw=1.4, ms=3.9, label=r"Classic $i$Drizzle Landweber [$O(N)$]")
    ax.plot(ns, t_m25_it, "-o", color=C_M25A, lw=1.85, ms=4.6, label=r"Folded $M_{25}$ CG [$O(1)$ in $N$]")

    sp200 = add1["scaling_1024x1024_tile_rgb"][3]["iter_speedup_x"]
    sp400 = add1["scaling_1024x1024_tile_rgb"][4]["iter_speedup_x"]
    res_sp = add1["scaling_1024x1024_tile_rgb"][4]["t_idrizzle_cg36_total_rgb_s"] / add1["scaling_1024x1024_tile_rgb"][4]["t_m25_solve36_rgb_s"]
    ax.annotate(
        f"{sp200:.1f}×/iter",
        xy=(200, t_m25_it[3]),
        xytext=(106, 39),
        fontsize=6.2,
        color=C_M25A,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_M25A, lw=0.8),
    )
    ax.annotate(
        f"{sp400:.1f}× ({t_m25_it[4]:.1f} vs {t_icg_it[4]:.0f} ms)",
        xy=(400, t_m25_it[4]),
        xytext=(218, 22),
        fontsize=5.95,
        color=C_M25A,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_M25A, lw=0.8),
    )

    ax.set_xlim(0, 425)
    ax.set_ylim(0, 365)
    ax.set_xlabel(r"Raw Bayer Frame Count $N$ ($1024\times1024$ RGB Tile)")
    ax.set_ylabel("Solver Time per Iteration (ms)")
    ax.grid(True, alpha=0.22, lw=0.5)
    ax.set_title(r"(a) $O(1)$ vs. $O(N)$ Iteration Scaling ($2.5\times10^{-16}$ Parity)", fontweight="bold", pad=6)
    ax.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.1, borderpad=0.28)

    ax_in = inset_axes(
        ax,
        width="100%",
        height="100%",
        bbox_to_anchor=(0.605, 0.165, 0.375, 0.255),
        bbox_transform=ax.transAxes,
        borderpad=0.0,
    )
    ax_in.plot(ns, s_arr["t_idrz_cg36_total_s"], "-^", color=C_ICG, lw=1.15, ms=2.6)
    ax_in.plot(ns, s_arr["t_m25_total_s"], "-o", color=C_M25A, lw=1.25, ms=2.6)
    ax_in.set_xlabel(r"$N$", fontsize=5.8, labelpad=0.5)
    ax_in.set_ylabel("Total (s)", fontsize=5.8, labelpad=1.0)
    ax_in.tick_params(labelsize=5.4, length=2, pad=1.5)
    ax_in.set_xlim(0, 425)
    ax_in.set_ylim(0.5, 13.0)
    ax_in.set_xticks([0, 200, 400])
    ax_in.set_yticks([2, 6, 10])
    ax_in.grid(True, alpha=0.2, lw=0.4)
    ax_in.text(14, 10.6, r"Total ($M_{25}$ faster)", fontsize=5.15, color="#222222", fontweight="bold")
    ax_in.text(175, 1.3, f"Re-solve:\n0.50 s ({res_sp:.0f}×)", fontsize=5.1, color=C_M25A, fontweight="bold")

    # =========================================================================
    # PANEL (b): Synthetic Ground Truth — Delta-PSNR vs. Sky Noise (1.5 vs 2.8 px)
    # =========================================================================
    ax = axes[0, 1]
    u_m = add1["synthetic_regimes"]["undersampled_fwhm1p5"]["methods"]
    w_m = add1["synthetic_regimes"]["wellsampled_fwhm2p8"]["methods"]

    ymin_b, ymax_b = -6.6, 8.2
    ax.axvspan(-54, 0, ymin=(0.0 - ymin_b) / (ymax_b - ymin_b), ymax=1.0, color="#009E73", alpha=0.06)
    ax.axvline(0.0, color="#888888", ls=":", lw=0.8)
    ax.axhline(0.0, color="#888888", ls=":", lw=0.8)

    def _d_psnr(d: dict, k: str) -> float:
        return d[k]["psnr_db"] - d["drizzle_pf050"]["psnr_db"]

    u_ix = [u_m[k]["noise_pct_vs_drz"] for k in ("idrizzle_k6", "idrizzle_k15", "idrizzle_k36")]
    u_iy = [_d_psnr(u_m, k) for k in ("idrizzle_k6", "idrizzle_k15", "idrizzle_k36")]
    w_ix = [w_m[k]["noise_pct_vs_drz"] for k in ("idrizzle_k6", "idrizzle_k15", "idrizzle_k36")]
    w_iy = [_d_psnr(w_m, k) for k in ("idrizzle_k6", "idrizzle_k15", "idrizzle_k36")]

    ax.plot(u_ix, u_iy, "-s", color=C_IDRZ, lw=1.35, ms=4.4, label=r"$i$Drizzle $K$=6,15,36 (1.5 px)")
    ax.plot(w_ix, w_iy, "--s", color=C_IDRZ, lw=1.15, ms=4.2, mfc="white", label=r"$i$Drizzle $K$=6,15,36 (2.8 px)")

    ax.scatter([0], [0], marker="P", s=40, color=C_DRZ, zorder=5, label=r"Drizzle ($p=0.50$, origin)")
    ax.scatter([u_m["drizzle_pf025"]["noise_pct_vs_drz"]], [_d_psnr(u_m, "drizzle_pf025")], marker="^", s=34, color=C_D25, zorder=5, label=r"Drizzle ($p=0.25$)")
    ax.scatter([w_m["drizzle_pf025"]["noise_pct_vs_drz"]], [_d_psnr(w_m, "drizzle_pf025")], marker="^", s=34, facecolors="white", edgecolors=C_D25, lw=1.1, zorder=5)

    ax.scatter([u_m["m25_biharm_adapt"]["noise_pct_vs_drz"]], [_d_psnr(u_m, "m25_biharm_adapt")], marker="o", s=52, color=C_M25A, edgecolors="#111111", lw=0.6, zorder=6, label=r"$M_{25}$ Biharm-Adapt (1.5/2.8)")
    ax.scatter([w_m["m25_biharm_adapt"]["noise_pct_vs_drz"]], [_d_psnr(w_m, "m25_biharm_adapt")], marker="o", s=52, facecolors="white", edgecolors=C_M25A, lw=1.4, zorder=6)
    ax.scatter([u_m["m25_biharm"]["noise_pct_vs_drz"]], [_d_psnr(u_m, "m25_biharm")], marker="D", s=44, color=C_M25B, edgecolors="#111111", lw=0.6, zorder=6, label=r"$M_{25}$ Uniform $L^2$ (1.5/2.8)")
    ax.scatter([w_m["m25_biharm"]["noise_pct_vs_drz"]], [_d_psnr(w_m, "m25_biharm")], marker="D", s=44, facecolors="white", edgecolors=C_M25B, lw=1.4, zorder=6)

    ax.text(-50, 6.45, "Quieter &\nhigher PSNR", fontsize=6.1, color=C_M25A, fontweight="bold")
    ax.annotate("K=6", xy=(u_ix[0], u_iy[0]), xytext=(u_ix[0] + 10, u_iy[0] + 0.55), fontsize=5.9, color=C_IDRZ)
    ax.annotate("K=36", xy=(u_ix[2], u_iy[2]), xytext=(u_ix[2] - 8, u_iy[2] - 1.15), fontsize=5.9, color=C_IDRZ)
    ax.annotate("K=36 (2.8 px)", xy=(w_ix[2], w_iy[2]), xytext=(142, -5.85), fontsize=5.9, color=C_IDRZ)
    ax.text(-51, 5.18, "1.5", fontsize=5.6, color=C_M25A, fontweight="bold")
    ax.text(-51, 4.10, "2.8", fontsize=5.6, color=C_M25A)

    lsb = add1["lsb_0p3sig_streams_fwhm1p5"]["scales"]
    ax.text(
        -50, -5.85,
        f"0.3σ LSB Streams (1′/4′/16′):\nM25-BA: {lsb['1arcmin']['m25_biharm_adapt']['flux_pct']:.2f}/"
        f"{lsb['4arcmin']['m25_biharm_adapt']['flux_pct']:.2f}/"
        f"{lsb['16arcmin']['m25_biharm_adapt']['flux_pct']:.2f}%\n"
        f"Width ratio: 1.000",
        fontsize=5.55,
        linespacing=1.25,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.94),
    )

    ax.set_xlim(-54, 252)
    ax.set_ylim(ymin_b, ymax_b)
    ax.set_xlabel("Residual Sky Noise Change vs. Drizzle 0.50 (%)")
    ax.set_ylabel(r"Diffuse $\Delta$PSNR vs. Drizzle 0.50 (dB)")
    ax.grid(True, alpha=0.22, lw=0.5)
    ax.set_title("(b) Synthetic Truth (Filled: 1.5 px, Open: 2.8 px)", fontweight="bold", pad=6)
    leg_b_handles = [
        Line2D([0], [0], color=C_IDRZ, lw=1.35, marker="s", ms=3.7, label=r"$i$Drizzle $K$=6,15,36 (1.5 px)"),
        Line2D([0], [0], color=C_IDRZ, lw=1.15, ls="--", marker="s", ms=3.7, mfc="white", label=r"$i$Drizzle $K$=6,15,36 (2.8 px)"),
        Line2D([0], [0], color="none", marker="P", ms=4.4, mfc=C_DRZ, mec=C_DRZ, label=r"Drizzle ($p=0.50$, origin)"),
        Line2D([0], [0], color="none", marker="^", ms=4.2, mfc=C_D25, mec=C_D25, label=r"Drizzle ($p=0.25$)"),
        Line2D([0], [0], color="none", marker="o", ms=4.5, mfc=C_M25A, mec="#111111", mew=0.6, label=r"$M_{25}$ Biharm-Adapt (1.5/2.8)"),
        Line2D([0], [0], color="none", marker="D", ms=4.0, mfc=C_M25B, mec="#111111", mew=0.6, label=r"$M_{25}$ Uniform $L^2$ (1.5/2.8)"),
    ]
    ax.legend(
        handles=leg_b_handles,
        loc="upper right",
        frameon=True,
        framealpha=0.94,
        edgecolor="#CCCCCC",
        fontsize=5.35,
        borderpad=0.34,
        labelspacing=0.40,
        handletextpad=0.45,
    )

    # =========================================================================
    # PANEL (c): 100% Open Real-Sky Validation — M31 (96/96) Raw FRC + Lauer RL
    # =========================================================================
    ax = axes[1, 0]
    feat_as = r_arr["m31_feat_as"]
    inv_as = 1.0 / feat_as
    mp = (feat_as >= 4.2) & (feat_as <= 35.0)

    ax.plot(inv_as[mp], r_arr["m31_raw_frc_m25_biharm_adapt"][mp], "-", color=C_M25A, lw=1.8, label=r"$M_{25}$ Biharm-Adapt (Raw)")
    ax.plot(inv_as[mp], r_arr["m31_raw_frc_m25_biharm"][mp], "-", color=C_M25B, lw=1.4, label=r"$M_{25}$ Uniform $L^2$ (Raw)")
    ax.plot(inv_as[mp], r_arr["m31_raw_frc_drizzle_pf050"][mp], ":", color=C_DRZ, lw=1.35, label="Drizzle 0.50 (Raw)")
    ax.plot(inv_as[mp], r_arr["m31_raw_frc_drizzle_pf025"][mp], "-.", color=C_D25, lw=1.2, label="Drizzle 0.25 (Raw)")
    ax.plot(inv_as[mp], r_arr["m31_raw_frc_idrizzle_k10"][mp], "--", color=C_IDRZ, lw=1.3, label=r"$i$Drizzle $K$=10 (+135% N)")
    ax.axhline(0.50, color="#888888", ls=":", lw=0.75)
    ax.axhline(0.143, color="#AAAAAA", ls=":", lw=0.7)

    m31_r = add2["m31_96x96"]["raw"]
    m31_l = add2["m31_96x96"]["lauer_rl"]
    m33_l = add2["m33_53x53_patch4"]["lauer_rl"]
    open_box = (
        f"Open dSNRg (M25 vs Drz / iDrz):\n"
        f"• M31 Raw: {m31_r['m25_biharm_adapt']['dSNRg']:.2f}/{m31_r['m25_biharm']['dSNRg']:.2f} "
        f"(1.00 / {m31_r['idrizzle_k10']['dSNRg']:.2f})\n"
        f"• M31+Lauer*: {m31_l['m25_biharm_adapt']['dSNRg']:.2f} "
        f"({m31_l['drizzle_pf050']['dSNRg']:.2f} / {m31_l['idrizzle_k10']['dSNRg']:.2f})\n"
        f"• M33+Lauer*: {m33_l['m25_biharm']['dSNRg']:.2f} "
        f"({m33_l['drizzle_pf050']['dSNRg']:.2f} / {m33_l['idrizzle_k10']['dSNRg']:.2f})"
    )
    ax.text(
        0.032, 0.035, open_box, fontsize=5.25, linespacing=1.30,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.95),
    )

    ax.set_xlim(0.028, 0.235)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"Inverse Angular Feature Scale ($\mathrm{arcsec}^{-1}$)")
    ax.set_ylabel("Split-Half Diffuse FRC (M31 96/96 Raw)")
    ax.grid(True, alpha=0.22, lw=0.5)
    ax.set_title("(c) Open Real-Sky Validation (Raw & *Matched Lauer)", fontweight="bold", pad=16)
    ax.legend(loc="upper right", frameon=True, framealpha=0.93, edgecolor="#CCCCCC", fontsize=5.85)

    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    tick_as = [25, 12, 8, 6, 5]
    ax_top.set_xticks([1.0 / s for s in tick_as])
    ax_top.set_xticklabels([f'{s}"' for s in tick_as], fontsize=6.7)
    ax_top.tick_params(direction="in", pad=1.5)

    # =========================================================================
    # PANEL (d): Real-Sky Pareto Frontier (M31 + BXT) & M33 Regime Boundary
    # =========================================================================
    ax = axes[1, 1]
    bxt_m31 = add2["archived_bxt_ml5_and_guardrails"]["m31_bxt_ml5"]
    bxt_m33 = add2["archived_bxt_ml5_and_guardrails"]["m33_bxt_ml5"]

    ymin_d, ymax_d = 0.72, 2.74
    ax.axvspan(-35, 0, ymin=(1.0 - ymin_d) / (ymax_d - ymin_d), ymax=1.0, color="#009E73", alpha=0.06)
    ax.axvline(0.0, color="#888888", ls=":", lw=0.8)
    ax.axhline(1.0, color="#888888", ls=":", lw=0.8)

    drz_curve = [
        ("g50", bxt_m31["drizzle_bxt_g50"]),
        ("s70", idea_b["drizzle_bxt_s70"]),
        ("s85", bxt_m31["drizzle_bxt_s85"]),
    ]
    dx_c = [d["dNoisePct"] for _, d in drz_curve]
    dy_c = [d["CPS_6as"] for _, d in drz_curve]
    ax.plot(dx_c, dy_c, "--o", color=C_DRZ, lw=1.45, ms=4.3, label=r"Drizzle 0.50 $\to$ BXT (0.50–0.85)")

    d25 = bxt_m31["drizzle_pf025_bxt_g50"]
    ax.scatter([d25["dNoisePct"]], [d25["CPS_6as"]], marker="^", s=44, color=C_D25, zorder=5, label=r"Drizzle 0.25 $\to$ BXT (0.50)")

    ax.scatter([0.0], [1.0], marker="P", s=42, color=C_DRZ, zorder=5, label="Drizzle 0.50 Raw (ref)")
    ax.scatter([m31_r["m25_biharm_adapt"]["dNoisePct"]], [m31_r["m25_biharm_adapt"]["CPS_6as"]], marker="o", s=38, facecolors="white", edgecolors=C_M25A, lw=1.4, zorder=5, label=r"$M_{25}$ Biharm-Adapt Raw")

    mba = bxt_m31["m25_biharm_adapt_bxt_g50"]
    mbi = bxt_m31["m25_biharm_hi_bxt_g50"]
    ax.scatter([mba["dNoisePct"]], [mba["CPS_6as"]], marker="*", s=115, color=C_M25A, edgecolors="#111111", lw=0.6, zorder=7, label=r"$M_{25}$ Biharm-Adapt $\to$ BXT")
    ax.scatter([mbi["dNoisePct"]], [mbi["CPS_6as"]], marker="D", s=48, color=C_M25B, edgecolors="#111111", lw=0.6, zorder=6, label=r"$M_{25}$ Uniform $L^2 \to$ BXT")

    ax.annotate(
        f"Breaks frontier: CPS6={mba['CPS_6as']:.2f}×, {mba['dNoisePct']:+.1f}% N\nW50={mba['star_w50_g_arcsec']:.2f}\", dSNRg={mba['dSNRg']:.2f}",
        xy=(mba["dNoisePct"], mba["CPS_6as"]),
        xytext=(-13, 2.43),
        fontsize=5.65,
        color=C_M25A,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_M25A, lw=0.85),
    )
    ax.annotate("BXT 0.85", xy=(dx_c[2], dy_c[2]), xytext=(dx_c[2] + 3.2, dy_c[2] - 0.04), fontsize=5.8, color=C_DRZ)
    ax.annotate("0.50", xy=(dx_c[0], dy_c[0]), xytext=(dx_c[0] + 3.2, dy_c[0] - 0.04), fontsize=5.8, color=C_DRZ)

    m33_box = (
        f"M33 (2.7 px) & Guardrails:\n"
        f"• $L^2$ dSNRg {bxt_m33['m25_biharm_hi_bxt_g50']['dSNRg']:.2f} (Drz {bxt_m33['drz_bxt_g50']['dSNRg']:.2f})\n"
        f"• NGC 604 SXT: 99.6–100.1%\n"
        f"• +Seam: {cli_v['seam_med_sigma']:.3f}σ, grad {cli_v['seam_grad_ratio']:.3f}"
    )
    ax.text(
        -34.2, 0.755, m33_box, fontsize=5.0, linespacing=1.22,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#CCCCCC", alpha=0.95),
    )

    ax.set_xlim(-35, 38)
    ax.set_ylim(ymin_d, ymax_d)
    ax.set_xlabel("Disk Noise Change vs. Drizzle 0.50 Raw (%)")
    ax.set_ylabel(r"Unbiased Cross-Power Sharpness $\mathrm{CPS}_{6''}$ ($\times$ Raw)")
    ax.grid(True, alpha=0.22, lw=0.5)
    ax.set_title("(d) M31 Pareto Frontier & M33 Regime / Guardrails", fontweight="bold", pad=6)
    leg_d_handles = [
        Line2D([0], [0], color=C_DRZ, lw=1.35, ls="--", marker="o", ms=3.7, label=r"Drizzle 0.50 $\to$ BXT (0.50–0.85)"),
        Line2D([0], [0], color="none", marker="^", ms=4.2, mfc=C_D25, mec=C_D25, label=r"Drizzle 0.25 $\to$ BXT (0.50)"),
        Line2D([0], [0], color="none", marker="P", ms=4.4, mfc=C_DRZ, mec=C_DRZ, label="Drizzle 0.50 Raw (ref)"),
        Line2D([0], [0], color="none", marker="o", ms=4.3, mfc="white", mec=C_M25A, mew=1.2, label=r"$M_{25}$ Biharm-Adapt Raw"),
        Line2D([0], [0], color="none", marker="*", ms=6.0, mfc=C_M25A, mec="#111111", mew=0.55, label=r"$M_{25}$ Biharm-Adapt $\to$ BXT"),
        Line2D([0], [0], color="none", marker="D", ms=4.0, mfc=C_M25B, mec="#111111", mew=0.55, label=r"$M_{25}$ Uniform $L^2 \to$ BXT"),
    ]
    ax.legend(
        handles=leg_d_handles,
        loc="lower right",
        frameon=True,
        framealpha=0.94,
        edgecolor="#CCCCCC",
        fontsize=5.15,
        borderpad=0.34,
        labelspacing=0.42,
        handletextpad=0.45,
    )

    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    p_pdf = PAPER_DIR / "fig1_m25_stack.pdf"
    p_png = PAPER_DIR / "fig1_m25_stack.png"
    fig.savefig(p_pdf, bbox_inches="tight")
    fig.savefig(p_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved RNAAS Figure 1 -> {p_pdf} ({p_pdf.stat().st_size//1024} KB) and {p_png} ({p_png.stat().st_size//1024} KB)")


if __name__ == "__main__":
    main()
