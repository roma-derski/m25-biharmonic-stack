"""Command-line interface for O(1)-in-N Raw-CFA M25 Biharmonic Stacking (`m25-stack`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
from astropy.io import fits

from .core import m25_stack_from_files, parse_siril_h_row, parse_siril_seq


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="m25-stack",
        description="Zero-seam tiled O(1)-in-N raw-CFA 25-tap pixel-box biharmonic stacker.",
    )
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--seq", type=Path, help="Siril .seq registration file referencing calibrated raw Bayer FITS frames.")
    src.add_argument("--inputs-json", type=Path, help="JSON manifest with keys 'ids', 'rows' (Siril R0 lines), and 'files'.")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output 32-bit float RGB FITS path.")
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write JSON provenance metrics.")
    parser.add_argument(
        "--mode",
        choices=("auto", "biharm-adapt", "biharm", "snr-adapt"),
        default="auto",
        help="Regularization mode ('auto' picks biharm-adapt for FWHM_1x <= 2.3 px else biharm).",
    )
    parser.add_argument(
        "--bayer",
        choices=("RGGB", "BGGR", "GRBG", "GBRG"),
        default="RGGB",
        help="Raw Bayer CFA pattern (default: RGGB).",
    )
    parser.add_argument("--tile-inner", type=int, default=960, help="Interior tile size in 2x pixels (default: 960).")
    parser.add_argument("--pad", type=int, default=32, help="Hard-discard tile border margin in 2x pixels (default: 32).")
    parser.add_argument("--cg-iters", type=int, default=36, help="Preconditioned CG iterations per tile (default: 36).")
    parser.add_argument("--w4-sky", type=float, default=0.22, help="Biharmonic sky weight for biharm-adapt (default: 0.22).")
    parser.add_argument("--w4-sig", type=float, default=0.015, help="Biharmonic structure weight for biharm-adapt (default: 0.015).")
    parser.add_argument("--lam2", type=float, default=None, help="Optional Laplacian weight override.")
    parser.add_argument("--lam4", type=float, default=0.22, help="Uniform biharmonic weight for 'biharm' mode (default: 0.22).")
    parser.add_argument("--roi", type=str, default=None, help="Optional 2x ROI crop as 'y0:x0:h:w'.")
    parser.add_argument("--no-rgb-affine", action="store_true", help="Disable per-channel chromatic affine refinement.")
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    frame_paths: List[Path] = []
    H_list: List[np.ndarray] = []

    if args.seq is not None:
        ids, H_list, f_map = parse_siril_seq(args.seq)
        frame_paths = [f_map[fid] for fid in ids]
    else:
        meta = json.loads(args.inputs_json.read_text(encoding="utf-8"))
        ids = meta["ids"]
        rows = meta["rows"]
        files_map = meta["files"]
        H_list = [parse_siril_h_row(r) for r in rows]
        frame_paths = [Path(files_map[str(fid)]["input"]) for fid in ids]

    roi_2x = None
    if args.roi:
        parts = [int(v) for v in args.roi.split(":")]
        if len(parts) != 4:
            raise SystemExit(f"--roi must be y0:x0:h:w, got: {args.roi}")
        roi_2x = (parts[0], parts[1], parts[2], parts[3])

    stack, info, ref_hdr = m25_stack_from_files(
        frame_paths,
        H_list,
        mode=args.mode,
        bayer_pattern=args.bayer,
        tile_inner=args.tile_inner,
        pad_px=args.pad,
        n_cg=args.cg_iters,
        w4_sky=args.w4_sky,
        w4_sig=args.w4_sig,
        lam2=args.lam2,
        lam4=args.lam4,
        roi_2x=roi_2x,
        refine_rgb_affine=not args.no_rgb_affine,
        verbose=not args.quiet,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    ref_hdr["HISTORY"] = f"m25-stack mode={info['resolved_mode']} n={info['n_frames']}"
    fits.PrimaryHDU(data=stack.astype(np.float32), header=ref_hdr).writeto(args.output, overwrite=True)

    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
