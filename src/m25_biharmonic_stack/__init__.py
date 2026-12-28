"""O(1)-in-N raw-CFA pixel-box biharmonic stacking via static 25-tap stencil folding."""
from __future__ import annotations

from .core import (
    apply_m25_stencil_fp32,
    build_global_snr_maps,
    m25_stack_cube,
    m25_stack_from_files,
    measure_median_fwhm_1x,
    parse_siril_h_row,
    parse_siril_seq,
    siril_h_to_affine_2x,
    solve_m25_tile_cg,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "apply_m25_stencil_fp32",
    "build_global_snr_maps",
    "m25_stack_cube",
    "m25_stack_from_files",
    "measure_median_fwhm_1x",
    "parse_siril_h_row",
    "parse_siril_seq",
    "siril_h_to_affine_2x",
    "solve_m25_tile_cg",
]
