"""Verify AAS RNAAS editorial compliance on `ms_rnaas.tex` in `paper_m25_stack`:
  - Abstract <= 150 words
  - Total manuscript (Title + Abstract + Body + Equations + Caption + References estimate) <= 1,500 words
  - Visual elements <= 1 (1 figure OR 1 table, never both)
"""
from __future__ import annotations

import re
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent


def strip_latex(tex: str) -> str:
    t = re.sub(r"(?<!\\)%.*", "", tex)
    t = re.sub(
        r"\\cite(?:alp|alt|author|year|[pt])?\[[^\]]*\]\{([^}]+)\}",
        lambda m: " " + " ".join(["Author (2024)"] * (m.group(1).count(",") + 1)) + " ",
        t,
    )
    t = re.sub(
        r"\\cite(?:alp|alt|author|year|[pt])?\{([^}]+)\}",
        lambda m: " " + " ".join(["Author (2024)"] * (m.group(1).count(",") + 1)) + " ",
        t,
    )
    t = re.sub(r"\\begin\{[^}]+\}(\[[^\]]*\])?", " ", t)
    t = re.sub(r"\\end\{[^}]+\}", " ", t)
    t = re.sub(
        r"\\(label|ref|includegraphics|bibliographystyle|bibliography|documentclass|usepackage|shorttitle|shortauthors|correspondingauthor|email|affiliation|author|keywords|software)(\[[^\]]*\])?\{[^}]*\}",
        " ",
        t,
    )
    t = re.sub(r"\\[a-zA-Z]+\*?(\[[^\]]*\])?", " ", t)
    t = re.sub(r"[{}$\\~^_]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def main() -> None:
    tex = (PAPER_DIR / "ms_rnaas.tex").read_text(encoding="utf-8")
    bib = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")

    m_abs = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, flags=re.S)
    abs_words = len(strip_latex(m_abs.group(1)).split()) if m_abs else 0

    doc = re.search(r"\\begin\{document\}(.*?)\\end\{document\}", tex, flags=re.S).group(1)
    body_words = len(strip_latex(doc).split())

    n_bib = len(re.findall(r"@ARTICLE\{", bib, flags=re.I))
    bib_words_est = n_bib * 18

    n_figs = len(re.findall(r"\\begin\{figure", tex))
    n_tabs = len(re.findall(r"\\begin\{(?:table|deluxetable)", tex))

    total_est = body_words + bib_words_est
    print(f"RNAAS Compliance Audit ({PAPER_DIR / 'ms_rnaas.tex'}):")
    print(f"  Abstract words   : {abs_words:4d} / 150   ({'PASS' if abs_words <= 150 else 'FAIL'})")
    print(f"  Body+Eq+Cap words: {body_words:4d}")
    print(f"  References ({n_bib}x18): {bib_words_est:4d}")
    print(f"  Total words (est): {total_est:4d} / 1500  ({'PASS' if total_est <= 1500 else 'FAIL'})")
    print(f"  Visual elements  : {n_figs} fig + {n_tabs} tab = {n_figs + n_tabs} / 1 ({'PASS' if n_figs + n_tabs <= 1 else 'FAIL'})")
    assert abs_words <= 150, f"Abstract too long: {abs_words}"
    assert total_est <= 1500, f"Total words too long: {total_est}"
    assert n_figs + n_tabs <= 1, f"Too many visual elements: {n_figs + n_tabs}"


if __name__ == "__main__":
    main()
