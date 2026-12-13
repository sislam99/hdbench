"""Shared style for the Supplementary figures: same fonts, sizes, colours and helpers as the main figures (scripts/paper/style.py).

Import after matplotlib in any figures_*.py script:  from si_style import *
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "paper"))
import matplotlib.pyplot as plt  # noqa: E402
from style import C_ARM, C_LEVEL, C_SLIDE, GAP, ZERO, draw_gap_arrows  # noqa: E402,F401  (importing style applies the rcParams)

MAROON = "#800000"                      # non-slide accent (threshold lines, ratio curves, error bars)
# slide colours keyed by the short labels used in the SI scripts
C_PAT = {"P1": C_SLIDE["CRC P1"], "P2": C_SLIDE["CRC P2"], "P5": C_SLIDE["CRC P5"], "Normal P5": C_SLIDE["Normal P5"],
         "Tonsil": C_SLIDE["Tonsil"], "SPATCH": C_SLIDE["SPATCH colon"], "SPATCH colon": C_SLIDE["SPATCH colon"],
         "CRC P1": C_SLIDE["CRC P1"], "CRC P2": C_SLIDE["CRC P2"], "CRC P5": C_SLIDE["CRC P5"]}
SLIDE_ORDER = ["CRC P1", "CRC P2", "CRC P5", "Normal P5", "Tonsil", "SPATCH colon"]
UNIT_COL = {"units": C_LEVEL["cells"], "cells": C_LEVEL["cells"], 2: C_LEVEL["γ2"], 5: C_LEVEL["γ5"],
            "γ2": C_LEVEL["γ2"], "γ5": C_LEVEL["γ5"]}
SIG_LABEL, NS_LABEL = "95% CI excludes 0 (significant)", "95% CI includes 0"
LEIDEN, BANKSY = "Leiden (smoothed PCA)", "BANKSY (neighbour features)"


def letter(ax, s, x=-0.16, y=1.06):
    """Panel letter, 14 pt bold, in axes coordinates."""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="left")


def fig_letter(fig, s, x, y):
    fig.text(x, y, s, fontsize=14, fontweight="bold", va="bottom", ha="left")


def save_png(fig, path, **kw):
    """Draw GAP arrows, then save PNG (+PDF next to it)."""
    draw_gap_arrows(fig)
    path = Path(path)
    from style import audit_text
    audit_text(fig, path.stem)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", facecolor="white", dpi=kw.get("dpi", 300))
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
