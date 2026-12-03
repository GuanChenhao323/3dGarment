"""Print four actual decoded cuts and a blinded record to accompany the eight-specimen base pilot."""

import argparse
from pathlib import Path

from matplotlib.backends.backend_pdf import PdfPages
from print_paired_sleeve_pilot import header, page, plt, template, text
from score_sewn_sleeve_pilot import DECODED


def intro(ax):
    header(
        ax,
        "Sewing the decoded cuts",
        "Optional addition to the paired curved sleeve-cap pilot",
    )
    sections = [
        (
            251,
            "What to cut",
            "Keep the original eight reference and test specimens. Add four caps, one per\nsewing length in this supplement, each with one copy of the original 200 mm\nreceiver. All twelve use the same cloth, grain, allowance and mounting frame.",
        ),
        (
            207,
            "Why these four lengths?",
            "A three-bit interval record restores a 240 mm incoming cap to 202.5 mm for\nthe plain history, or a 200 mm incoming cap to 237.5 mm for the gathered history.\nTheir next cuts after a 10% increase measure 222.75 mm and 261.25 mm.",
        ),
        (
            163,
            "Measure the source of a millimetre difference",
            "Check both 50 mm scale bars. On the relaxed cloth measure the cap and receiver\nstitch lengths before sewing. Also measure the receiver from the central mount\nto its middle stitch mark and the cap from its middle stitch mark to the hem mark.\nSum these two straight material distances in the central-path column.",
        ),
        (
            114,
            "Keep measurements blind",
            "Assign unrelated codes to all twelve pieces and randomize the sewing order.\nKeep the code, cut length and role (reference, test or decoded) on a separate key.\nRecord two independent mountings and the largest stitch-mark mismatch. Use\nthe same frame and waiting time as the base pilot. Keep signed depth readings.",
        ),
        (
            65,
            "Compare to the independently sewn targets",
            "Average the two (drop, depth) readings per specimen, then measure distance\nto each reference. Compare the chosen cut with its alternative against the same\nreference. Keep ties, remount variation and actual cutting errors. Comparisons\nreuse twelve specimens of one curve family. Record fabric and setup on the base sheet.",
        ),
    ]
    for y, title, body in sections:
        text(ax, 13, y, title, 12, weight="bold")
        text(ax, 13, y - 9, body, 9)


def form(ax):
    header(
        ax,
        "Coded measurements",
        "All lengths in millimetres. Keep the length and role key separate.",
    )
    text(
        ax,
        13,
        252,
        "Relaxed paper-to-cloth measurements and sewing alignment",
        12,
        weight="bold",
    )
    text(
        ax,
        13,
        242,
        "Code             Cut cap           Receiver            Central path            Largest mark mismatch",
        9,
    )
    for n in range(13):
        y = 232 - n * 6.15
        ax.plot([13, 197], [y, y], c="#9da7a4", lw=0.5)
    text(ax, 13, 148, "Mounted hem relative to the middle support", 12, weight="bold")
    text(
        ax,
        13,
        139,
        "Code              Drop 1             Depth 1             Drop 2              Depth 2              Photo IDs",
        9,
    )
    for n in range(13):
        y = 129 - n * 6.7
        ax.plot([13, 197], [y, y], c="#9da7a4", lw=0.5)
    text(ax, 13, 38, "Rework / exceptions (specimen code and observation)", 9)
    for y in (26, 17):
        ax.plot([13, 197], [y, y], c="#9da7a4", lw=0.5)


def draw(out):
    with PdfPages(
        out,
        metadata={
            "Title": "Decoded curved sleeve pilot",
            "Creator": "3dGarment research",
        },
    ) as pdf:
        for panel in (intro, form):
            fig, ax = page()
            panel(ax)
            pdf.savefig(fig)
            plt.close(fig)
        for l in sorted(DECODED):
            fig, ax = page()
            template(ax, l, False)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    draw(p.parse_args().out)
