"""Print the manuscript's analytic cap family in millimetres for a curved-seam pilot."""

import argparse
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from plot_seam_history_example import cap, plt

INK = "#18313c"
TEAL = "#116456"
GRAY = "#58666b"


def page():
    fig = plt.figure(figsize=(210 / 25.4, 297 / 25.4))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, 210), ylim=(0, 297), aspect="equal")
    ax.axis("off")
    return fig, ax


def text(ax, x, y, msg, size=10, **kwargs):
    ax.text(
        x,
        y,
        msg,
        fontsize=size,
        ha=kwargs.pop("ha", "left"),
        va="top",
        color=kwargs.pop("color", INK),
        linespacing=1.42,
        **kwargs,
    )


def header(ax, title, sub):
    text(ax, 13, 285, title, 19, weight="bold")
    text(ax, 13, 272, sub, color=GRAY)
    ax.plot([13, 197], [263, 263], color=TEAL, lw=0.9)


def instructions(ax):
    header(
        ax,
        "Can the sewn cap preserve the intended fullness?",
        "Paired physical pilot   /   curved open seam   /   measurement protocol",
    )
    text(
        ax, 13, 253, "Two histories of the same incoming 240 mm cap", 13, weight="bold"
    )
    text(
        ax,
        13,
        244,
        "Both histories receive the same 200 mm armhole. For a plain design the cap must\nreturn to 200 mm. For a gathered design it stays at 240 mm. A later 10% increase\nin cap length gives 220 and 264 mm. All four caps span the same 170 mm chord.",
    )
    text(ax, 13, 214, "Cut and assemble eight independent specimens", 13, weight="bold")
    text(
        ax,
        13,
        205,
        "Print at actual size on A4. Check both 50 mm scale bars on every template to\nwithin 0.5 mm. Cut eight receivers and two of each cap, from the same prewashed\nwoven fabric. Align grainlines. Trace stitch lines, endpoints, quarter marks and hem\ncenter. Measure relaxed cap and receiver stitch lengths before sewing.",
    )
    text(
        ax,
        13,
        173,
        "Randomize the eight sewing positions. Assign one copy per length as the reference,\nthe other as the test. Keep the key separately and give the person measuring only\ncoded specimens. Match corresponding marks with right sides together. Distribute\nextra cap length evenly within each quarter. Use the same basting, machine settings\nand operator. Leave all samples unpressed, with the free sides and hem unfinished.",
    )
    text(ax, 13, 135, "Measure the hanging shape", 13, weight="bold")
    text(
        ax,
        13,
        126,
        "Hang each yoke vertically by its three crosses on a rigid open frame. Use the same\nface forward and let the cap hang freely for 60 seconds, without touching a backing.\nAt the marked hem center measure drop below the middle support and signed\ndepth forward of the support plane, in mm, without pulling the cloth. Record the\nlargest mark mismatch after sewing and any rework. Keep scaled front and side\nphotos and repeat the mount once to check readout repeatability.",
    )
    text(
        ax,
        13,
        80,
        "Compare both decisions against the corresponding sewn reference",
        13,
        weight="bold",
    )
    text(
        ax,
        13,
        71,
        "Average the two mounts for each specimen. Use Euclidean distance in (drop, depth).\nFor repair compare the 200 and 240 tests against each of the 200 and 240 references.\nFor the later edit repeat with the 220 and 264 tests and references. Record all eight\ndistances. A history passes if its matching test is strictly closer at both stages. Report\nties, pre-sew length error, mark mismatch and repeat-mount distance separately.",
    )
    text(ax, 13, 33, "Scope", 11, weight="bold")
    text(
        ax,
        13,
        25,
        "One open cap geometry, one cloth and two specimens per length. The test measures\nseam handling and local hanging shape. Whole-sleeve fit requires a separate trial.",
        9,
    )


def sheet(ax):
    header(
        ax,
        "Sewing and measurement record",
        "Use specimen codes during measurement. Decode length and role after recording.",
    )
    text(
        ax,
        13,
        252,
        "Fabric / weave / grain ________________________     Operator _____________________",
    )
    text(
        ax,
        13,
        243,
        "Machine / stitch length / tension ______________________     Date ________________",
    )
    text(ax, 13, 228, "Pre-sew lengths, registration and rework", 13, weight="bold")
    text(
        ax,
        13,
        219,
        "All lengths in mm. Enter intended length and role from the separate key after measurement.",
        9,
    )
    text(
        ax,
        13,
        209,
        "Code      Cap       Receiver       Max mark mismatch       Rework       Length / role",
        9,
        weight="bold",
    )
    for y in np.arange(198, 141, -8):
        ax.plot([13, 197], [y, y], color="#aab5b4", lw=0.5)
    text(ax, 13, 131, "Hem center relative to frame", 13, weight="bold")
    text(
        ax,
        13,
        121,
        "Code          Drop 1          Depth 1          Drop 2          Depth 2          Photo IDs",
        9,
        weight="bold",
    )
    for y in np.arange(110, 53, -8):
        ax.plot([13, 197], [y, y], color="#aab5b4", lw=0.5)
    text(
        ax,
        13,
        45,
        "Paired distance (mm). Columns list reference length; rows list test length.",
        9,
    )
    text(
        ax,
        13,
        36,
        "                      Ref 200      Ref 240                              Ref 220      Ref 264",
        9,
        weight="bold",
    )
    text(
        ax,
        13,
        27,
        "Test 200      ________    ________         Test 220       ________    ________",
        9,
    )
    text(
        ax,
        13,
        19,
        "Test 240      ________    ________         Test 264       ________    ________",
        9,
    )


MOUNTS = np.array([[40.0, 225.0], [105.0, 225.0], [170.0, 225.0]])
HEM = np.array([105.0, 67.0])


def pattern_geometry(length, receiver):
    x, y = cap(length)
    p = np.column_stack((105 + x, 147 + y))
    diff = np.gradient(p, axis=0)
    normal = np.column_stack((-diff[:, 1], diff[:, 0]))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    outer = p + (-8 if receiver else 8) * normal
    if receiver:
        corners = [[199, 147], [199, 235], [11, 235], [11, 147]]
    else:
        corners = [[158, 67], [105, 67], [52, 67]]
    return p, normal, outer, np.asarray(corners)


def template(ax, length, receiver):
    title = (
        "Receiver   /   200 mm armhole" if receiver else f"Sleeve cap   /   {length} mm"
    )
    header(
        ax,
        title,
        "Print at 100%. Solid outer line = cut. Dashed curved line = stitch. Transfer all marks.",
    )
    p, normal, outer, corners = pattern_geometry(length, receiver)
    perimeter = np.vstack([outer, corners, outer[0]])
    ax.plot(*perimeter.T, color=INK, lw=1.1)
    ax.plot(*p.T, color=TEAL, lw=0.9, ls=(0, (4, 2)))
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    for frac in (0, 0.25, 0.5, 0.75, 1):
        t = np.interp(frac * arc[-1], arc, np.arange(len(p)))
        anchor = np.array([np.interp(t, np.arange(len(p)), a) for a in p.T])
        off = normal[round(t)] * (1 if not receiver else -1)
        ends = np.stack((anchor - 2.4 * off, anchor + 4 * off))
        ax.plot(*ends.T, color=INK, lw=0.85)
    if receiver:
        for cx, cy in MOUNTS:
            ax.plot(cx, cy, marker="+", color=INK, ms=9)
        text(ax, 105, 220, "Mount at the three crosses", 9, ha="center")
        gx, gy = 181, 202
    else:
        ax.plot(*HEM, marker="x", color=INK, ms=6)
        text(ax, 105, 82, "Hem center", 9, ha="center")
        gx, gy = 118, 129
    ax.annotate(
        "",
        xy=(gx, gy + 13),
        xytext=(gx, gy - 8),
        arrowprops={"arrowstyle": "->", "color": INK, "linewidth": 0.9},
    )
    text(ax, gx + 2, gy + 4, "Grain", 8)
    text(
        ax,
        105,
        258,
        "8 mm curved seam allowance. Endpoints and internal ticks mark arc-length quarters.",
        9,
        ha="center",
    )
    # Orthogonal calibration bars reveal both uniform and anisotropic print scaling.
    for xx, yy in (([15, 65], [15, 15]), ([15, 15], [15, 65])):
        ax.plot(xx, yy, color=INK, lw=0.8)
    for xx, yy in (([65, 65], [13, 17]), ([13, 17], [65, 65])):
        ax.plot(xx, yy, color=INK, lw=0.8)
    text(ax, 35, 22, "50 mm", 8)
    text(ax, 18, 46, "50 mm", 8)
    text(ax, 195, 29, "Curve length measured on the stitch line", 9, ha="right")
    text(ax, 195, 21, "Same receiver for all four caps", 9, ha="right")


def draw(output):
    with PdfPages(
        output,
        metadata={
            "Title": "Paired curved sleeve-cap sewing pilot",
            "Creator": "3dGarment research",
        },
    ) as pdf:
        for render in (instructions, sheet):
            fig, ax = page()
            render(ax)
            pdf.savefig(fig)
            plt.close(fig)
        for length, receiver in [
            (200, True),
            (200, False),
            (220, False),
            (240, False),
            (264, False),
        ]:
            fig, ax = page()
            template(ax, length, receiver)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    draw(p.parse_args().output)
