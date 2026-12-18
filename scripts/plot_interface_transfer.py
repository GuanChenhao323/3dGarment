"""Plot training support separately from blind selection and verified drawings."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    data = [
        r
        for r in read("swap_seeds")
        if r["support"] == "all" and r["metric"] == "incidence"
    ]
    assert len(data) == 3
    support = read("swap_closure")
    scores = {r["method"]: r for r in read("swap_draw_scores") if r["support"] == "all"}
    p = {r["metric"]: r for r in read("swap_draw_pairs") if r["control"] == "replay"}
    p["graph"] = next(
        r
        for r in read("swap_pairs")
        if r["control"] == "replay" and r["metric"] == "incidence"
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 668" width="1120" height="668" role="img" aria-labelledby="title desc">',
        '<title id="title">Can recombined examples teach the planner to join new panels?</title>',
        '<desc id="desc">Training label coverage on novel graphs, paired changes by seed and independent checks of the first fit.</desc>',
        '<rect width="1120" height="668" fill="white"/><g font-family="Arial, sans-serif">',
    ]

    def label(x, y, s, size=16, col=INK, b=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if b else 400}" fill="{col}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def line(x, y, u, v, col, w=1):
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{col}" stroke-width="{w}"/>'
        )

    def dot(x, y, c, r=6):
        svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{c}"/>')

    label(
        26,
        39,
        "What changes when training garments exchange compatible parts?",
        25,
        INK,
        True,
    )
    label(
        26,
        72,
        "Single-image planning on 500 development designs. Both training arms see the same number of examples.",
        17,
        SLATE,
    )
    line(26, 96, 1090, 96, INK, 2)
    label(26, 131, "A   Reachable targets among 42 new graphs", 19, INK, True)
    label(26, 159, "Cumulative coverage using target information", 15, SLATE)
    for i, (r, s) in enumerate(
        zip(
            support,
            (
                "Sampled swaps",
                "All strict swaps",
                "Re-indexed ports",
                "New pair options",
            ),
            strict=True,
        )
    ):
        y = 193 + 33 * i
        n = int(r["reachable"])
        line(209, y, 503, y, "#E6EFF1", 13)
        line(209, y, 209 + 7 * n, y, BLUE, 13)
        label(26, y + 5, s)
        label(525, y + 5, n, 16, INK, True, "end")
    line(555, 115, 555, 313, "#CFDCE2", 1)
    label(584, 131, "B   Blind graph selection across three fits", 19, INK, True)
    label(584, 159, "Change in correct graphs among the same 500 designs", 15, SLATE)
    for x, s in [(584, "Seed"), (740, "Replay"), (898, "Vertical"), (1060, "Change")]:
        label(x, 196, s, 16, SLATE, True, "start" if x == 584 else "end")
    for i, r in enumerate(data):
        y = 231 + 33 * i
        n = int(r["vertical"]) - int(r["replay"])
        label(584, y, r["seed"])
        label(740, y, r["replay"], anchor="end")
        label(898, y, r["vertical"], anchor="end")
        label(1060, y, f"{n:+d}", 17, TEAL if n >= 0 else RUST, True, "end")
    line(26, 332, 1090, 332, INK, 2)
    label(
        26,
        366,
        "C   Do graph gains carry through to completed patterns?",
        19,
        INK,
        True,
    )
    label(
        26,
        394,
        "Seed 1212 only. Bars show paired 95% intervals from resampling 325 reference contour groups.",
        16,
        SLATE,
    )
    fields = [
        ("graph", "Correct panel graph"),
        ("complete", "Complete seam match"),
        ("verified", "Verified drawing"),
        ("joint", "With correct instructions"),
    ]
    span = max(
        6,
        max(
            abs(int(p[k][f])) / 1e4
            for k, _ in fields
            for f in ("group_lo", "group_hi")
            if k != "graph"
        ),
    )

    def pos(pp):
        return 782 + 189 * pp / span

    for x, s in [
        (26, "Test"),
        (351, "Replay"),
        (475, "Vertical"),
        (602, "Difference in percentage points"),
        (1076, "Change"),
    ]:
        label(x, 437, s, 16, SLATE, True, "end" if x in (351, 475, 1076) else "start")
    for tick in (-4, -2, 0, 2, 4):
        x = pos(tick)
        line(x, 452, x, 603, SLATE if tick == 0 else "#DFE7EA", 2 if tick == 0 else 1)
        label(x, 630, tick, 15, SLATE, False, "middle")
    for i, (k, s) in enumerate(fields):
        y = 475 + 37 * i
        label(26, y + 5, s)
        for x, arm in ((351, "replay"), (475, "vertical")):
            label(x, y + 5, scores[arm][k], 16, INK, False, "end")
        prefix = "graph" if k == "graph" else "group"
        lo, hi = [int(p[k][prefix + "_" + m]) / 1e4 for m in ("lo", "hi")]
        delta = int(p[k]["delta_ppm"]) / 1e4
        assert (
            abs(delta - 0.2 * (int(scores["vertical"][k]) - int(scores["replay"][k])))
            < 1e-5
        )
        color = TEAL if delta >= 0 else RUST
        line(pos(lo), y, pos(hi), y, color, 3)
        for v in (lo, hi):
            line(pos(v), y - 6, pos(v), y + 6, color, 2)
        dot(pos(delta), y, color)
        label(1076, y + 5, f"{delta:+.1f}", 17, color, True, "end")
    return "\n".join([*svg, "</g></svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/interface_transfer.svg").write_bytes(figure().encode())
