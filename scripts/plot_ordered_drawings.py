"""Paired counts by assignment condition for identical and independent drawings."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, SLATE, TEAL, read


def figure():
    rows = {
        (r["control"], r["metric"]): r
        for r in read("ordered_policy_pairs")
        if r["subset"] == "all"
    }
    counts = {r["method"]: r for r in read("ordered_drawings") if r["subset"] == "all"}
    panels = (
        ("Sewn edges only", "sewn"),
        ("All boundary edges", "exact"),
        ("Original geometry check", ""),
    )
    commands = (
        ("Order and flip", "order"),
        ("Also operation", "kind"),
        ("Also donor", "donor"),
        ("Also amount", "full"),
    )
    physical = (
        ("Complete match", "complete"),
        ("Full instructions", "full_rule"),
        ("Verified", "verified"),
        ("Joint", "joint"),
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 704" width="1040" height="704" role="img" aria-labelledby="title">',
        '<title id="title">Paired differences for Program with emitted instructions relative to Procedure on two sets of drawings</title>',
        '<rect width="1040" height="704" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, s, size=15, c=INK, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{c}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def bar(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(
        18, 31, "Where does the generated program gain complete designs?", 24, INK, 700
    )
    label(
        18,
        57,
        "Emitted minus Procedure on 500 development images. Positive values favor Emitted.",
        16,
        SLATE,
    )
    label(20, 96, "Test", 16, INK, 700)
    label(225, 96, "Emitted", 15, INK, 700, "end")
    for j, (head, _) in enumerate(panels):
        y = 118 + j * 177
        bar(12, y, 1016, 28, "#EDF3F6")
        label(20, y + 20, head, 15, INK, 700)
    for side, (source, title, color) in enumerate(
        (
            ("program_procedure", "Same Program drawings", TEAL),
            ("geometry_procedure", "Independent Geometry drawings", BLUE),
        )
    ):
        x = 386 + 393 * side
        label(x + 60, 83, title, 17, color, 700, "middle")
        for tick in (-30, -15, 0, 15, 30):
            label(
                x + tick * 4.1,
                107,
                str(tick).replace("-", "−"),
                13,
                SLATE,
                400,
                "middle",
            )
        for j, (_, prefix) in enumerate(panels):
            y = 118 + j * 177
            for tick in (-30, -15, 0, 15, 30):
                bar(x + tick * 4.1, y + 29, 1, 135, SLATE if not tick else "#DBE4EB")
            for i, (name, key) in enumerate(commands if prefix else physical):
                v = y + 49 + 33 * i
                field = prefix + "_" + key if prefix else key
                if not side:
                    label(21, v + 5, name)
                    label(
                        222,
                        v + 5,
                        counts["program_emitted"][field],
                        15,
                        INK,
                        700,
                        "end",
                    )
                r = rows[source, field]
                point, lo, hi = [float(r[k]) for k in ("delta", "lo", "hi")]
                if not -32 <= lo <= point <= hi <= 36:
                    raise ValueError("Outside plot")
                bar(x + lo * 4.1, v - 1.3, (hi - lo) * 4.1, 2.6, color)
                for lim in (lo, hi):
                    bar(x + lim * 4.1 - 1, v - 4, 2, 8, color)
                svg.append(
                    f'<circle cx="{x + point * 4.1}" cy="{v}" r="5" fill="{color}"/>'
                )
                summary = (
                    f"{int(point):+d} [{lo:g}, {hi:g}]" if lo != hi else "0 (fixed)"
                )
                label(x + 237, v + 5, summary.replace("-", "−"), 14, color, 700, "end")
    bar(15, 644, 1010, 1, "#DBE4EB")
    label(
        18,
        668,
        "Bars show paired 95% bootstrap intervals in designs. The first two tests permit cyclic offsets and panel renaming.",
        15,
        SLATE,
    )
    label(
        18,
        691,
        "Each structural test requires one assignment to satisfy every stitch. The last block uses the original geometric assignment.",
        15,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/ordered_drawings.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
