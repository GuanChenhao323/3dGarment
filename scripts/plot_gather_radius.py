"""Plot the strict nesting of contact-preservation tests with the original denominators."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def get(name, support, arm="either"):
    (row,) = [r for r in read(name) if r["support"] == support and r["arm"] == arm]
    return {k: int(v) for k, v in row.items() if k not in ("support", "arm")}


def figure():
    m = get("gather_radius_scores", "miss")
    e = get("gather_radius_edits", "incompatible")
    p = get("gather_patch_ports", "missing")
    assert e["n"] == p["n"] == m["n"] - m["compatible"] and e["two"] == p["two"]
    assert p["two"] >= p["runs"] >= p["fixed"] >= p["marked_fixed"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="514" viewBox="0 0 1060 514" role="img" aria-labelledby="title desc">',
        '<title id="title">How much of the sewing graph must change?</title>',
        '<desc id="desc">The left chart partitions missing matches on two generated drawings. The right chart compares reference-assisted edits on incompatible designs.</desc>',
        '<rect width="1060" height="514" fill="white"/><g font-family="Arial, sans-serif">',
    ]

    def label(x, y, s, size=16, color=INK, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def row(x, y, s, count, limit, col):
        label(x, y, s)
        rect(x + 213, y - 14, 202, 15, "#EAF0F4")
        rect(x + 213, y - 14, 202 * count / limit, 15, col)
        label(x + 467, y, count, 17, INK, True, "end")

    label(25, 36, "Where the two generated patterns lose correspondence", 25, INK, True)
    label(
        25,
        67,
        f"On {m['n']} nonmodal gather designs neither 8B drawing matched every required seam. Each image counts once.",
        17,
        SLATE,
    )
    rect(25, 88, 1010, 2, "#CEDBE3")
    rect(528, 112, 1, 272, "#CEDBE3")
    label(25, 127, f"A    Furthest match reached  /  {m['n']}", 19, BLUE, True)
    label(552, 127, f"B    Reference-assisted edits  /  {e['n']}", 19, TEAL, True)
    label(25, 155, "First failed test on the better of the two proposals", 15, SLATE)
    label(
        552,
        155,
        "Cases with no compatible incident graph in either proposal",
        15,
        SLATE,
    )
    for i, (s, k) in enumerate(
        [
            ("No valid drawing", "rejected"),
            ("Active panel count", "incident_count"),
            ("Stitch count", "seam_count"),
            ("Panel degrees", "degrees"),
            ("Panel connections", "partners"),
            ("Compatible graph", "compatible"),
        ]
    ):
        row(25, 192 + 37 * i, s, m[k], m["n"], BLUE if i < 5 else SLATE)
    row(552, 192, "One stitch", e["single"], e["n"], RUST)
    label(
        552, 232, "Up to two panels, keeping at least half the stitches", 16, INK, True
    )
    for i, (s, k) in enumerate(
        [
            ("Signed order", "two"),
            ("Keep free runs", "runs"),
            ("Keep all edge positions", "fixed"),
            ("Also keep contact sites", "marked_fixed"),
        ]
    ):
        row(552, 269 + 34 * i, s, p[k], p["n"], TEAL)
    rect(25, 405, 1010, 2, "#CEDBE3")
    label(
        25,
        439,
        f"Keeping all edge positions permits {p['fixed']} structural matches. Of those, {p['fixed'] - p['marked_fixed']} require a change in where the patch attaches.",
        17,
        INK,
        True,
    )
    label(
        25,
        473,
        "The edits use the reference to choose panels and reconnect seams. Their counts measure structural possibilities only.",
        16,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/gather_radius.svg").write_bytes(figure().encode())
