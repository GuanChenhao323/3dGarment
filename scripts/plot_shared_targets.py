"""Show paired contributions for local passes on the same reference addresses."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    rows = {r["group"]: r for r in read("shared_inventory")}
    controls = {
        r["subset"]: r
        for r in read("shared_contrasts")
        if r["metric"] == "strict" and r["control"] == "G"
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 944 470" width="944" height="470" role="img" aria-labelledby="title">',
        '<title id="title">Where the two independent 8B generators recover reference seams and how the local pass difference splits</title>',
        '<rect width="944" height="470" fill="white"/>',
        '<g font-family="Arial,sans-serif">',
    ]

    def text(x, y, s, size=15, color=INK, w=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{w}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    def bar(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    text(20, 32, "Which target seams did the two generators find?", 23, w=700)
    text(
        20,
        60,
        "All 500 designs, including rejections. Bar widths show the share of requests in each row.",
        16,
        SLATE,
    )
    fields = (
        ("both", "Both", TEAL),
        ("geometry", "Geometry only", BLUE),
        ("program", "Program only", RUST),
        ("neither", "Neither", "#DCE3E9"),
    )
    for x, (_, label, c) in zip((192, 313, 495, 672), fields, strict=True):
        bar(x, 81, 15, 15, c)
        text(x + 21, 94, label, 15)
    for j, (key, name) in enumerate(
        (
            ("all", "All requests"),
            ("seam_equal", "Equal"),
            ("ease", "Ease"),
            ("gather", "Gather"),
        )
    ):
        r = rows[key]
        n = int(r["n"])
        y = 111 + 38 * j
        text(20, y + 20, name, 16, w=700 if j == 0 else 400)
        total = 0
        for field, _, c in fields:
            start = 192 + round(644 * total / n)
            number = int(r[field])
            total += number
            w = 192 + round(644 * total / n) - start
            bar(start, y, w - 1, 28, c)
            text(
                start + w / 2,
                y + 19,
                f"{number:,}",
                14,
                INK if field == "neither" else "white",
                700,
                "middle",
            )
        if total != n:
            raise ValueError("Unpaired groups")
        text(915, y + 20, f"{total:,}", 16, INK, 700, "end")
    bar(20, 276, 901, 1, "#DCE3E9")
    text(
        20,
        309,
        "Where do the differences in locally correct seams come from?",
        20,
        w=700,
    )
    text(
        20,
        335,
        "Program with emitted instructions compared with Geometry with training lookup.",
        15,
        SLATE,
    )
    a = controls["all"]
    g, l, ep, eg = map(
        int, (a["gain"], a["loss"], a["exclusive_emitted"], a["exclusive_control"])
    )
    if g - l != int(controls["common"]["delta"]) or g - l + ep - eg != int(a["delta"]):
        raise ValueError("Broken difference")
    for j, (label, v, note) in enumerate(
        (
            ("Common targets", g - l, f"{g} gains, {l} losses"),
            ("Exclusive targets", ep - eg, f"{ep} vs {eg} passes"),
            ("All targets", g - l + ep - eg, "Net difference in passes"),
        )
    ):
        x = 20 + j * 304
        bar(x, 354, 290, 96, "#F1F5F7")
        text(x + 13, 380, label, 16, w=700)
        text(x + 13, 414, str(v).replace("-", "−"), 28, RUST if v < 0 else TEAL, 700)
        text(x + 13, 436, note, 14, SLATE)
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/shared_targets.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
