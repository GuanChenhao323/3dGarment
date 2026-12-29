"""Separate image decoding failures from forced-layout type errors on the same cases."""

from html import escape

from plot_contour_audit import INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    [auto] = [r for r in read("wide_source_losses") if r["arm"] == "greedy64"]
    [fixed] = [
        r
        for r in read("wide_source_forced")
        if r["arm"] == "greedy64" and r["group"] == "supported"
    ]
    [traced] = [
        r
        for r in read("call_type_origins")
        if r["family"] == "all" and r["group"] == "supported"
    ]
    [candidates] = [
        r
        for r in read("source_list_depth")
        if r["arm"] == "greedy" and r["group"] == "novel" and r["k"] == "64"
    ]
    if not auto["n"] == fixed["n"] == fixed["available"] == candidates["shared"]:
        raise ValueError("Different support")
    n = int(auto["n"])
    errors = int(traced["errors"])
    a = [
        ("Panel count", "miss_panels"),
        ("Stitch count", "miss_both"),
        ("Order or flip", "miss_oriented"),
        ("Operation type", "miss_kind"),
    ]
    b = [
        ("Correct sibling", "sibling"),
        ("All agree, all wrong", "unanimous"),
        ("Mixed reference types", "mixed_errors"),
        ("Split, all wrong", "split_wrong"),
    ]
    if (
        sum(int(auto[k]) for _, k in a) != n
        or sum(int(traced[k]) for _, k in b) != errors
    ):
        raise ValueError("Incomplete partition")
    title = f"Why the image decoder missed {n} designs with compatible programs"
    desc = f"First failures on {n} designs and {errors} operation type errors after supplying their named layouts."
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 354" width="960" height="354" role="img" aria-labelledby="title desc">',
        f'<title id="title">{title}</title><desc id="desc">{desc}</desc>',
        '<rect width="960" height="354" fill="#ffffff"/>',
        '<g font-family="Arial,sans-serif">',
    ]

    def text(x, y, s, size=16, c=INK, w=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{w}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    def bar(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    text(24, 33, title, 22, INK, 700)
    text(
        24,
        60,
        "A reference could select each program from the 64 sources and set its scale within training ranges.",
        16,
        SLATE,
    )
    bar(24, 78, 912, 1, "#BDD0D7")
    bar(477, 98, 1, 226, "#BDD0D7")

    def panel(x, labels, data, total, title, unit, color):
        text(x, 111, title, 18, color, 700)
        text(x, 137, unit, 15, SLATE)
        for j, (key, k) in enumerate(labels):
            y = 162 + 35 * j
            value = int(data[k])
            text(x, y + 13, key)
            bar(x + 182, y, 204, 14, "#E9EFF2")
            bar(x + 182, y, round(value * 204 / total, 2), 14, color)
            text(x + 425, y + 13, str(value), 17, INK, 700, "end")

    panel(
        24,
        a,
        auto,
        n,
        "A   Autonomous decoding",
        f"First failure in each of {n} designs",
        RUST,
    )
    panel(
        508,
        b,
        traced,
        errors,
        "B   Reference layout supplied",
        f"{errors} type errors across {traced['segments']} stitches",
        TEAL,
    )
    text(24, 321, f"{auto['full']} of {n} designs passed every check.", 16, INK, 700)
    text(
        508,
        321,
        f"{fixed['kind']} of {n} designs had every type correct.",
        16,
        INK,
        700,
    )
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    (ROOT / "paper" / "supported_layout_errors.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
