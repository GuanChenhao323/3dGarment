"""Draw transfer of gains and paired changes on the full cohort."""

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    e = {
        r["metric"]: r
        for r in read("transfertrack_effects")
        if r["subset"] == "all" and r["start"] == "mode" and r["end"] == "original"
    }
    t = {
        r["stage"]: int(r["count"])
        for r in read("transfertrack_stages")
        if r["condition"] == "gain" and r["subset"] == "all" and r["arm"] == "original"
    }
    n = int(e["cycle"]["up"])
    assert sum(t.values()) == n
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="460" viewBox="0 0 960 460" role="img" aria-labelledby="title"><title id="title">Paired gains from image instructions on the same drawings</title><rect width="960" height="460" fill="white"/><g font-family="Arial, sans-serif">'
    ]

    def text(x, y, s, size=15, color=INK, w=400, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{w}" text-anchor="{align}" fill="{color}">{s}</text>'
        )

    text(24, 34, f"Where did the {n} newly correct sewn programs go?", 23, INK, 700)
    x = 24
    for stage, label, c in [
        ("complete", "Incomplete mapping", SLATE),
        ("self_pass", "Unmet requests", RUST),
        ("pass", "Joint success", TEAL),
    ]:
        width = t[stage] * 912 / n
        svg.append(
            f'<rect x="{x + 1}" y="51" width="{width - 2}" height="45" fill="{c}"/>'
        )
        text(x + width / 2, 79, f"{t[stage]}   {label}", 16, "white", 700, "middle")
        x += width
    text(24, 129, "All 1,500 image and fit pairs", 19, INK, 700)
    text(275, 158, "Gained", 14, SLATE, 500, "end")
    text(346, 158, "Lost", 14, SLATE, 500, "end")
    text(933, 158, "Net (pp)", 14, SLATE, 500, "end")
    for i in range(-4, 4):
        x = 657 + i * 65
        svg.append(
            f'<path d="M{x},169 V385" stroke="{SLATE if not i else "#dce5e9"}"/>'
        )
        text(x, 158, str(i), 14, SLATE, 400, "middle")
    for i, (k, label) in enumerate(
        [
            ("cycle", "Sewn order + requests"),
            ("full_rule", "Mapped requests"),
            ("joint", "Joint success"),
            ("verified", "Independent verification"),
            ("t2", "T2 alone"),
        ]
    ):
        y = 191 + i * 43
        r = e[k]
        text(24, y + 5, label, 16)
        text(275, y + 5, r["up"], 16, TEAL, 700, "end")
        text(346, y + 5, r["down"], 16, RUST, 700, "end")
        d = float(r["delta"])
        text(933, y + 5, f"{d:+.2f}", 16, INK, 700, "end")
        a, b, m = [657 + 65 * float(r[f]) for f in ("group_lo", "group_hi", "delta")]
        c = RUST if d < 0 else BLUE
        svg.append(
            f'<path d="M{a},{y} H{b} M{a},{y - 6} v12 M{b},{y - 6} v12" stroke="{c}" stroke-width="2.5"/><circle cx="{m}" cy="{y}" r="6" fill="{c}"/>'
        )
    text(
        24,
        414,
        "Image instructions minus training mode on identical Typed outlines. Each row is a separate paired comparison.",
        15,
        SLATE,
    )
    text(
        24,
        437,
        "Points show percentage point changes. Bars show 95% intervals from resampling 325 contour groups.",
        15,
        SLATE,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/command_transfer.svg").write_bytes(figure().encode("utf8"))
