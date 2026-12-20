"""Draw archived intersection onset and the pre-gravity source experiment."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    stages = read("crossstage_onset")
    stages = {r["method"]: r for r in stages}
    arms = {r["arm"]: r for r in read("sewforce_counts") if r["clear"] == "1"}
    if len(arms) != 4 or any(r["n"] != "6" for r in arms.values()):
        raise ValueError("Source count")
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="367" viewBox="0 0 1110 367" role="img" aria-labelledby="title desc">',
        '<title id="title">Cloth intersections before gravity</title>',
        '<desc id="desc">First observations on seven matched triplets, followed by four controlled simulations on each initially clear source pattern.</desc>',
        '<rect width="1110" height="367" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def t(x, y, s, size=16, color=INK, bold=False, end=False):
        anchor = "end" if end else "start"
        out.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def box(x, y, w, h, c):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    t(22, 35, "When does cloth first intersect itself?", 26, INK, True)
    box(22, 54, 1066, 1, "#CCD9E1")
    t(22, 89, "A   First observation on seven designs", 20, INK, True)
    t(22, 116, "One run per version and design", 16, SLATE)
    for u, label, color in [
        (22, "Initial", RUST),
        (129, "Before gravity", BLUE),
        (324, "Never seen", TEAL),
    ]:
        box(u, 138, 14, 14, color)
        t(u + 21, 151, label)
    for j, (k, label) in enumerate(
        [("source", "Source"), ("emitted", "Emitted"), ("procedure", "Procedure")]
    ):
        row = stages[k]
        y = 187 + 41 * j
        t(22, y + 9, label, 17, INK, True)
        i = 0
        for c, color in (("initial", RUST), ("weightless", BLUE), ("never", TEAL)):
            n = int(row[c])
            if n:
                box(140 + 44 * i, y - 15, n * 44 - 3, 32, color)
                t(140 + 44 * i + 22 * n - 6, y + 8, n, 18, "white", True)
                i += n
        if i != 7:
            raise ValueError("Unrepresented onset")
    box(490, 73, 1, 224, "#CCD9E1")
    t(517, 89, "B   Four controls on six initially clear sources", 20, INK, True)
    t(517, 116, "Frames 0–39 with cloth self-contact enabled throughout", 16, SLATE)
    t(517, 151, "Active forces", 15, SLATE)
    t(715, 151, "Any crossing", 15, SLATE)
    t(963, 151, "Frames", 15, SLATE, False, True)
    t(1085, 151, "Gap (mm)", 15, SLATE, False, True)
    for j, (a, label) in enumerate(
        [
            ("both", "Sewing and body"),
            ("sew", "Sewing alone"),
            ("body", "Body alone"),
            ("neither", "Neither"),
        ]
    ):
        y = 184 + 33 * j
        t(517, y, label, 16, INK, True)
        r = arms[a]
        n = int(r["any"])
        for i in range(6):
            box(715 + i * 17, y - 14, 14, 15, RUST if i < n else "#DDE6EC")
        t(831, y, f"{n}/6", 16, INK, True)
        t(963, y, r["median_frames"], 16, INK, False, True)
        t(1085, y, format(float(r["median_last_gap_mm"]), ".1f"), 16, INK, False, True)
    box(22, 306, 1066, 1, "#CCD9E1")
    t(
        22,
        338,
        "A uses saved snapshots. B checks every frame and reports median affected frames and median final mean seam gap.",
        16,
        SLATE,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/assembly_forces.svg").write_bytes(figure().encode("utf8"))
