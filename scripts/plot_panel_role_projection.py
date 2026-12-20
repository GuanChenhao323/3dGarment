"""Draw paired development counts, one event per image and fixed generator fit."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def totals(name):
    rows = [r for r in read(name + "_counts") if r["subset"] == "all"]
    metrics = ("full_rule", "verified", "joint")
    out = {}
    for m in sorted({r["arm"] for r in rows}):
        group = [r for r in rows if r["arm"] == m]
        assert len(group) == 3 and {r["seed"] for r in group} == {
            "1212",
            "1214",
            "1215",
        }
        assert all(int(r["n"]) == 500 for r in group)
        out[m] = tuple(sum(int(r[k]) for r in group) for k in metrics)
    return out


def figure():
    counts = totals("roleexec")
    for key, v in totals("valexec").items():
        assert counts.setdefault(key, v) == v
    rows = (
        ("Shape", "shape"),
        ("Edge", "edge"),
        ("Panel", "panel"),
        ("Panel + Structure", "structure"),
        ("Panel + Context", "context"),
        ("Original Typed", "original"),
        ("Training mode", "mode"),
        ("Equal lengths", "equal"),
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 455" width="1080" height="455" role="img" aria-labelledby="title description">',
        '<title id="title">Program recovery and geometric checks on the same generated patterns</title>',
        '<desc id="description">The first three rows change operation selection. The next two change only numerical values on Panel. The final rows are controls. Bars start at zero and count successes in 1,500 paired image and fit combinations.</desc>',
        '<rect width="1080" height="455" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def text(x, y, value, size=16, col=INK, weight=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" font-weight="{weight}">{escape(str(value))}</text>'
        )

    def rect(x, y, w, h, col):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}"/>')

    text(20, 30, "Which changes survive projection?", 23, INK, 700)
    text(
        20,
        56,
        "500 development images × 3 fixed fits. Each bar counts successes on the same 1,500 generated drawings.",
        16,
        SLATE,
    )
    text(20, 95, "Reader", 17, INK, 700)
    titles = ("Complete program", "Verified geometry", "Both + self-check")
    cols = (BLUE, TEAL, RUST)
    for j, label in enumerate(titles):
        text(218 + 286 * j, 95, label, 17, cols[j], 700)
    for y in (105, 215, 294, 405):
        rect(20, y, 1036, 1, "#CCD7DE")
    for i, (name, m) in enumerate(rows):
        y = 132 + 34 * i + 10 * (i >= 3) + 10 * (i >= 5)
        text(20, y, name, 16, INK, 700 if m in ("panel", "context") else 400)
        for j, n in enumerate(counts[m]):
            assert 0 <= n <= 300
            x = 218 + 286 * j
            rect(x, y - 13, 210, 14, "#EDF2F5")
            rect(x, y - 13, round(0.7 * n, 1), 14, cols[j])
            text(x + 219, y, n, 16, INK, 700)
    text(
        20,
        434,
        "Each scale runs from 0 to 300. Joint success also requires the drawing to satisfy every instruction it emits.",
        15,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/panel_role_projection.svg").write_bytes(figure().encode())
