"""Render independent seam counts and continuous error on paired 8B drawings."""

from html import escape

from paper.plot_closure_transfer import GREY, INK, LIGHT, ROOT, RUST, TEAL, read

OUT = ROOT / "paper" / "connected_motion.svg"
NAMES = {
    "projected": "Full projection",
    "minimum": "Minimum",
    "cut": "Cut",
    "advice": "Advice",
    "connected": "Connected",
}


def render():
    data = {(r["arm"], r["policy"]): r for r in read("advice_scores")}
    for r in read("connected_scores"):
        key = r["arm"], r["policy"]
        if key in data:
            assert all(
                r[k] == data[key][k] for k in ("directed", "broken", "saved_um", "cut")
            )
        data[key] = r
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="824" viewBox="0 0 1320 824" role="img" aria-labelledby="title desc">',
        '<title id="title">Sewing errors on 500 paired images</title>',
        '<desc id="desc">For each of two generators, compare the number of newly failing seams with the fraction of the full projection’s reduction in excess length retained by each method.</desc>',
        '<rect width="1320" height="824" fill="white"/>',
    ]

    def label(x, y, t, size=20, color=INK, weight=400, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" text-anchor="{align}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}">{escape(str(t))}</text>'
        )

    def bar(x, y, w, color):
        svg.append(
            f'<rect x="{x}" y="{y - 13}" width="{w:.2f}" height="14" rx="3" fill="{color}"/>'
        )

    label(
        32,
        48,
        "How much sewing error remains after selective correction?",
        33,
        weight=700,
    )
    label(
        32,
        85,
        "500 development images   /   Original independent matches   /   Directed tolerance of 3 mm",
        21,
        GREY,
    )
    for i, arm in enumerate(("program", "geometry")):
        top = 145 + 322 * i
        base = int(data[arm, "projected"]["saved_um"])
        label(32, top, arm.title(), 25, weight=700)
        label(260, top, "New failures ↓", 20, RUST, 700)
        label(615, top, "Excess reduction retained ↑", 20, TEAL, 700)
        label(1106, top, "Net repairs", 19, weight=700, align="end")
        label(1282, top, "Cut failures", 19, weight=700, align="end")
        for j, (m, title) in enumerate(NAMES.items()):
            r = data[arm, m]
            y = top + 49 + j * 46
            if m == "connected":
                svg.append(
                    f'<rect x="20" y="{y - 27}" width="1280" height="42" rx="5" fill="#EDF6F5"/>'
                )
            label(32, y, title, 21, weight=700 if m == "connected" else 400)
            bar(260, y, 244, LIGHT)
            bar(260, y, 244 * int(r["broken"]) / 140, RUST)
            label(562, y, r["broken"], align="end")
            ratio = int(r["saved_um"]) / base
            bar(615, y, 260, LIGHT)
            bar(615, y, 260 * ratio, TEAL)
            label(963, y, f"{100 * ratio:.1f}%", align="end")
            label(1106, y, r["directed"], align="end")
            label(1282, y, r["cut"], align="end")
        svg.append(
            f'<path d="M810 {top + 23}v214" stroke="{INK}" stroke-width="2" stroke-dasharray="4 4"/>'
        )
        label(
            615, top + 267, f"100% = {base / 1000:,.1f} mm saved against raw", 17, GREY
        )
    label(
        32,
        799,
        "Dashed line = 75% retention criterion. Net repairs subtract new failures. Cut failures count drawings.",
        19,
        GREY,
    )
    return "\n".join([*svg, "</svg>", ""])


if __name__ == "__main__":
    OUT.write_bytes(render().encode())
