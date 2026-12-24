"""Fixed-map outcomes under two different bounds on late repair."""

from html import escape

from paper.plot_closure_transfer import GREY, INK, LIGHT, ROOT, RUST, TEAL, read

OUT = ROOT / "paper" / "timing_radius.svg"


def render():
    data = {(r["group"], r["arm"]): r for r in read("timing_radius")}
    n = int(data["eligible", "full"]["n"])
    subset = int(data["gain", "full"]["n"])
    labels = [
        ("late", "Late, 10 mm", GREY),
        ("wide", "Late, enlarged", RUST),
        ("full", "Early, then 10 mm", TEAL),
    ]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="414" viewBox="0 0 1280 414" role="img" aria-labelledby="title desc">',
        '<title id="title">How much does a wider late projection recover?</title>',
        '<desc id="desc">Reference interventions with fixed panel correspondence. The enlarged radius covers the final early vertices, with a minimum of ten millimeters.</desc>',
        '<rect width="1280" height="414" fill="white"/>',
    ]

    def label(x, y, text, size=23, color=INK, weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(str(text))}</text>'
        )

    def bar(x, y, w, h, color):
        out.append(f'<rect x="{x}" y="{y}" width="{w:g}" height="{h}" fill="{color}"/>')

    label(20, 40, "Passing both cutting and seam checks", 32, INK, 700)
    label(20, 81, "Reference instructions with fixed correspondence", 24, GREY)
    for j, (group, title, total) in enumerate(
        [
            ("eligible", "All exact image plans", n),
            ("gain", "Gains of Early over Late at 10 mm", subset),
        ]
    ):
        x = 266 + 512 * j
        label(x, 142, title, 24, INK, 700)
        for i, (k, name, col) in enumerate(labels):
            y = 181 + 68 * i
            if not j:
                label(20, y + 21, name, 24, col, 700)
            count = int(data[group, k]["ready"])
            bar(x, y, 360, 24, "#eaf0f1")
            bar(x, y, 360 * count / total, 24, col)
            label(x + 475, y + 21, f"{count} / {total}", 23, col, 700, "end")
    bar(20, 364, 1234, 2, LIGHT)
    label(
        20,
        399,
        "Enlarged radius per design = the greater of 10 mm and the largest final vertex shift under Early.",
        22,
        GREY,
    )
    return "\n".join([*out, "</svg>", ""])


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf8", newline="\n")
