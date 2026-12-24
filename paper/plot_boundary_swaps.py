"""Draw the distinct denominators for reference-assisted contour substitutions."""

from html import escape

from paper.plot_closure_transfer import GREY, INK, LIGHT, ROOT, TEAL, read

OUT = ROOT / "paper" / "boundary_swaps.svg"
ROWS = (
    ("raw", "Generated"),
    ("size", "Panel scale"),
    ("turn", "Panel rotation"),
    ("both", "Scale + rotation"),
    ("span", "Chord lengths"),
    ("heading", "Chord directions"),
    ("shape", "Curve shapes"),
    ("corners", "Vertices"),
    ("copy", "Vertices + curves"),
)


def render():
    data = {(r["group"], r["mode"]): r for r in read("boundary_swaps")}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1500" height="588" viewBox="0 0 1500 588" role="img" aria-labelledby="title desc">',
        '<title id="title">Where does an exact discrete contour lose its geometric match?</title>',
        '<desc id="desc">Each bar shows the signed match count after a reference substitution. The filled part also passes the cut and length checks. On the right the plan received the true degree histogram.</desc>',
        '<rect width="1500" height="588" fill="white"/>',
    ]

    def label(x, y, s, size=22, color=INK, w=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="DejaVu Sans, Arial, sans-serif" font-size="{size}" font-weight="{w}" text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>'
        )

    def rect(x, y, width, height, color):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{height}" rx="2" fill="{color}"/>'
        )

    pale = "#8BCBC4"
    label(17, 38, "Boundary change", 24, INK, 700)
    label(328, 38, "Image-only plan   /   59 misses", 25, INK, 700)
    label(920, 38, "Supplied degrees   /   9 new graphs", 25, INK, 700)
    for i, (mode, title) in enumerate(ROWS):
        y = 89 + 49 * i
        if i in (0, 1, 4, 7):
            rect(16, y - 28, 1460, 1, LIGHT)
        label(17, y + 7, title, 23, INK, 600 if mode in ("raw", "copy") else 400)
        for x, group, n in ((328, "miss", 59), (920, "profile", 9)):
            r = data[group, mode]
            signed, ready = int(r["signed"]), int(r["ready"])
            if int(r["n"]) != n or not 0 <= ready <= signed <= n:
                raise ValueError("Unexpected cohort")
            rect(x, y - 10, 408, 20, "#EDF2F3")
            if signed:
                rect(x, y - 10, 408 * signed / n, 20, pale)
            if ready:
                rect(x, y - 10, 408 * ready / n, 20, TEAL)
            label(x + 464, y + 8, str(signed), 24, INK, 700, "end")
            label(x + 488, y + 7, "|", 22, GREY, 400, "middle")
            label(x + 537, y + 8, str(ready), 24, TEAL, 700, "end")
    rect(16, 511, 1460, 1, LIGHT)
    rect(18, 539, 29, 19, pale)
    label(60, 557, "Signed matches", 22, INK, 600)
    rect(328, 539, 29, 19, TEAL)
    label(371, 557, "Also pass cutting and all matched length checks", 22, TEAL, 600)
    label(1475, 557, "Counts before solving", 22, GREY, 400, "end")
    svg.append("</svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf8", newline="\n")
