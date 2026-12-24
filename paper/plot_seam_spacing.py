"""Generate the seam-spacing example and fixed-map obstruction counts."""

from html import escape

from paper.plot_closure_transfer import GREY, INK, LIGHT, ROOT, RUST, TEAL, read

OUT = ROOT / "paper" / "seam_spacing.svg"


def render():
    data = {r["group"]: r for r in read("intrinsic_spacing")}
    row = {k: int(v) for k, v in data["success"].items() if k != "group"}
    if row["n"] != 109 or row["edge"] + row["between_only"] != row["blocked"]:
        raise ValueError("Changed decomposition")
    for k in ("n", "edge", "between_only", "blocked", "unresolved"):
        if sum(int(data[g][k]) for g in ("original", "merged_only", "extra")) != row[k]:
            raise ValueError("Different partitions")
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="660" viewBox="0 0 1260 660" role="img" aria-labelledby="t d">',
        '<title id="t">Two sewn edges can retain their lengths while their separation changes</title>',
        '<desc id="d">Schematic of two 60 mm edges with a gap error of 60 mm. On 109 signed diagnostic successes, 67 have a single chord obstruction and 17 more have a distance obstruction between different edges.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def text(x, y, s, size=19, color=INK, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def line(x, y, u, v, color=INK, w=2):
        svg.append(
            f'<path d="M{x} {y} L{u} {v}" stroke="{color}" stroke-width="{w}" fill="none"/>'
        )

    def rect(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    text(34, 46, "A correct seam length leaves its location open", 33, INK, True)
    text(
        34,
        82,
        "The same panel can place two sewn edges at different distances from one another.",
        21,
        GREY,
    )
    line(622, 130, 622, 535, LIGHT)
    text(34, 145, "A    Two 60 mm sewn edges", 23, INK, True)
    text(655, 145, "B    Fixed correspondence after solving", 23, INK, True)
    text(655, 181, "109 drawings passed the signed diagnostic on 500 images.", 19, GREY)
    for y, label, gap, color in (
        (260, "Target", 160, TEAL),
        (444, "Shifted edge", 100, RUST),
    ):
        text(38, y - 65, label, 19, INK, True)
        a = 100
        b = a + 90
        c = b + 1.5 * gap
        d = c + 90
        svg.append(
            f'<path d="M40 {y} H580 L562 {y + 79} Q310 {y + 58} 58 {y + 79} Z" fill="#F0F5F6" stroke="{GREY}" stroke-width="2"/>'
        )
        for u, v in [(a, b), (c, d)]:
            line(u, y, v, y, color, 9)
            text((u + v) / 2, y + 37, "60", 18, color, True, "middle")
            for p in (u, v):
                svg.append(f'<circle cx="{p}" cy="{y}" r="6" fill="{color}"/>')
        for p in (b, c):
            line(p, y - 39, p, y - 10, GREY, 1.5)
        line(b, y - 30, c, y - 30, GREY, 1.5)
        text((b + c) / 2, y - 41, f"{gap} mm", 19, GREY, True, "middle")
    rest = row["n"] - row["blocked"] - row["unresolved"]
    items = [
        ("Single edge exceeds the limit", row["edge"], INK),
        ("Only between edges", row["between_only"], RUST),
        ("Unresolved", row["unresolved"], GREY),
        ("A feasible alignment was found", rest, TEAL),
    ]
    for j, (name, v, col) in enumerate(items):
        y = 230 + j * 76
        text(657, y, name, 19, col, True)
        text(1207, y, v, 21, col, True, "end")
        rect(657, y + 12, 550, 14, "#EDF2F4")
        rect(657, y + 12, 550 * v / row["n"], 14, col)
    line(34, 561, 1220, 561, LIGHT)
    text(
        34,
        599,
        "If every endpoint is within 20 mm of its target, any two endpoints on the same panel must be within 40 mm",
        20,
        INK,
    )
    text(
        34,
        627,
        "of their target separation. In A the gap differs by 60 mm. No translation or rotation can remove that difference.",
        20,
        INK,
    )
    return "\n".join([*svg, "</svg>", ""])


if __name__ == "__main__":
    OUT.write_bytes(render().encode())
