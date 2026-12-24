"""Plot attrition and conditional upper bounds directly from the archived counts."""

from html import escape

from paper.plot_closure_transfer import GREY, INK, LIGHT, ROOT, RUST, TEAL, read

OUT = ROOT / "paper" / "fixed_commands.svg"


def render():
    data = {
        r["arm"]: r
        for r in read("fixed_command_counts")
        if r["reader"] in ("least_E", "full_G")
    }
    options = {r["arm"]: r for r in read("fixed_command_options")}
    x = [("program", "Program", TEAL), ("geometry", "Geometry", RUST)]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="638" viewBox="0 0 1240 638" role="img" aria-labelledby="t d">',
        '<title id="t">Where do the two generators lose Joint successes?</title>',
        '<desc id="d">Of 500 images, 126 Program and 141 Geometry drawings have complete matches. With fixed commands the length upper bounds are 64 and 68. Program already achieves its bound.</desc>',
        '<rect width="100%" height="100%" fill="white"/>',
    ]

    def text(x, y, s, size=19, color=INK, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    text(32, 43, "Which failures can a better solver address?", 31, INK, True)
    text(
        32,
        78,
        "500 development images per generator   /   Original stitch correspondence   /   10 mm vertex budget",
        21,
        GREY,
    )
    text(32, 134, "A    Surviving drawings", 23, INK, True)
    text(648, 134, "B    Upper bounds by intervention", 23, INK, True)
    rect(617, 114, 1, 402, LIGHT)
    for k, (_, name, color) in enumerate(x):
        rect(849 + 178 * k, 28, 17, 17, color)
        text(875 + 178 * k, 44, name, 20, color, True)
    stages = [
        ("complete", "Complete match"),
        ("role", "Correct roles"),
        ("correct", "Correct numbers too"),
        ("possible", "Feasible length boxes"),
        ("joint", "Observed Joint"),
    ]
    bounds = [
        ("joint", "Observed Joint"),
        ("possible", "Change solver only"),
        ("select", "Choose either reader"),
        ("numbers", "Perfect numbers"),
        ("reference", "Perfect instructions"),
    ]
    for j, (arm, _, color) in enumerate(x):
        row = data[arm]
        if row["n"] != "500" or row["joint"] != options[arm]["primary_joint"]:
            raise ValueError("Different sets")
        for i, (key, label) in enumerate(stages):
            y = 201 + 68 * i
            n = int(row[key])
            if j == 0:
                text(32, y + 6, label)
            y += j * 21 - 20
            rect(238, y, n * 2.12, 16, color)
            text(247 + n * 2.12, y + 14, n, 18, color, True)
        for i, (key, label) in enumerate(bounds):
            y = 201 + 68 * i
            n = int((row if key in row else options[arm])[key])
            if j == 0:
                text(648, y + 6, label)
            y += j * 21 - 20
            rect(858, y, n * 2.12, 16, color)
            text(867 + n * 2.12, y + 14, n, 18, color, True)
    rect(32, 525, 1176, 1, LIGHT)
    text(
        32,
        559,
        "A   Each row requires all previous checks. The independent length boxes ignore coupling at shared vertices.",
        19,
        GREY,
    )
    text(
        32,
        593,
        "B   Each bound uses the original drawing. Reader choice may differ per seam. Perfect numbers retain predicted roles.",
        19,
        GREY,
    )
    return "\n".join([*svg, "</svg>", ""])


if __name__ == "__main__":
    OUT.write_bytes(render().encode())
