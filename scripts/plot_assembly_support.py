"""Draw fixed-height retention and convergence for the same seven references."""

from html import escape

from plot_contour_audit import INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    base = read("released_waist")
    new = read("neutral_assembly")
    if [r for r in base if r["condition"] == "original"] != [
        {k: r[k] for k in base[0]} for r in new if r["condition"] == "original"
    ]:
        raise ValueError("Changed controls")
    data = {(r["condition"], r["frame"]): r for r in base + new}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 944 342" width="944" height="342" role="img" aria-labelledby="title">',
        '<title id="title">Seven source patterns with and without early support or a body substitution</title>',
        '<rect width="944" height="342" fill="white"/>',
        '<g font-family="Arial,sans-serif">',
    ]

    def text(x, y, s, size=15, color=INK, w=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{w}" text-anchor="{anchor}">{escape(s)}</text>'
        )

    def bar(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    text(20, 33, "Does the opening stay above the hip after release?", 23, w=700)
    text(
        20,
        60,
        "Seven source patterns per row. The cloth starts in the same position in all three runs.",
        16,
        SLATE,
    )
    text(20, 102, "Body and support", 16, w=700)
    for i, name in enumerate(
        ("Frame 40", "Frame 60", "Frame 239", "Full loss", "Converged")
    ):
        text(337 + 131 * i, 102, name, 15, w=700, anchor="middle")
    for j, (key, name) in enumerate(
        (
            ("original", "Capsules, free"),
            ("released", "Capsules, support to 59"),
            ("neutral", "Neutral mesh, free"),
        )
    ):
        y = 122 + 49 * j
        if j % 2 == 0:
            bar(12, y - 5, 920, 42, "#F2F6F8")
        text(20, y + 20, name, 16)
        for i, (f, k) in enumerate(
            (
                ("40", "retained"),
                ("60", "retained"),
                ("239", "retained"),
                ("239", "whole_loss"),
                ("239", "final_converged"),
            )
        ):
            r = data[key, f]
            n = int(r[k])
            if r["completed"] != r["n"] or int(r["n"]) != 7 or not 0 <= n <= 7:
                raise ValueError("Expected seven completed trajectories")
            x = 337 + 131 * i
            for a in range(7):
                color = (
                    (TEAL if i < 3 else RUST if i == 3 else INK) if a < n else "#D8E1E7"
                )
                bar(x - 50 + 12 * a, y + 6, 10, 18, color)
            text(x + 44, y + 21, str(n), 17, w=700, anchor="middle")
    text(
        20,
        285,
        "The first three columns count openings that encircle the central axis at a mean height of at least 940 mm.",
        15,
        SLATE,
    )
    text(
        20,
        312,
        "Full loss and convergence are separate final checks. In a full loss every vertex is below 35 mm.",
        15,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/assembly_support.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
