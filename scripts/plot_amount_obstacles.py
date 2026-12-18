"""Show the conditional experiment and the remaining obstructions to execution."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    rows = {r["support"]: r for r in read("number_support")}
    sm = rows["miss"]
    runs = next(
        r
        for r in read("reachable_amount_scores")
        if r["support"] == "all" and r["method"] == "emitted"
    )
    total = int(runs["n"])
    n = int(sm["n"])
    solved = int(sm["success"])
    blocked = int(sm["blocked"])
    rest = [int(sm[k]) for k in ("residual", "t2", "rematch")]
    assert (
        sum(rest) + blocked + solved == n == int(rows["roles"]["n"]) - int(runs["full"])
    )
    assert total == 500 and rest == [1, 3, 1] and solved == 10 and blocked == 14
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="376" viewBox="0 0 1040 376" role="img" aria-labelledby="title desc">',
        '<title id="title">Can correct seam amounts rescue a generated pattern?</title>',
        '<desc id="desc">Among 29 designs with all roles correct and some amounts wrong, substituting declared amounts solves 10. Fourteen have certified geometric barriers and five fail further checks.</desc>',
        '<rect width="1040" height="376" fill="white"/><g font-family="Arial, sans-serif">',
    ]

    def label(x, y, s, size=16, color=INK, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def bar(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    label(24, 33, "Can correct seam amounts rescue a generated pattern?", 25, INK, True)
    label(
        24,
        62,
        "8B Program on 500 development images, including 32 generation failures",
        17,
        SLATE,
    )
    label(24, 110, "A   How many designs qualify?", 19, INK, True)
    label(526, 110, "B   Replace amounts on the 29 misses", 19, INK, True)
    bar(498, 92, 1, 198, "#C6D4D9")
    for i, (name, count) in enumerate(
        [
            ("Complete pairing", int(runs["complete"])),
            ("All types and donors correct", int(rows["roles"]["n"])),
            ("All amounts also correct", int(runs["full"])),
        ]
    ):
        y = 144 + 54 * i
        label(24, y, name)
        label(462, y, count, 17, INK, True, "end")
        bar(24, y + 10, 438, 10, "#E5EDF1")
        bar(24, y + 10, 438 * count / int(runs["complete"]), 10, BLUE)
    x = 526
    for count, color in [(solved, TEAL), (blocked, RUST), (sum(rest), SLATE)]:
        w = 16 * count
        bar(x, 135, w - 2, 38, color)
        label(x + w / 2 - 1, 161, count, 20, "white", True, "middle")
        x += w
    for j, (s, color) in enumerate(
        [
            ("10 pass all checks", TEAL),
            ("14 have at least one unreachable seam", RUST),
            ("5 fail later checks (1 residual, 3 T2, 1 rematch)", SLATE),
        ]
    ):
        y = 205 + j * 32
        bar(526, y - 12, 12, 12, color)
        label(549, y, s, 16, INK, j == 0)
    bar(24, 303, 992, 1, "#C6D4D9")
    label(
        24,
        334,
        "The evaluator supplies the original declarations for this diagnostic. Panel shapes start from model predictions.",
        16,
        SLATE,
    )
    label(
        24,
        359,
        "The bound allows each edge to move independently within the original 10 mm endpoint budget.",
        16,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/amount_obstacles.svg").write_bytes(figure().encode())
