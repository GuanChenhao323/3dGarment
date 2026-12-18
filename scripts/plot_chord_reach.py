"""Separate reference-assisted geometric reach from actual predicted-rule verification."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    curves = [v for v in read("gather_chord_union") if v["support"] == "all"]
    predicted = {
        v["stage"]: v
        for v in read("predicted_chord_scores")
        if v["arm"] == "E" and v["support"] == "nonmodal"
    }
    values = {
        v["mask"]: v
        for v in read("chord_exchange_scores")
        if v["arm"] == "E" and v["cap"] == "20"
    }
    total = int(curves[0]["n"])
    hit = int(curves[0]["any_complete"])
    num = int(values["base"]["n"])
    assert all(int(x["complete"]) == num for x in predicted.values())
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="820" viewBox="0 0 1100 820" role="img" aria-labelledby="title desc">',
        '<title id="title">What limits the recovery of nonmodal gathers?</title>',
        '<desc id="desc">A correspondence ceiling on development designs, union of successes with correct requests, actual Program results and interventions on complete Program drawings.</desc>',
        '<rect width="1100" height="820" fill="white"/><g font-family="Arial, sans-serif">',
    ]

    def label(x, y, s, size=16, c=INK, b=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def line(x, y, x2, col, w=1):
        svg.append(
            f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y}" stroke="{col}" stroke-width="{w}"/>'
        )

    def bar(x, y, w, n, limit, color):
        line(x, y, x + w, "#E5EDF2", 14)
        line(x, y, x + w * n / limit, color, 14)

    label(24, 40, "Which gather errors can a solver repair?", 28, INK, True)
    label(
        24,
        74,
        f"{total} development images with at least one reference gather ratio other than 1.1",
        18,
        SLATE,
    )
    split = 25 + 1050 * hit / total
    line(25, 114, split, BLUE, 36)
    line(split, 114, 1075, "#DDE7EE", 36)
    label(37, 120, f"{hit} complete", 17, "white", True)
    label(
        split + 17,
        120,
        f"{total - hit} images with no complete match from either generator",
        17,
        INK,
        True,
    )
    label(24, 164, "A    Correct instructions on every matched seam", 19, BLUE, True)
    label(
        24,
        192,
        f"Among the {hit} images, count a success if either drawing passes. Only this diagnostic uses the reference to choose.",
        16,
        SLATE,
    )
    for i, (name, n) in enumerate(
        [
            ("Original, 10 mm", int(curves[0]["old"])),
            *((f"New, {v['cap']} mm", int(v["witness_verified"])) for v in curves),
        ]
    ):
        y = 224 + 31 * i
        label(25, y + 5, name)
        bar(201, y, 758, n, hit, SLATE if not i else BLUE)
        label(1066, y + 6, f"{n} / {hit}", 17, INK, True, "end")
    line(25, 375, 1075, "#C0D2DF", 2)
    label(24, 408, "B    Program executing its own instructions", 19, TEAL, True)
    label(
        24,
        435,
        "All 303 attempts count. Self-check requires a valid cut and satisfaction of the proposed operations.",
        16,
        SLATE,
    )
    for x, v in [
        (25, "Solver"),
        (385, "Self-check"),
        (570, "T2"),
        (744, "Complete"),
        (890, "Verified"),
        (1065, "Joint"),
    ]:
        label(x, 468, v, 16, SLATE, True, "start" if x == 25 else "end")
    for i, (k, title) in enumerate(
        [
            ("local10", "Local, 10 mm"),
            ("cone10", "With chords, 10 mm"),
            ("local20", "Local, 20 mm"),
            ("cone20", "With chords, 20 mm"),
        ]
    ):
        y = 498 + 27 * i
        label(25, y, title)
        for x, m in [
            (385, "accepted"),
            (570, "t2"),
            (744, "complete"),
            (890, "verified"),
            (1065, "joint"),
        ]:
            label(
                x,
                y,
                predicted[k][m],
                17,
                TEAL if m == "accepted" else RUST if m == "verified" else INK,
                m in ("accepted", "verified"),
                "end",
            )
    line(25, 602, 1075, "#C0D2DF", 2)
    label(
        24,
        635,
        "C    Correcting selected instructions before the chord solve",
        19,
        BLUE,
        True,
    )
    label(
        24,
        663,
        f"Reference interventions on {num} complete Program drawings at 20 mm. No local fallback.",
        16,
        SLATE,
    )
    for i, (m, h) in enumerate(
        [
            ("base", "Predicted"),
            ("TD", "Correct roles"),
            ("V", "Correct values"),
            ("TDV", "Correct all"),
        ]
    ):
        x = 26 + 267 * i
        label(x, 700, h, 16, INK, True)
        n = int(values[m]["verified"])
        bar(x, 723, 166, n, num, BLUE)
        label(x + 238, 729, f"{n} / {num}", 16, INK, True, "end")
    label(
        25,
        769,
        "Roles correct wrong types and donor sides. Values correct amounts only where the type already agrees.",
        16,
        SLATE,
    )
    label(
        25,
        796,
        "Verification checks the reference requests and a stable match after redrawing. Joint also requires full instruction recovery.",
        16,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/chord_reach.svg").write_bytes(figure().encode())
