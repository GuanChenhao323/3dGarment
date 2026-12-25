"""Contrast observed whole-design success with reference-assisted limits."""

from html import escape

from paper.plot_closure_transfer import GREY, INK, LIGHT, ROOT, RUST, TEAL, read

OUT = ROOT / "paper" / "panel_amounts.svg"


def render():
    arms = {
        r["arm"]: r for r in read("panel_amount_scores") if r["group"] == "separated"
    }
    a = arms["original"]
    b = arms["panel"]
    (m,) = [
        r
        for r in read("call_bound_errors")
        if (r["group"], r["arm"], r["family"]) == ("separated", "original", "meta")
    ]
    (p,) = [
        r
        for r in read("panel_amount_pairs")
        if (r["group"], r["arm"], r["control"]) == ("separated", "panel", "original")
    ]
    n, d, t = int(a["n"]), int(a["sides"]), int(a["amounts"])
    if (int(m["miss"]), int(m["directed"])) != (d - t, d) or t + int(p["gain"]) - int(
        p["loss"]
    ) != int(b["amounts"]):
        raise ValueError("Incompatible denominators")
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1380" height="510" viewBox="0 0 1380 510" role="img" aria-labelledby="title desc">',
        '<title id="title">Numerical accuracy on separated gather requests</title>',
        f'<desc id="desc">Of {n} designs, {d} have every donor correct. Panel predicts all amounts for {b["amounts"]}. Choosing values from the reference could satisfy {b["feasible"]} at those addresses.</desc>',
        '<rect width="1380" height="510" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def text(x, y, s, size=20, c=INK, bold=False, anchor="start"):
        lines.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, c):
        lines.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" fill="{c}"/>')

    def bar(x, y, w, v, total, c):
        rect(x, y - 17, w, 18, "#eaf0f2")
        rect(x, y - 17, w * v / total, 18, c)
        text(x + w + 54, y, str(v), 23, c, True, "end")

    text(32, 47, "A   Complete designs at each step", 28, INK, True)
    text(32, 85, "Original predictions on separated designs", 21, GREY)
    rect(662, 29, 2, 448, LIGHT)
    for i, (key, label) in enumerate(
        (
            ("n", "All inputs"),
            ("order", "Sewn order"),
            ("count", "Gather count"),
            ("sites", "Gather sites"),
            ("sides", "Donor sides"),
            ("amounts", "All amounts"),
        )
    ):
        y = 145 + 49 * i
        text(32, y, label, 22)
        bar(217, y, 349, int(a[key]), n, RUST if key == "amounts" else TEAL)
    text(32, 444, "Each step retains all preceding requirements.", 19, GREY)
    text(32, 474, "The last step checks every amount within 3 mm.", 19, GREY)
    text(699, 47, "B   Complete amounts on fixed donors", 28, INK, True)
    text(699, 85, f"Only the {d} designs with every donor correct", 21, GREY)
    text(699, 132, "Predictions from the image", 20, TEAL, True)
    text(699, 176, "Original", 21)
    bar(1003, 176, 282, t, d, TEAL)
    text(699, 216, "Panel model", 21)
    bar(1003, 216, 282, int(b["amounts"]), d, TEAL)
    text(699, 268, "Upper bounds using reference amounts", 20, RUST, True)
    for i, (title, v) in enumerate(
        (
            ("Join calls", t + int(m["call"])),
            ("Join calls split by pair", t + int(m["panel"])),
            ("All predicted panel pairs", int(b["feasible"])),
        )
    ):
        y = 309 + 38 * i
        text(699, y, title, 21)
        bar(1003, y, 282, v, d, RUST)
    text(
        699,
        444,
        f"Panel gained {p['gain']} design and lost {p['loss']} relative to Original.",
        19,
        GREY,
    )
    text(699, 474, "The first two bounds change only component joins.", 19, GREY)
    return "\n".join([*lines, "</g>", "</svg>", ""])


if __name__ == "__main__":
    OUT.write_text(render(), encoding="utf-8", newline="\n")
