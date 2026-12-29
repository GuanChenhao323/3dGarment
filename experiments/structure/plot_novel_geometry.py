"""Render the two distinct tests on the 42 development graphs from aggregate counts."""

import csv

from experiments.structure.plot_corner_outcomes import INK, NOTE, PASS, ROOT

TARGET = ROOT / "paper/novel_geometry.svg"


def table(name):
    with (ROOT / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def render():
    [r] = [
        v
        for v in table("novel_realization")
        if v["arm"] == "coupled_declared" and v["stage"] == "final"
    ]
    factors = {
        v["mode"]: int(v["complete"])
        for v in table("outline_factors")
        if v["group"] == "novel"
    }
    n = int(r["n"])
    if int(r["address_cut"]) - int(r["joint"]) != int(r["address_miss"]):
        raise ValueError("Non-nested totals")
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 425" width="1000" height="425" role="img" aria-labelledby="t d">',
        '<title id="t">Sewing feasibility and panel assignment under supplied plans</title>',
        '<desc id="d">The first panel counts designs after solving. The matrix counts complete initial matches when substituting panel properties only for the assignment.</desc>',
        '<rect width="1000" height="425" fill="white"/><g font-family="Arial, Helvetica, sans-serif">',
    ]

    def text(x, y, s, color=INK, size=16, bold=False, center=False):
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{"middle" if center else "start"}" font-weight="{700 if bold else 400}">{s}</text>'
        )

    def box(x, y, w, h, c):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    text(22, 33, "What survives when the sewing plan is correct?", size=25, bold=True)
    text(
        22,
        62,
        f"{n} unfamiliar panel graphs   /   Coupled with supplied actions and declared relations",
        NOTE,
    )
    box(22, 80, 956, 1, "#cbd8df")
    text(22, 116, "A   Designs passing after solving", size=19, bold=True)
    text(520, 116, "B   Complete matches before solving", size=19, bold=True)
    box(490, 100, 1, 245, "#cbd8df")
    for i, (key, label) in enumerate(
        (
            ("address", "All intended lengths"),
            ("address_cut", "Also pass cutting"),
            ("joint", "Joint verification"),
        )
    ):
        y = 174 + 65 * i
        v = int(r[key])
        text(22, y, label)
        box(190, y - 17, 224, 21, "#e3eaef")
        box(190, y - 17, round(224 * v / n, 2), 21, PASS)
        text(426, y, str(v), size=19, bold=True)
    text(826, 153, "Normalized outline", NOTE, 16, True, True)
    text(521, 182, "Width and height", NOTE, 16, True)
    for j, label in enumerate(("Predicted", "Reference")):
        text(750 + j * 150, 182, label, NOTE, 16, False, True)
        text(523, 230 + j * 70, label)
    for i, k in enumerate(("original", "shape", "size_aspect", "size_aspect_shape")):
        v = factors[k]
        x, y = 675 + (i % 2) * 150, 195 + (i // 2) * 70
        color = ("#e6eff4", "#b4dedb", "#d4e6ec", PASS)[i]
        box(x, y, 146, 66, color)
        text(x + 73, y + 42, str(v), "white" if i == 3 else INK, 27, True, True)
    box(22, 354, 956, 1, "#cbd8df")
    text(
        22,
        381,
        f"Of the {r['address_cut']} cut-safe drawings meeting all intended lengths, {r['address_miss']} lacked a complete initial match.",
        NOTE,
    )
    text(
        22,
        406,
        "The matrix changes the panel assignment only. Edge matching uses generated coordinates in every cell.",
        NOTE,
    )
    return "\n".join(out + ["</g></svg>", ""])


if __name__ == "__main__":
    TARGET.write_text(render(), encoding="utf8", newline="\n")
