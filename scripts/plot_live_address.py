"""Draw address coverage and verified design counts from public aggregates."""

import csv
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    with (ROOT / "reports" / (name + ".csv")).open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def render():
    names = {
        "plain": "Original",
        "rounds": "Rounds",
        "recent": "Recent",
        "family": "Family loss",
    }
    order = {
        (r["method"], r["policy"]): r
        for r in read("live_address_500") + read("action_family_500")
        if r["support"] == "total"
    }
    scores = {
        (r["method"], r["policy"], r["subset"]): r
        for r in read("live_address_populations")
    }
    ink = "#183344"
    dim = "#536876"
    green = "#00776c"
    red = "#a44520"
    text = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1030 398" width="1030" height="398" role="img"><title>Graph coverage and verified designs on 500 development images</title><rect width="1030" height="398" fill="white"/><g font-family="Arial,sans-serif">'
    ]

    def label(x, y, s, size=16, color=ink, bold=False):
        text.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}">{s}</text>'
        )

    label(22, 34, "From candidate sewing graphs to verified drawings", 24, ink, True)
    label(
        22,
        62,
        "Counts include rejected generations. All four decoders use the same 500 development images.",
        16,
        dim,
    )
    label(22, 102, "Decoder", 17, ink, True)
    label(185, 102, "Exact topology", 17, ink, True)
    label(584, 102, "Verified drawings", 17, ink, True)
    label(185, 126, "Selected / available among eight", 15, dim)
    label(584, 126, "Equality on Free / predicted rules on Late", 15, dim)
    for i, (m, title) in enumerate(names.items()):
        y = 168 + i * 47
        label(22, y, title, 17)
        for x, values, unit, col in (
            (185, [int(order[m, k]["exact"]) for k in ("mean", "any")], 1.0, green),
            (
                584,
                [int(scores[m, k, "all"]["verified"]) for k in ("free_eq", "late")],
                2.35,
                red,
            ),
        ):
            for j, v in enumerate(values):
                text.append(
                    f'<rect x="{x}" y="{y - 17 + j * 12}" width="{v * unit}" height="9" rx="2" fill="{col}" opacity="{1 if j == 0 else 0.56}"/>'
                )
            label(x + 284, y, " / ".join(map(str, values)), 16, col, True)
    label(
        22,
        356,
        "The top bar in each pair shows the first listed count. Each chart has its own scale.",
        15,
        dim,
    )
    label(
        22,
        380,
        "Having an exact graph in the candidate set does not guarantee a complete geometric match.",
        15,
        dim,
    )
    text.append("</g></svg>")
    data = "\n".join(text) + "\n"
    ElementTree.fromstring(data)
    return data


if __name__ == "__main__":
    (ROOT / "paper/live_address.svg").write_bytes(render().encode("utf8"))
