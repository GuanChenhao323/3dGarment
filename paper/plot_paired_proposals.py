"""Count accepted and missed contributions from a second independent drawing."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
INK = "#152f42"
GRAY = "#495f6d"
COLORS = ("#245782", "#008575", "#cd7228")
ORDER = (
    ("learned", "predicted"),
    ("learned", "lookup"),
    ("learned", "equal"),
    ("direct", "lookup"),
    ("direct", "equal"),
)


def read(name):
    with (ROOT.parent / "reports" / f"two_proposal_{name}.csv").open(
        encoding="ascii"
    ) as f:
        return [r for r in csv.DictReader(f) if r["group"] == "all"]


def figure():
    data = {
        (x["family"], x["policy"]): x for x in read("union") if x["metric"] == "joint"
    }
    scores = {x["system"]: int(x["joint"]) for x in read("scores")}
    scale = 480 / max(int(x["union"]) for x in data.values())
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 440" role="img" aria-labelledby="title desc">',
        '<title id="title">What does a second generated pattern contribute?</title>',
        '<desc id="desc">The blue and green segments count joint successes selected from spatial and 8B outputs. Orange counts additional successes available only with reference knowledge.</desc>',
        '<rect width="1080" height="440" fill="#fcfcfa"/>',
    ]

    def text(x, y, t, size=16, c=INK, weight=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-family="Arial,sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{escape(str(t))}</text>'
        )

    def rect(x, y, w, h, c):
        out.append(
            f'<rect x="{x:.3f}" width="{w:.3f}" y="{y}" height="{h}" fill="{c}"/>'
        )

    text(28, 38, "What does a second generated pattern contribute?", 26, INK, 700)
    text(
        28,
        68,
        "Joint passes out of 500 images. The selector prefers the spatial drawing when both candidates pass their own checks.",
        17,
        GRAY,
    )
    for i, (x, t) in enumerate(
        zip(
            (29, 293, 547),
            (
                "Spatial drawing passes",
                "Added by selecting 8B",
                "Available from 8B but missed",
            ),
            strict=True,
        )
    ):
        rect(x, 92, 15, 15, COLORS[i])
        text(x + 22, 105, t, 16)
    for x, title in [
        (28, "Generators"),
        (214, "Rules"),
        (345, "Candidates with a Joint pass"),
        (862, "First"),
        (946, "Selected"),
        (1044, "Union"),
    ]:
        text(x, 148, title, 15, GRAY, 700, "start" if x < 850 else "end")
    for j, (family, policy) in enumerate(ORDER):
        y = 181 + 42 * j
        item = data[family, policy]
        first = int(item["spatial"])
        sel = scores[f"{family}_{policy}_spatial"]
        union = int(item["union"])
        if not first <= sel <= union or union - sel != int(item["tie_ready"]):
            raise ValueError("Unexpected losses")
        if j in (0, 3):
            text(
                28,
                y + 5,
                "Height + Program" if j == 0 else "Direct + Geometry",
                16,
                INK,
                700,
            )
        text(214, y + 5, policy.title())
        start = 345
        for n, color in zip((first, sel - first, union - sel), COLORS, strict=True):
            rect(start, y - 11, scale * n, 22, color)
            start += scale * n
        for x, n in zip((862, 946, 1044), (first, sel, union), strict=True):
            text(x, y + 6, n, 18, INK if x != 946 else COLORS[1], 700, "end")
    rect(27, 286, 1018, 1, "#bacbd1")
    text(
        28,
        392,
        "Joint requires independent 2D verification, correct instructions and compliance with the issued program.",
        16,
        GRAY,
    )
    text(
        28,
        418,
        "Union counts images where either output succeeds. It uses reference outcomes and is an upper bound.",
        16,
        GRAY,
    )
    return "\n".join([*out, "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paired_proposals.svg").write_text(figure(), encoding="utf8", newline="\n")
