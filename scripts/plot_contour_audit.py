"""Draw two different partitions without treating reference feasibility as verification."""

import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INK = "#153045"
TEAL = "#007B72"
RUST = "#AE411D"
SLATE = "#516777"
BLUE = "#246298"


def read(name):
    with (ROOT / "reports" / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


def figure():
    c = {r["support"]: int(r["n"]) for r in read("beam_contact_coverage")}
    b = {
        r["method"]: r for r in read("contour_orbit_bounds") if r["support"] == "other"
    }
    d = [r for r in read("contour_orbits") if r["support"] == "other"]
    assert len(d) == 3 and all(int(r["robust"]) == 0 for r in d)
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 349" width="980" height="349" role="img" aria-labelledby="title">',
        '<title id="title">Failure analysis of learned contact plans and reference feasibility on nonmodal gathers</title>',
        '<rect width="980" height="349" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, s, size=15, col=INK, w=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, col):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}"/>')

    label(16, 30, "A   Why did correspondence fail?", 20, INK, 700)
    label(16, 58, "251 incomplete learned drawings out of 388 inputs", 15, SLATE)
    labels = [
        ("short", "Too few seams"),
        ("long", "Too many seams"),
        ("links", "Wrong panel links"),
        ("address", "Unresolved edges"),
    ]
    assert sum(c[k] for k, _ in labels) == c["incomplete"] == 251
    for j, (k, s) in enumerate(labels):
        y = 100 + 45 * j
        label(16, y, s)
        width = round(216 * c[k] / max(c[t] for t, _ in labels))
        col = RUST if j < 3 else BLUE
        rect(164, y - 16, width, 20, col)
        label(174 + width, y, c[k], 16, col, 700)
    rect(449, 20, 1, 303, "#d9e2eb")
    label(473, 30, "B   Can the same drawing be solved?", 20, INK, 700)
    label(473, 58, "51 exact graphs with a nonmodal gather, 10 mm budget", 15, SLATE)
    for j, (k, s) in enumerate(
        [("equal", "Equality"), ("table", "Lookup"), ("learned", "Learned")]
    ):
        y = 101 + 46 * j
        label(473, y, s)
        x = 562
        for field, col in zip(
            ("within", "single_block", "joint_only"), (TEAL, RUST, INK), strict=True
        ):
            n = int(b[k][field])
            rect(x, y - 19, 7 * n, 26, col)
            if n >= 4:
                label(x + 3.5 * n, y, n, 15, "white", 700, "middle")
            else:
                label(930, y, n, 15, INK, 700)
            x += 7 * n
        assert x == 919
    for x, s, col in [
        (473, "Feasible", TEAL),
        (592, "Single seam blocks", RUST),
        (786, "Joint failure only", INK),
    ]:
        rect(x, 230, 12, 12, col)
        label(x + 18, 241, s, 14)
    label(
        16, 292, "192 failures are forced by seam counts or panel links.", 15, INK, 700
    )
    label(
        16, 316, "The other 59 still require an address and geometry check.", 14, SLATE
    )
    label(473, 292, "All three blind policies scored 0/51 on this check.", 15, INK, 700)
    label(
        473,
        316,
        "Feasibility uses reference declarations across all valid mappings.",
        14,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/contour_audit.svg").write_bytes(figure().encode())
