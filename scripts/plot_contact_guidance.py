"""Paired design changes, from selected contacts to checked drawings."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
INK = "#142e43"
SLATE = "#4c6575"
GREEN = "#027769"
RUST = "#b45035"


def read(name):
    with (ROOT / "reports" / (name + ".csv")).open(newline="", encoding="utf-8") as f:
        return [x for x in csv.DictReader(f) if x["support"] == "all"]


def render():
    plans = {r["method"]: r for r in read("guided_contact_plans")}
    outcomes = {
        r["stage"]: r
        for r in read("contact_selection_execution")
        if r["method"] == "learned"
    }
    graphs = {
        r["metric"]: r
        for r in read("guided_contact_contrasts")
        if r["control"] == "original"
    }
    checks = {
        r["metric"]: r
        for r in read("contact_selection_effects")
        if r["method"] == "learned"
        and r["control"] == "original"
        and r["stage"] == "guided"
    }
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="412" viewBox="0 0 1024 412" role="img" aria-labelledby="t d">',
        '<title id="t">Where contact guidance changes the result</title>',
        '<desc id="d">Twelve panel graphs gained and two lost. Four garments gained independent verification and two lost. Full rule recovery with verification stays at 41.</desc>',
        '<g font-family="Arial,sans-serif">',
    ]

    def rect(x, y, w, h, color):
        parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    def text(x, y, v, size=16, color=INK, weight=400, anchor="start"):
        parts.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(str(v))}</text>'
        )

    rect(0, 0, 1024, 412, "white")
    text(
        20,
        35,
        "What changes when image predictions guide seam selection?",
        23,
        weight=700,
    )
    text(
        20,
        64,
        "Paired outcomes on 388 images. Each bar counts designs that changed status on that row.",
        16,
        SLATE,
    )
    for x, label in (
        (390, "Original"),
        (483, "Guided"),
        (616, "Lost"),
        (825, "Gained"),
        (970, "Net"),
    ):
        text(x, 105, label, 16, SLATE, 700, "middle")
    rect(20, 115, 978, 1, "#d2dee1")
    keys = (
        ("Count correct", "count"),
        ("Contact graph correct", "graph"),
        ("Exact signed graph", "signed"),
        ("Complete seam matching", "complete"),
        ("Independently verified", "verified"),
        ("Verified with full rule recovery¹", "self_joint"),
    )
    for j, (label, k) in enumerate(keys):
        y = 143 + 39 * j
        if j % 2:
            rect(20, y - 23, 978, 37, "#f4f7f8")
        source, change = (plans, graphs) if j < 3 else (outcomes, checks)
        loss, gain = [int(change[k][f]) for f in ("loss", "gain")]
        text(26, y, label, 17, INK, 700 if j in (1, 5) else 400)
        for x, m in ((390, "original"), (483, "guided")):
            text(x, y, source[m][k], 17, INK, 400, "middle")
        for sign, v, color in ((-1, loss, RUST), (1, gain, GREEN)):
            w = v * 14
            rect(674 - (w if sign == -1 else 0), y - 14, w, 16, color)
            text(
                674 + sign * (w + 10),
                y,
                v,
                16,
                color,
                700,
                "end" if sign == -1 else "start",
            )
        text(
            970, y, f"{gain - loss:+d}" if gain != loss else "0", 17, INK, 700, "middle"
        )
    rect(673, 119, 2, 231, "#9cb0bd")
    text(
        20,
        376,
        "¹ Requires full rule recovery and satisfaction of every predicted request on the final coordinates.",
        15,
        SLATE,
    )
    text(
        20,
        398,
        "The last three rows use early closure with predicted rules. Complete matching does not require exact signed topology.",
        15,
        SLATE,
    )
    return "\n".join([*parts, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/contact_guidance.svg").write_bytes(render().encode("utf8"))
