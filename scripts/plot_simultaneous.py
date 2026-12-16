"""Draw the fixed-address diagnostic from released aggregate counts."""

import csv
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1]
INK = "#142f45"
SUB = "#455e6d"
COLD = "#00756e"
HOT = "#ad4724"
FAINT = "#dce7ee"


def read(tag):
    with (ROOT / "reports" / ("simultaneous_" + tag + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [r for r in csv.DictReader(f) if r["support"] == "all"]


def figure():
    rows = {r["method"]: r for r in read("pinned_scores") if r["metric"] == "final"}
    counts = {
        r["metric"]: r for r in read("conflict_types") if r["method"] == "separate"
    }
    d = rows["joint_separate"]
    assert (
        int(d["ref_over"]) == sum(int(r["errors"]) for r in counts.values())
        and counts["other"]["errors"] == "0"
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="490" viewBox="0 0 1120 490">',
        "<title>Executing the requested seam program and matching reference intent</title>",
        '<rect width="1120" height="490" fill="white"/>',
    ]

    def text(x, y, msg, size=16, color=INK, b=False):
        weight = 700 if b else 400
        out.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-family="Arial, sans-serif" font-weight="{weight}">{escape(str(msg))}</text>'
        )

    def rect(x, y, w, h, c):
        out.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{c}"/>'
        )

    text(
        30,
        44,
        "Executing every predicted instruction leaves most reference errors intact",
        27,
        INK,
        True,
    )
    text(
        30,
        77,
        "Separate readout on 500 development images. Both decoders accept 485 drawings and reject the same 15.",
        17,
        SUB,
    )
    rect(30, 98, 1060, 1, FAINT)
    text(30, 135, "A    Final violations above 3 mm", 20, INK, True)
    for j, (f, n, title) in enumerate(
        (
            ("own_over", "requests", "Model requests"),
            ("ref_over", "pinned", "Fixed reference matches"),
        )
    ):
        y = 177 + 123 * j
        text(
            30, y, title + "   /   " + format(int(d[n]), ",") + " seams", 16, SUB, True
        )
        for i, (tag, name, c) in enumerate(
            (("two", "Two-pass", SUB), ("joint", "Simultaneous", COLD))
        ):
            v = int(rows[tag + "_separate"][f])
            yy = y + 16 + 34 * i
            text(30, yy + 15, name)
            rect(158, yy, 292, 18, FAINT)
            rect(158, yy, v * 0.292, 18, c)
            text(460, yy + 15, v, 16, c, True)
    rect(526, 119, 1, 277, FAINT)
    text(551, 135, "B    Why the reference still fails", 20, INK, True)
    for j, (c, desc) in enumerate(
        ((FAINT, "All violations"), (HOT, "Need over 10% shortening"))
    ):
        x = 551 + 167 * j
        rect(x, 160, 14, 14, c)
        text(x + 22, 173, desc, 15, SUB)
    for i, (k, label) in enumerate(
        (
            ("amount", "Wrong ratio"),
            ("missed", "Missed gather"),
            ("extra", "Extra gather"),
            ("direction", "Wrong side"),
        )
    ):
        y = 200 + i * 49
        a, b = (int(counts[k][v]) for v in ("errors", "over_10"))
        text(551, y + 17, label)
        rect(694, y, a * 0.46, 21, FAINT)
        rect(694, y, b * 0.46, 21, HOT)
        text(706 + a * 0.46, y + 17, f"{b} / {a}", 16, INK, True)
    rect(30, 410, 1060, 1, FAINT)
    text(
        30,
        442,
        "To meet both sets of instructions, 862 of 977 violations require shortening at least one side by more than 10%.",
        17,
        INK,
        True,
    )
    text(
        30,
        470,
        "The bound permits unlimited extension and ignores panel closure. Reference addresses remain fixed throughout this comparison.",
        15,
        SUB,
    )
    return "\n".join([*out, "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "simultaneous.svg").write_bytes(figure().encode("utf8"))
