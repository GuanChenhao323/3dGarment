"""Draw 8B T2 differences on the registered grid from public summaries."""

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
INK = "#153446"
GRAY = "#405c6c"
TEAL = "#006b63"
RUST = "#a34418"
M = 1000000
LEVELS = (0, 500000, 700000, 800000, 900000, M)
CONTROLS = (
    ("geometry_raw", "Raw Geometry"),
    ("geometry_procedure", "Geometry + lookup"),
    ("program_procedure", "Program + lookup"),
)


def rows(name):
    with (HERE.parent / "reports" / (name + ".csv")).open(encoding="ascii") as f:
        return [r for r in csv.DictReader(f) if r["criterion"] == "t2"]


def signed(v):
    return ("+" if v > 0 else "−" if v < 0 else "") + str(abs(v))


def draw():
    cells = {
        (r["control"], int(r["iou"]), int(r["f1"])): int(r["gain"]) - int(r["loss"])
        for r in rows("fidelity_grid")
    }
    summary = {r["control"]: r for r in rows("fidelity_survival")}
    xml = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="518" viewBox="0 0 1110 518" role="img" aria-labelledby="title description">',
        '<title id="title">Requiring seam success and design fidelity together</title>',
        '<desc id="description">Each cell counts extra T2 passes by Program with emitted commands after both fidelity filters, on the same 500 development images. The exact ranges include thresholds between grid points.</desc>',
        '<rect width="1110" height="518" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def label(x, y, t, size=16, c=INK, b=False, anchor="start"):
        xml.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if b else 400}" text-anchor="{anchor}" fill="{c}">{t}</text>'
        )

    label(
        20,
        33,
        "How many more designs pass both T2 and the fidelity filters?",
        25,
        INK,
        True,
    )
    label(
        20,
        63,
        "Program with emitted commands minus each control, on the same 500 development images.",
        18,
        GRAY,
    )
    label(
        20,
        91,
        "Rows give minimum stitch F1. Columns give minimum panel IoU. Both include the threshold.",
        16,
        GRAY,
    )
    for col, (k, name) in enumerate(CONTROLS):
        x = 64 + col * 358
        label(x + 141, 130, name, 19, INK, True, "middle")
        for i, t in enumerate(LEVELS):
            label(x + i * 47 + 23, 159, f"{t / M:.1f}", 15, GRAY, False, "middle")
        for j, t in enumerate(reversed(LEVELS)):
            y = 169 + 35 * j
            label(x - 9, y + 22, f"{t / M:.1f}", 15, GRAY, False, "end")
            for i, u in enumerate(LEVELS):
                v = cells[k, u, t]
                bg, fg = (
                    ("#edf1f3", GRAY)
                    if not v
                    else ((TEAL, "#ffffff") if v >= 10 else ("#c5e9df", TEAL))
                    if v > 0
                    else ("#ffe1ce", RUST)
                )
                xml.append(
                    f'<rect x="{x + 47 * i}" y="{y}" width="45" height="33" fill="{bg}"/>'
                )
                label(x + 47 * i + 22.5, y + 22, signed(v), 17, fg, True, "middle")
        r = summary[k]
        label(
            x + 141,
            415,
            "Exact range    " + signed(int(r["min"])) + " to " + signed(int(r["max"])),
            17,
            INK,
            True,
            "middle",
        )
        label(
            x + 141,
            442,
            f"Program ahead on {100 * int(r['positive_area']) / M**2:.1f}% of area",
            16,
            GRAY,
            False,
            "middle",
        )
    xml.append('<line x1="20" y1="462" x2="1090" y2="462" stroke="#bdcbd0"/>')
    label(
        20,
        493,
        "Ranges and areas use all threshold pairs, including those between displayed values. Area weights both axes uniformly.",
        16,
        GRAY,
    )
    return "\n".join([*xml, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (HERE / "fidelity_survival.svg").write_text(draw(), encoding="utf8", newline="\n")
