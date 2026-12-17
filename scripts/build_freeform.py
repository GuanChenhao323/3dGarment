"""Build a compact development paper from the checked aggregate tables with ReportLab."""

import csv
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
INK = "#142939"
TEAL = "#006C69"
RUST = "#A53F24"
GRAY = "#476076"
FAINT = "#E9F5F2"
PALE = "#CFDDE2"
L, R = 52, 560
W = R - L


def read(key):
    with (ROOT / "reports" / (key + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def one(key, **match):
    found = [r for r in read(key) if all(r[k] == v for k, v in match.items())]
    if len(found) != 1:
        raise ValueError((key, match))
    return found[0]


def label(c, x, y, text, color=INK, size=9, face="Helvetica", right=False):
    c.setFillColor(HexColor(color))
    c.setFont(face, size)
    (c.drawRightString if right else c.drawString)(x, y, str(text))


def line(c, x, y, x1, y1, color=PALE, width=0.7):
    c.setLineWidth(width)
    c.setStrokeColor(HexColor(color))
    c.line(x, y, x1, y1)


def rect(c, x, y, w, h, color=FAINT):
    c.setFillColor(HexColor(color))
    c.rect(x, y, w, h, stroke=0, fill=1)


def dot(c, x, y, r, color):
    c.setFillColor(HexColor(color))
    c.circle(x, y, r, fill=1, stroke=0)


def diagram(c, y):
    x = lambda t: L + 134 + 8 * (t - 178)
    rect(c, L, y - 123, W, 119, "#F2F6F8")
    for t in (180, 198, 200, 216):
        line(c, x(t), y - 24, x(t), y - 114, RUST if t == 200 else PALE)
    label(c, L + 12, y - 19, "DONOR LENGTH", GRAY, 8, "Helvetica-Bold")
    for t in (180, 216):
        label(c, x(t) - 11, y - 19, str(t) + " mm", INK, 8)
    label(c, x(200) - 20, y - 19, "200 mm drawn", RUST, 8, "Helvetica-Bold")
    for j, (name, a, b, change) in enumerate(
        (
            ("Plain", 180, 180, "-20 mm"),
            ("Ease up to 10%", 180, 198, "-20 to -2 mm"),
            ("Gather at 1.2", 216, 216, "+16 mm"),
        )
    ):
        v = y - 42 - 30 * j
        label(c, L + 12, v - 3, name, INK, 10, "Helvetica-Bold")
        line(c, x(178), v, x(218), v)
        if b > a:
            rect(c, x(a), v - 4, x(b) - x(a), 8, "#87CEC2")
        dot(c, x(a), v, 4, TEAL)
        dot(c, x(b), v, 4, TEAL)
        dot(c, x(200), v, 3, RUST)
        label(c, R - 12, v - 3, change, TEAL, 9, "Helvetica-Bold", True)
    return y - 130


def table(c, y, headers, rows, positions, left, height=17):
    for i, row in enumerate([headers, *rows]):
        v = y - i * height
        if i == 0:
            rect(c, L, v - height, W, height, INK)
        elif i == len(rows):
            rect(c, L, v - height, W, height)
        elif i % 2 == 0:
            rect(c, L, v - height, W, height, "#F3F6F8")
        for j, (text, pos) in enumerate(zip(row, positions, strict=True)):
            face = "Helvetica-Bold" if i in (0, len(rows)) else "Helvetica"
            label(
                c,
                L + pos,
                v - height + 5,
                text,
                "#FFFFFF" if i == 0 else INK,
                8.6,
                face,
                j >= left,
            )
    return y - (len(rows) + 1) * height - 6


def relations(c, y):
    return table(
        c,
        y,
        ["Instruction", "Admissible relation", "Directed residual (mm)"],
        [
            ["Plain", "D = R", "|D - R|"],
            ["Ease", "R <= D <= (1 + c) R", "max(0, D / (1 + c) - R, R - D)"],
            ["Gather", "D = r R", "|D / r - R|"],
        ],
        [9, 130, 308],
        3,
        20,
    )


def counts(c, y):
    rows = []
    for a in ("geometry", "program"):
        for b in ("raw", "equal", "length", "procedure", "emitted"):
            if a == "geometry" and b == "emitted":
                continue
            k = a + "_" + b
            raw = b == "raw"
            row = (
                one("paired8_generation_scores", method=k, support="all")
                if raw
                else one("paired8_lookup_scores", method=k)
            )
            if row["n"] != "500":
                raise ValueError(k)
            rows.append(
                [
                    a.title(),
                    b.title(),
                    row["t2"],
                    row["strict"],
                    row["verified"],
                    "-" if raw else row["joint"],
                    *(f"{int(row[t]) / 1e6:.4f}" for t in ("iou_ppm", "f1_ppm")),
                ]
            )
    return table(
        c,
        y,
        ["Drawing", "Policy", "T2", "Strict", "Verified", "Joint", "IoU", "Stitch F1"],
        rows,
        [9, 85, 187, 239, 305, 359, 420, 498],
        2,
        15,
    )


def bounds(c, y):
    rows = []
    for a in ("geometry", "program"):
        p, q = [one("handle_designs", method=a, family=b) for b in ("native", "cubic")]
        rows.append(
            [a.title(), p["complete"], p["excluded"], p["blocked"], q["blocked"]]
        )
    return table(
        c,
        y,
        ["Drawing", "Complete", "Fixed", "Native", "Cubic"],
        rows,
        [9, 192, 296, 399, 498],
        1,
    )


def contrasts(c, y):
    x = lambda t: L + 256 + 33 * t
    for t in (-2, 0, 2, 4, 6):
        line(c, x(t), y - 2, x(t), y - 62, GRAY if t == 0 else PALE)
        label(c, x(t) - 3, y - 73, str(t), GRAY, 8)
    for i, name in enumerate(
        ("geometry_raw", "geometry_procedure", "program_equal", "program_procedure")
    ):
        args = (
            ("paired8_generation_contrasts", "program_predicted")
            if i == 0
            else ("paired8_lookup_pairs", "program_emitted")
        )
        r = one(args[0], support="all", method=args[1], control=name, metric="verified")
        d, a, b = [int(r[k]) / 1e4 for k in ("ppm", "lo_ppm", "hi_ppm")]
        v = y - i * 15 - 9
        label(c, L + 6, v - 3, "vs " + name.replace("_", " / ").title(), INK, 9)
        line(c, x(a), v, x(b), v, TEAL, 1.7)
        dot(c, x(d), v, 3.4, TEAL)
        label(c, R - 3, v - 3, f"{d:+.1f}", INK, 9, "Helvetica-Bold", True)
    return y - 81


def references(c, y):
    for i, (key, ref) in enumerate(
        (
            ("2306.03642", "GarmentCode. Programming Parametric Sewing Patterns"),
            (
                "2412.03937",
                "AIpparel. A Large Multimodal Generative Model for Digital Garments",
            ),
            (
                "2609.23548",
                "SewFusion. Tailored Generation of Topology and Panel-Level Geometry for Sewing Patterns",
            ),
            (
                "2606.29419",
                "EASE. Parametric Garment Design with Explicit and Local Ease Control",
            ),
        ),
        1,
    ):
        label(c, L, y, f"[{i}]  {ref}", GRAY, 8.1)
        label(c, R, y, "arXiv " + key, TEAL, 8.1, "Helvetica", True)
        c.linkURL("https://arxiv.org/abs/" + key, (L, y - 2, R, y + 8), relative=0)
        y -= 12
    return y


def sensitivity(c, y):
    rows = []
    for k in (
        "geometry_raw",
        "geometry_equal",
        "geometry_procedure",
        "program_equal",
        "program_procedure",
        "program_emitted",
    ):
        s = one("paired_fallback_scores", method=k)
        full = (
            one("paired8_generation_scores", support="all", method=k)
            if k == "geometry_raw"
            else one("paired8_lookup_scores", method=k)
        )
        if any(s[t] != full[t] for t in ("n", "complete", "t2", "strict")) or int(
            s["t2"]
        ) + int(s["fallback_only"]) != int(s["sensitivity"]):
            raise ValueError("Inconsistent scored cohorts")
        rows.append(
            [
                k.replace("_", " / ").title(),
                s["t2"],
                s["fallback_only"],
                s["sensitivity"],
                s["strict"],
            ]
        )
    return table(
        c,
        y,
        ["Drawing / policy", "T2", "Fallback only", "Sensitivity", "Strict"],
        rows,
        [9, 211, 307, 409, 498],
        1,
        16,
    )


def coverage(c, y):
    keys = ("neither", "uniform", "feedback", "both")
    names = (
        "Neither complete",
        "Equality alone complete",
        "Feedback alone complete",
        "Both complete",
    )
    data = [one("reversal_pairs", support=t, metric="t2") for t in keys]
    for j, (name, r) in enumerate(zip(names, data, strict=True)):
        v = y - 17 * j - 9
        lost, gain = int(r["loss"]), int(r["gain"])
        label(c, L + 4, v - 3, name, INK, 9)
        label(c, L + 168, v - 3, r["n"], GRAY, 9, "Helvetica", True)
        line(c, L + 375, v - 9, L + 375, v + 8)
        for diff, col in ((-lost, RUST), (gain, TEAL)):
            if diff:
                rect(c, L + 375 + min(0, 2.4 * diff), v - 4, abs(diff) * 2.4, 8, col)
                label(
                    c,
                    L + 375 + 2.4 * diff + (-4 if diff < 0 else 4),
                    v - 3,
                    f"{diff:+d}",
                    col,
                    9,
                    "Helvetica-Bold",
                    diff < 0,
                )
        if not (lost or gain):
            label(c, L + 380, v - 3, "0", GRAY, 9)
    return y - 75


def direction(c, y):
    for j, title in enumerate(("Same order", "Reversed order")):
        x = L + j * 260
        rect(c, x, y - 95, 248, 92, "#F2F6F8")
        label(c, x + 10, y - 18, title, INK, 9, "Helvetica-Bold")
        for i in range(5):
            a = x + 40 + i * 42
            b = x + 40 + (4 - i if j else i) * 42
            line(c, a, y - 39, b, y - 72, TEAL if a == b else RUST, 1.1)
        for i in range(5):
            a = x + 40 + i * 42
            for h in (39, 72):
                dot(c, a, y - h, 3, INK)
            label(c, a - 2, y - 32, i, GRAY, 8)
            label(c, a - 2, y - 86, i, GRAY, 8)
        for k, h in (("A", 42), ("B", 75)):
            label(c, x + 12, y - h, k, GRAY, 8, "Helvetica-Bold")
    return y - 101


def direction_table(c, y):
    rows = []
    for key, title in (
        ("incidence", "Panel graph"),
        ("oriented", "Signed order"),
        ("exact", "Exact contour"),
    ):
        a, b = [
            one("replay_sewn_inventory", support="all", level=key, reference=t)
            for t in ("common", "full")
        ]
        if a["after"] != b["before"] or a["n"] != b["n"] or a["n"] != "500":
            raise ValueError("Changed direction audit")
        rows.append([title, a["before"], a["after"], b["after"]])
    return table(
        c,
        y,
        ["Structure recovered", "Archive", "Common", "Full"],
        rows,
        [9, 253, 371, 498],
        1,
    )


ART = {
    "direction": direction,
    "direction_table": direction_table,
    "sensitivity": sensitivity,
    "coverage": coverage,
    "diagram": diagram,
    "relations": relations,
    "counts": counts,
    "contrasts": contrasts,
    "bounds": bounds,
    "references": references,
}


def para(c, y, t, size, leading, face, color, after):
    p = Paragraph(
        t,
        ParagraphStyle(
            "Text",
            fontName=face,
            fontSize=size,
            leading=leading,
            textColor=HexColor(color),
        ),
    )
    _, h = p.wrap(W, 900)
    p.drawOn(c, L, y - h)
    return y - h - after


def draw(c, page, title, blocks, scale):
    label(
        c,
        L,
        759,
        "3DGARMENT     /     CONSTRAINED SEWING PATTERNS",
        TEAL,
        8,
        "Helvetica-Bold",
    )
    label(
        c, R, 759, "DEVELOPMENT STUDY     18 DEC 2026", GRAY, 8, "Helvetica-Bold", True
    )
    line(c, L, 748, R, 748)
    y = para(c, 734, title, 26 if page == 1 else 23, 29, "Times-Bold", INK, 13)
    for t in blocks:
        if t.startswith("@"):
            y = ART[t[1:]](c, y)
        elif t.startswith("## "):
            y = para(c, y - 4, t[3:], 13, 16, "Helvetica-Bold", TEAL, 4)
        elif t.startswith(("Table ", "Figure ")):
            y = para(c, y, t, 9.2, 11.5, "Helvetica", GRAY, 9)
        else:
            y = para(c, y, t, 11.6 * scale, 15.1 * scale, "Times-Roman", INK, 7)
    line(c, L, 42, R, 42)
    label(
        c, L, 27, "Research draft    /    Reserved paired evaluation pending", GRAY, 8
    )
    label(c, R, 27, f"{page:02d}    /    06", INK, 8, "Helvetica-Bold", True)
    return y


def build():
    from io import BytesIO

    doc = BytesIO()
    c = canvas.Canvas(doc, pagesize=(612, 792), invariant=True)
    c.setTitle("What does a seam instruction add to a generated sewing pattern?")
    c.setAuthor("guanchenhao")
    source = (PAPER / "freeform.md.in").read_text(encoding="utf8")
    pages = source.strip().removeprefix("# ").split("\n# ")
    if len(pages) != 6:
        raise ValueError("Unexpected page count")
    for page, s in enumerate(pages, 1):
        title, *blocks = s.strip().split("\n\n")
        for scale in (
            1.08,
            1.04,
            1.0,
            0.98,
            0.96,
            0.94,
            0.92,
            0.90,
            0.88,
            0.86,
            0.84,
            0.82,
        ):
            trial = canvas.Canvas(BytesIO(), pagesize=(612, 792))
            if draw(trial, page, title, blocks, scale) > 47:
                break
        else:
            raise ValueError("Overflow on page " + str(page))
        print(page, scale, draw(c, page, title, blocks, scale))
        c.showPage()
    c.save()
    (PAPER / "freeform.pdf").write_bytes(doc.getvalue())


if __name__ == "__main__":
    build()
