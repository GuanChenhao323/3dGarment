"""Generate the topology and command support comparison from released aggregates."""

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

from plot_projection_outcomes import BROWN, INK, MUTED, SKY, TEAL, read

OUTPUT = Path(__file__).resolve().parents[1] / "paper/contact_interventions.svg"


def render():
    a = next(
        r for r in read("both_scores") if r["group"] == "novel" and r["arm"] == "joint"
    )
    z = {r["arm"]: r for r in read("supplied_instructions") if r["group"] == "novel"}
    rows = [
        a,
        *[
            r
            for k in ("names", "external", "graph")
            for r in read("supplied_connectivity")
            if r["group"] == "novel" and r["arm"] == k + "_joint"
        ],
    ]
    g = z["graph_joint_operations"]
    mode = z["graph_joint_mode"]
    assert len(rows) == 4 and all(r["n"] == 42 for r in rows)
    assert rows[-1]["oriented"] == g["selected_signed"] == mode["selected_signed"]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="590" viewBox="0 0 1440 590" role="img" aria-labelledby="title desc">',
        '<title id="title">From panel contacts to directed seam instructions</title>',
        '<desc id="desc">With the graph supplied, Joint recovers 25 signed orders on 42 unfamiliar designs. Of those, 21 admit the required roles and only three emit them.</desc>',
        '<rect width="1440" height="590" fill="white"/><g font-family="Arial, DejaVu Sans, sans-serif">',
    ]

    def label(x, y, v, size=21, c=INK, w=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{escape(str(v))}</text>'
        )

    def rect(x, y, w, h, c):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(34, 42, "A   Supplying panel connections", 28, INK, 700)
    label(759, 42, "B   Holding the recovered edges fixed", 28, INK, 700)
    label(34, 83, "Joint reader on 42 unfamiliar panel graphs", 21, MUTED)
    label(759, 83, "Among the 25 signed matches with the graph supplied", 21, MUTED)
    rect(725, 20, 2, 468, "#D3DEE3")
    rect(34, 118, 18, 14, SKY)
    label(61, 132, "Correct multigraph", 20)
    rect(309, 118, 18, 14, TEAL)
    label(336, 132, "Correct signed order", 20)

    def bar(x, y, value, unit, n, color):
        rect(x, y - 15, n * unit, 16, "#E6EDF1")
        if value:
            rect(x, y - 15, value * unit, 16, color)
        label(x + n * unit + 44, y, value, 21, INK, 700, "end")

    for i, (name, r) in enumerate(
        zip(
            (
                "Image alone",
                "+ Panel names",
                "+ External contacts",
                "+ All stitch counts",
            ),
            rows,
            strict=True,
        )
    ):
        y = 190 + 83 * i
        label(34, y + 15, name, 21, INK, 600)
        bar(286, y, r["incidence"], 8.3, 42, SKY)
        bar(286, y + 28, r["oriented"], 8.3, 42, TEAL)
    label(759, 132, "All seam types and donor sides correct", 21, INK, 700)
    for i, (name, v, color) in enumerate(
        (
            ("Image prediction", g["selected_donor"], TEAL),
            ("Training mode", mode["selected_donor"], SKY),
            ("Best available roles", g["available_donor"], BROWN),
        )
    ):
        y = 188 + 53 * i
        label(759, y, name, 21)
        bar(1050, y, v, 12, 25, color)
    label(759, 357, "All roles and numerical targets correct", 21, INK, 700)
    for i, (name, v) in enumerate(
        (
            ("Best fixed medians", g["available_median"]),
            ("Best shared scales", g["available_shared"]),
        )
    ):
        y = 410 + 53 * i
        label(759, y, name, 21)
        bar(1050, y, v, 12, 25, BROWN)
    rect(34, 498, 1360, 2, "#D3DEE3")
    label(
        34,
        534,
        "Each row in A adds reference information. Only the first row uses the image alone.",
        21,
        MUTED,
    )
    label(
        34,
        566,
        "Brown bars give reference-assisted limits at fixed addresses. All counts precede coordinate generation.",
        21,
        MUTED,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    content = render()
    if p.parse_args().check:
        if OUTPUT.read_text(encoding="utf8") != content:
            raise SystemExit("Changed plot")
    else:
        OUTPUT.write_text(content, encoding="utf8", newline="\n")
