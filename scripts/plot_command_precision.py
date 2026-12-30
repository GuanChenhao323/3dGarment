"""Generate the directed role and number comparison from released aggregates."""

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

from plot_projection_outcomes import BROWN, INK, MUTED, SKY, TEAL, read

OUTPUT = Path(__file__).resolve().parents[1] / "paper/command_precision.svg"


def render():
    def series(filename):
        return {r["arm"]: r for r in read(filename) if r["group"] == "all"}

    state = series("command_state_scores")
    local = series("local_command_scores")
    scale = series("scale_set_scores")
    base = scale["median"]
    assert all(state["aligned"][j] == base[j] for j in ("n", "signed", "donor", "full"))
    assert base["n"] == 500
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="638" viewBox="0 0 1440 638" role="img" aria-labelledby="title desc">',
        '<title id="title">Recovering roles and choosing numbers</title>',
        '<desc id="desc">On the same 500 images, role gains are larger than gains in complete numerical programs. The reference-assisted bounds use fixed Aligned roles.</desc>',
        '<rect width="1440" height="638" fill="white"/><g font-family="Arial, DejaVu Sans, sans-serif">',
    ]

    def label(x, y, v, size=21, c=INK, w=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{escape(str(v))}</text>'
        )

    def rect(x, y, w, h, c):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def bar(x, y, value, c):
        assert 0 <= value <= 250
        rect(x, y - 16, 370, 16, "#E9EFF2")
        rect(x, y - 16, value * 1.48, 16, c)
        label(x + 422, y, value, 21, INK, 700, "end")

    label(36, 45, "A   Choosing the operation and donor", 28, INK, 700)
    label(760, 45, "B   Choosing amounts with roles fixed", 28, INK, 700)
    label(36, 86, "Each reader uses the same 500 image-generated plans.", 21, MUTED)
    label(760, 86, "Aligned supplies the roles in every row.", 21, MUTED)
    rect(720, 20, 2, 492, "#D3DEE3")
    rect(36, 120, 18, 16, SKY)
    label(64, 135, "All directed roles", 20)
    rect(305, 120, 18, 16, TEAL)
    label(334, 135, "Also all numerical values", 20)
    for i, (k, r) in enumerate(
        (
            ("Emitted", state["emitted"]),
            ("Aligned", state["aligned"]),
            ("Independent", state["independent"]),
            ("Shared", state["shared"]),
            ("Shared + local", local["visible"]),
        )
    ):
        y = 187 + i * 70
        label(36, y + 13, k, 21, INK, 600)
        bar(236, y, r["donor"], SKY)
        bar(236, y + 27, r["full"], TEAL)
    label(760, 135, "Complete numerical programs", 21, INK, 700)
    for i, (name, k) in enumerate(
        (
            ("Median", "median"),
            ("Frequency", "frequency"),
            ("Independent", "independent"),
            ("Marginal", "marginal"),
            ("Joint", "joint"),
        )
    ):
        y = 182 + i * 42
        label(760, y, name, 21, INK, 600)
        bar(963, y, scale[k]["full"], TEAL)
    label(760, 401, "Reference-assisted limits", 21, BROWN, 700)
    for i, (name, v) in enumerate(
        (("Five bits", base["grid"]), ("Continuous", base["continuous"]))
    ):
        y = 449 + 42 * i
        label(760, y, name, 21, INK, 600)
        bar(963, y, v, BROWN)
    rect(36, 527, 1362, 2, "#D3DEE3")
    label(
        36,
        568,
        "Bars show successful designs on a common 0–250 scale. Each design must satisfy all of its instructions.",
        21,
        MUTED,
    )
    label(
        36,
        604,
        "The two limits allow one scale per bundle and use the reference to select values. All scores precede projection.",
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
