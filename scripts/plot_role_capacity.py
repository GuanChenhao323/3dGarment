"""Show the overlap of instruction errors and geometry failures on the same drawings."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL


def figure():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="612" viewBox="0 0 1100 612" role="img" aria-labelledby="title desc">',
        '<title id="title">Can the drawing carry the requested seam lengths?</title>',
        '<desc id="desc">The role reader is checked on generated drawings. A matrix separates full instruction agreement from feasibility of the reference lengths.</desc>',
        '<rect width="1100" height="612" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, t, s=17, c=INK, b=False, align="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{s}" font-weight="{700 if b else 400}" fill="{c}">{escape(str(t))}</text>'
        )

    def rect(x, y, w, h, fill):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{fill}"/>')

    def center(x, y, t, s=17, c=INK, b=False):
        label(x, y, t, s, c, b, "middle")

    def row(key):
        return one("capacity_funnel", group=key, method="program")

    z = row("all")
    a = one("capacity_limits", group="all")
    assert z["conflict"] == 0 and z["complete"] == a["feasible"] + z["blocked"]
    label(27, 39, "Can the drawing carry the requested seam lengths?", 26, INK, True)
    label(
        27,
        71,
        "Program on 500 image-generated patterns. Each vertex can move up to 10 mm in L1 distance.",
        18,
        SLATE,
    )
    rect(25, 93, 1050, 1, "#CFDAE1")
    label(27, 128, "Structure of the raw drawing", 20, INK, True)
    cols = [
        ("n", "Designs"),
        ("complete", "All seams matched"),
        ("full", "All instructions"),
        ("executed", "Executed"),
        ("joint", "Joint"),
    ]
    for x, (_, name) in zip((374, 566, 753, 920, 1035), cols, strict=True):
        label(x, 162, name, 17, SLATE, True, "end")
    for i, (key, name) in enumerate(
        [
            ("wrong_graph", "Different panel graph"),
            ("graph_only", "Graph only"),
            ("exact", "Exact signed contour"),
            ("all", "All drawings"),
        ]
    ):
        v = row(key)
        y = 197 + i * 34
        if i == 3:
            rect(25, y - 23, 1050, 31, "#EEF4F7")
        label(32, y, name, 17, INK, i == 3)
        for x, (k, _) in zip((374, 566, 753, 920, 1035), cols, strict=True):
            label(
                x,
                y,
                v[k],
                18,
                TEAL if k == "joint" else INK,
                i == 3 or k == "joint",
                "end",
            )
    label(27, 350, f"Inside the {z['complete']} complete matches", 20, INK, True)
    center(328, 389, "Lengths feasible", 16, SLATE, True)
    center(495, 389, "Infeasible", 16, SLATE, True)
    label(30, 437, "All instructions correct", 16)
    label(30, 501, "One or more incorrect", 16)
    vals = [
        z["fits"],
        z["full"] - z["fits"],
        z["incorrect"],
        z["blocked"] - z["full"] + z["fits"],
    ]
    for i, (v, bg, fg) in enumerate(
        zip(
            vals,
            ("#D6F3EB", "#F9E8DD", "#DFECF9", "#EDF0F3"),
            (TEAL, RUST, BLUE, INK),
            strict=True,
        )
    ):
        x = 248 + (i % 2) * 167
        y = 399 + (i // 2) * 64
        rect(x, y, 160, 57, bg)
        center(x + 80, y + 38, v, 28, fg, True)
    label(620, 390, "What prevents a joint success?", 19, INK, True)
    for i, (k, txt, c) in enumerate(
        [
            ("blocked", "Reference lengths exceed the model limits", RUST),
            ("incorrect", "Feasible lengths, incorrect instructions", BLUE),
            ("remaining", "Both feasible, fail other checks", SLATE),
            ("joint", "Joint successes", TEAL),
        ]
    ):
        label(656, 426 + i * 31, z[k], 21, c, True, "end")
        label(672, 426 + i * 31, txt, 17, INK)
    rect(25, 545, 1050, 1, "#CFDAE1")
    label(
        27,
        572,
        "Feasibility uses the transferred reference, fixed sewn directions and curve support. It omits cutting and rematching.",
        16,
        SLATE,
    )
    label(
        27,
        596,
        f"The {vals[1]} correct instruction sets outside the feasible region are included in the {z['blocked']} blocked designs.",
        16,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/role_capacity.svg").write_bytes(figure().encode("utf8"))
