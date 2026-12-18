"""Plot blind structural results beside the effect of enforcing endpoint roles."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL


def figure():
    z = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="646" viewBox="0 0 1050 646" role="img" aria-labelledby="title desc">',
        '<title id="title">Joint choice of panels and directed stitch instructions</title>',
        '<desc id="desc">Blind outcomes for six decoders, then changes when requiring agreement on both sides of every seam.</desc>',
        '<rect width="1050" height="646" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, t, c=INK, s=16, b=False, a="start"):
        z.append(
            f'<text x="{x}" y="{y}" font-size="{s}" fill="{c}" text-anchor="{a}" font-weight="{700 if b else 400}">{escape(str(t))}</text>'
        )

    def rect(x, y, w, h, c):
        z.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def rule(y):
        rect(25, y, 1000, 1, "#CBD9DF")

    def end(x, y, t, c=INK, b=False):
        label(x, y, t, c, 16, b, "end")

    label(
        25,
        34,
        "What changes when both panels must agree with the stitch?",
        INK,
        24,
        True,
    )
    label(
        25,
        64,
        "One image per design. Six decoders on 500 development designs. Each bar shows correct anonymous graphs.",
        SLATE,
    )
    label(25, 103, "Decoder", INK, 16, True)
    for x, v in [
        (515, "Graph / 500"),
        (658, "Order / 500"),
        (806, "Contour / 500"),
        (1006, "Novel graph / 42"),
    ]:
        end(x, 103, v, INK, True)
    rule(114)
    for i, (m, t, c) in enumerate(
        [
            ("joint", "Joint", SLATE),
            ("latent", "Latent", SLATE),
            ("measured_loose", "Measured loose", BLUE),
            ("measured", "Measured", BLUE),
            ("program_loose", "Program loose", TEAL),
            ("program", "Program", TEAL),
        ]
    ):
        r = one("role_cover_scores", support="all", method=m)
        n = one("role_cover_scores", support="novel", method=m)
        y = 139 + 33 * i
        label(25, y, t, c, 16, m in ("program", "measured"))
        rect(188, y - 13, 265, 15, "#E9F0F4")
        rect(188, y - 13, r["incidence"] * 265 / r["n"], 15, c)
        for x, v in [
            (515, r["incidence"]),
            (658, r["oriented"]),
            (806, r["exact"]),
            (1006, n["incidence"]),
        ]:
            end(x, y, v, c, True)
    rule(323)
    label(25, 359, "Enforcing role agreement on the same model", INK, 21, True)
    label(
        25,
        389,
        "Loose keeps ordinary endpoint coverage. Conflicts count designs with any mismatch between a panel and a link.",
        SLATE,
        15,
    )
    label(25, 430, "Training labels", INK, 16, True)
    for x, v in [
        (273, "Conflicts"),
        (426, "Plan changed"),
        (564, "Forced"),
        (741, "Graphs + / −"),
        (988, "Full requests + / −"),
    ]:
        end(x, 430, v, INK, True)
    rule(442)
    for i, (m, t, c) in enumerate(
        [("measured", "Measured", BLUE), ("program", "Program", TEAL)]
    ):
        r = one("role_cover_changes", method=m, support="all")
        q = one("role_space_choices", method=m, support="all", status="impossible")
        y = 471 + 37 * i
        label(25, y, t, c, 17, True)
        end(273, y, r["affected"], c, True)
        end(426, y, r["named"], c, True)
        end(564, y, q["changed"], c, True)
        for x, k in ((741, "incidence"), (988, "full_rule")):
            p = one(
                "role_cover_pairs",
                support="all",
                method=m,
                control=m + "_loose",
                metric=k,
            )
            end(x - 46, y, "+" + str(p["gain"]), TEAL, True)
            end(x - 31, y, "/", SLATE)
            end(x, y, "−" + str(p["loss"]), RUST, True)
    rule(530)
    label(
        25,
        559,
        "A plan changes if named panel masks or directed links change. Forced means no assignment of local roles could",
        SLATE,
        15,
    )
    label(
        25,
        584,
        "preserve that plan. Order includes stitch flips. Contour adds free edges. Full requests require every named pair,",
        SLATE,
        15,
    )
    label(
        25,
        609,
        "operation, direction and amount within the 3 mm test. These checks precede coordinate generation.",
        SLATE,
        15,
    )
    return "\n".join(z + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/boundary_roles.svg").write_bytes(figure().encode("utf8"))
