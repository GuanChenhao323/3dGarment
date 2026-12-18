"""Show where selective execution avoids newly failing matched seams."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL


def figure():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="414" viewBox="0 0 1040 414" role="img" aria-labelledby="title desc">',
        '<title id="title">Costs of executing generated gathers</title>',
        '<desc id="desc">For each decision rule, newly failing seams are split by completeness of initial reference pairing. All scores include all scheduled designs.</desc>',
        '<rect width="1040" height="414" fill="white"/><g font-family="Arial, sans-serif">',
    ]

    def text(x, y, s, c=INK, size=16, bold=False):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    text(20, 34, "How many passing seams did the solver break?", INK, 24, True)
    for x, c, s in (
        (20, BLUE, "Complete initial pairing"),
        (239, RUST, "Incomplete initial pairing"),
    ):
        rect(x, 53, 15, 15, c)
        text(x + 23, 66, s, SLATE, 15)
    text(640, 66, "500 images including 32 rejections", SLATE, 15)
    for x, s in (
        (20, "Policy"),
        (188, "Newly failing seams"),
        (635, "Affected designs"),
        (810, "T2"),
        (898, "Verified"),
    ):
        text(x, 109, s, INK, 16, True)
    for i, (name, label) in enumerate(
        (
            ("emitted", "Full"),
            ("agreement", "Agreement"),
            ("feasible", "Feasible"),
            ("both", "Both"),
            ("add_ease", "Skip gathers"),
        )
    ):
        y = 149 + 42 * i
        if i in (1, 4):
            rect(20, y - 28, 1000, 1, "#CBD9E1")
        text(20, y, label, INK, 16, True)
        t, a, b = [
            one("selective_scores", group=g, method=name)
            for g in ("all", "complete", "partial")
        ]
        assert a["harm"] + b["harm"] == t["harm"] <= 140 and t["n"] == 500
        w = 2.65
        rect(188, y - 15, w * a["harm"], 18, BLUE)
        rect(188 + w * a["harm"], y - 15, w * b["harm"], 18, RUST)
        text(198 + w * t["harm"], y, t["harm"], INK, 16, True)
        for x, k in ((635, "affected"), (810, "t2"), (898, "verified")):
            text(x, y, t[k], TEAL if k == "verified" else INK, 16, True)
    text(
        20,
        362,
        "Agreement checks the gather and its donor against the training table. Feasible checks all predicted seam residuals.",
        SLATE,
        15,
    )
    text(
        20,
        387,
        "If a check fails, the solver keeps equalities and ease only. Reference pairing is used for evaluation after selection.",
        SLATE,
        15,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/selective_gathers.svg").write_bytes(figure().encode("utf8"))
