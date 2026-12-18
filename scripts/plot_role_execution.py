"""Plot the common-drawing test and the fate of named gains, using only aggregates."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL


def figure():
    z = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1060" height="642" viewBox="0 0 1060 642" role="img" aria-labelledby="title desc">',
        '<title id="title">Executing alternative programs on common drawings</title>',
        '<desc id="desc">Outcomes on 500 drawings with identical starting geometry. The lower table tracks additional named programs through independent testing.</desc>',
        '<rect width="1060" height="642" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, t, c=INK, s=16, b=False, a="start"):
        z.append(
            f'<text x="{x}" y="{y}" font-size="{s}" fill="{c}" text-anchor="{a}" font-weight="{700 if b else 400}">{escape(str(t))}</text>'
        )

    def end(x, y, t, c=INK, b=False):
        label(x, y, t, c, 16, b, "end")

    def rect(x, y, w, h, c):
        z.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def line(y):
        rect(24, y, 1012, 1, "#CFDCE2")

    label(
        24, 35, "Do recovered requests survive geometric verification?", INK, 24, True
    )
    label(
        24,
        65,
        "500 development images, one shared drawing per image. Every rejection remains in the denominator.",
        SLATE,
        16,
    )
    label(24, 102, "Reader", INK, 16, True)
    for x, t in [
        (252, "T2"),
        (397, "Verified"),
        (574, "Full requests"),
        (828, "Joint success"),
        (929, "IoU"),
        (1025, "F1"),
    ]:
        end(x, 102, t, INK, True)
    line(115)
    methods = (
        ("raw", "Raw"),
        ("equal", "Equal"),
        ("separate", "Separate"),
        ("mode", "Mode"),
        ("measured", "Measured"),
        ("shift", "Shift"),
        ("program", "Program"),
    )
    for i, (m, t) in enumerate(methods):
        r = one("role_draw_scores", method=m, support="all")
        y = 141 + 32 * i
        focus = m == "program"
        c = TEAL if focus else INK
        if focus:
            rect(24, y - 21, 1012, 30, "#E6F4F2")
        label(30, y, t, c, 16, focus)
        for x, k in (
            (252, "t2"),
            (397, "verified"),
            (574, "full_rule"),
            (828, "joint"),
            (929, "iou_ppm"),
            (1025, "f1_ppm"),
        ):
            val = r[k]
            end(x, y, f"{val / 1e6:.3f}" if k.endswith("ppm") else val, c, focus)
        rect(607, y - 13, 171, 14, "#DDE7EC")
        rect(607, y - 13, 171 * r["joint"] / r["n"], 14, TEAL if focus else BLUE)
    line(353)
    label(
        24,
        389,
        "Tracking additional Program successes on the named address test",
        INK,
        20,
        True,
    )
    label(
        24,
        415,
        "Each row includes only cases where Program recovered all named requests and its control did not.",
        SLATE,
        15,
    )
    label(24, 453, "Control", INK, 16, True)
    for x, t in (
        (238, "Cases"),
        (417, "Missing pairs"),
        (609, "Wrong request"),
        (807, "Later failure"),
        (1025, "Joint gain"),
    ):
        end(x, 453, t, INK, True)
    line(464)
    for i, (m, t) in enumerate(
        (("measured", "Measured"), ("mode", "Mode"), ("shift", "Shift"))
    ):
        r = one("role_flow_cross", control=m, named="gain")
        missing = r["rejected"] + r["solver"] + r["missing"]
        late = r["execution"] + r["independent"]
        assert missing + r["instruction"] + late + r["success"] == r["n"]
        y = 490 + i * 30
        label(24, y, t)
        for x, n, c in (
            (238, r["n"], INK),
            (417, missing, SLATE),
            (609, r["instruction"], SLATE),
            (807, late, RUST),
            (1025, r["gain"], TEAL),
        ):
            end(x, y, n, c, x == 1025)
    line(568)
    label(
        24,
        594,
        "Joint success requires verification, complete request recovery and satisfaction of the emitted program. A joint gain",
        SLATE,
        15,
    )
    label(
        24,
        618,
        "also requires the control to fail. Missing pairs includes rejections. Raw uses equality for the request diagnostics.",
        SLATE,
        15,
    )
    return "\n".join(z + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/role_execution.svg").write_bytes(figure().encode("utf8"))
