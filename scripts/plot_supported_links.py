"""Plot paired verdict changes and recovered matches from the same filtered stitch lists."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL

ROWS = (
    ("geometry_equal", "Equal"),
    ("geometry_length", "Length lookup"),
    ("geometry_procedure", "Procedure"),
    ("program_equal", "Equal"),
    ("program_length", "Length lookup"),
    ("program_procedure", "Procedure"),
    ("program_emitted", "Emitted"),
)


def figure():
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1070" height="544" viewBox="0 0 1070 544" role="img" aria-labelledby="title desc">',
        '<title id="title">Do new T2 passes correspond to verified designs?</title>',
        '<desc id="desc">Paired counts before and after deleting links absent from training. New T2 passes are partitioned by whether all reference joins have an initial match. Verification also checks cutting, directed requests and stable correspondence.</desc>',
        '<rect width="1070" height="544" fill="white"/><g font-family="Arial, sans-serif">',
    ]

    def label(x, y, s, c=INK, size=16, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" text-anchor="{anchor}" font-weight="{700 if bold else 400}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, c):
        if w:
            svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(20, 35, "Do new T2 passes correspond to verified designs?", INK, 24, True)
    label(
        20,
        68,
        "500 development images per generator. The filter removes links whose named addresses and flip never occur in training.",
        SLATE,
        16,
    )
    for x, c, s in ((298, RUST, "Still incomplete"), (475, BLUE, "Fully paired")):
        rect(x, 91, 15, 15, c)
        label(x + 24, 104, s, SLATE, 16)
    for x, s in (
        (20, "Generator"),
        (138, "Instructions"),
        (298, "New T2 passes"),
        (701, "T2 losses"),
        (812, "Complete"),
        (937, "Verified"),
    ):
        label(x, 145, s, INK, 16, True)
    data = [one("named8_switches", support="all", method=k) for k, _ in ROWS]
    limit = max([1] + [t["t2_gain"] for t in data])
    for i, ((k, name), t) in enumerate(zip(ROWS, data, strict=True)):
        y = 182 + 38 * i + (14 if i >= 3 else 0)
        if i in (0, 3):
            label(20, y, "Geometry" if i == 0 else "Program", INK, 16, True)
        if i == 3:
            rect(20, y - 34, 1025, 1, "#CAD9E0")
        label(138, y, name, INK, 16, k == "program_emitted")
        before, after = [
            one("named8_scores", support="all", method=k, policy=p)
            for p in ("old", "named")
        ]
        assert t["t2_gain"] == t["gain_complete"] + t["gain_incomplete"]
        assert after["t2"] - before["t2"] == t["t2_gain"] - t["t2_loss"]
        pos = 298
        for key, color in (("gain_incomplete", RUST), ("gain_complete", BLUE)):
            w = 341 * t[key] / limit
            rect(pos, y - 15, w, 18, color)
            pos += w
        label(pos + 9, y, t["t2_gain"], INK, 16, True)
        label(701, y, t["t2_loss"], INK, 16, True)
        for x, metric in ((812, "complete"), (937, "verified")):
            label(
                x,
                y,
                f"{before[metric]} → {after[metric]}",
                TEAL if metric == "verified" else INK,
                16,
                True,
            )
    rect(20, 452, 1025, 1, "#CAD9E0")
    label(
        20,
        483,
        "The two right columns compare all designs before and after filtering. Complete requires one-to-one initial seam matches.",
        SLATE,
        15,
    )
    label(
        20,
        509,
        "Verification also requires T2, cutting validity, directed length tolerances and stable rematching after solving.",
        SLATE,
        15,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/supported_links.svg").write_bytes(figure().encode("utf8"))
