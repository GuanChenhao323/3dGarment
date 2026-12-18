"""Compare fixed transfers with independent whole-garment outcomes."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL


def figure():
    svg = [
        '<svg width="1080" height="536" viewBox="0 0 1080 536" xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc">',
        '<title id="title">Effects of incoming-panel construction on sewing errors and verification</title>',
        '<desc id="desc">Interface and internal errors follow the original transferred requests. Verification independently matches each complete drawing on all 500 designs.</desc>',
        '<rect width="1080" height="536" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, t, size=16, color=INK, bold=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(t))}</text>'
        )

    def rect(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def bar(x, y, v, maxval, w, col):
        width = round(w * v / maxval)
        rect(x, y - 15, w, 18, "#EDF2F5")
        rect(x, y - 15, width, 18, col)
        label(x + w + 11, y, v, 16, col, True)

    label(20, 32, "A   Errors on the original seam assignments", 21, INK, True)
    label(
        20,
        59,
        "296 replacement designs. Each bar shows the fraction of matched seams exceeding 3 mm.",
        16,
        SLATE,
    )
    setups = [
        ("contour", "free", "No redraw"),
        ("contour", "program", "Interface only"),
        ("combined", "program", "Interface + internal"),
    ]
    for j, (key, title, n) in enumerate(
        [
            ("crossing", "Interface", 982),
            ("inside", "Internal", 284),
            ("retained", "Retained", 4337),
        ]
    ):
        x = 208 + 287 * j
        label(x, 99, f"{title}  /  {n:,}", 17, INK, True)
        for i, (stage, m, name) in enumerate(setups):
            r = one(
                stage + "_edit_seams",
                group="edited",
                method=m,
                target="transferred",
                region=key,
            )
            assert r["n"] == n
            y = 135 + i * 39
            if j == 0:
                label(20, y, name)
            bar(x, y, r["final"], n, 202, [SLATE, RUST, TEAL][i])
    rect(20, 244, 1038, 1, "#CFDCE3")
    label(20, 282, "B   Whole designs after independent matching", 21, INK, True)
    label(
        20,
        309,
        "All 500 inputs, including 32 original rejections. Each bar uses a scale from 0 to 100 designs.",
        16,
        SLATE,
    )
    for j, (field, title) in enumerate(
        [
            ("verified", "Verified"),
            ("joint", "Joint success"),
            ("t1_fail", "Cutting failures"),
        ]
    ):
        x = 208 + 287 * j
        label(x, 348, title, 17, INK, True)
        for i, (stage, m, name) in enumerate(
            [("contour", "host", "Original host"), *setups]
        ):
            r = one(stage + "_edit_scores", group="all", method=m)
            assert r["n"] == 500 and r["generation_rejected"] == 32 and r[field] <= 100
            y = 383 + i * 39
            if j == 0:
                label(20, y, name)
            bar(x, y, r[field], 100, 202, [BLUE, SLATE, RUST, TEAL][i])
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/contact_contours.svg").write_bytes(figure().encode())
