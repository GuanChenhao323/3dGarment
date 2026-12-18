"""Draw a partition of incomplete image-generated patterns and the outcome by edit type."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL


def split(r, c):
    vals = [
        r["short_panels"] + r["short_edges"],
        r["panel_assignment"] + r["edge_assignment"],
        c["n"] - c["interval"],
        c["interval"] - c["verified"],
        c["verified"],
    ]
    assert (
        min(vals) >= 0 and sum(vals) == r["incomplete"] and r["addressable"] == c["n"]
    )
    return vals


def figure():
    z = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="500" viewBox="0 0 1040 500" role="img" aria-labelledby="title desc">',
        '<title id="title">What limits recovery by changing stitch links?</title>',
        '<desc id="desc">Mutually exclusive outcomes of a reference-assisted diagnostic on initially incomplete designs from two image generators.</desc>',
        '<rect width="1040" height="500" fill="white"/><g font-family="Arial, sans-serif">',
    ]

    def text(x, y, label, c=INK, size=16, strong=False, align="start"):
        z.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{700 if strong else 400}" text-anchor="{align}">{escape(str(label))}</text>'
        )

    def rect(x, y, w, h, c):
        z.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    text(20, 34, "How many incomplete patterns can new links rescue?", INK, 24, True)
    text(
        20,
        63,
        "Target links and instructions supplied. Panel outlines keep their edge counts and permit 10 mm of vertex motion.",
        SLATE,
        16,
    )
    colors = [INK, BLUE, RUST, "#D7A043", TEAL]
    labels = [
        "Too few panels or edges",
        "Missing endpoint matches",
        "Required length unreachable",
        "Lost on rematching",
        "Verified",
    ]
    for j, (arm, name) in enumerate((("geometry", "Geometry"), ("program", "Program"))):
        t = one("reach8_inventory", arm=arm, support="all")
        r = one("reach8_changes", arm=arm, support="all", stage="all")
        vals = split(t, r)
        y = 96 + j * 55
        text(20, y + 21, name, INK, 17, True)
        x = 150
        for v, color in zip(vals, colors, strict=True):
            w = v * 2.25
            rect(x, y, w, 30, color)
            if w > 50:
                text(x + w / 2, y + 21, v, "white", 17, True, "middle")
            x += w
        text(936, y + 21, t["incomplete"], INK, 17, True)
        at = 397 + j * 111
        text(at, 235, name, INK, 15, True, "end")
        for k, v in enumerate(vals):
            text(at, 268 + k * 32, v, INK, 16, True, "end")
        for k, stage in enumerate(
            ("change_count", "change_occupancy", "change_partner")
        ):
            row = one("reach8_changes", arm=arm, support="all", stage=stage)
            text(
                913 + 90 * j,
                302 + k * 40,
                f"{row['verified']} / {row['n']}",
                TEAL,
                16,
                True,
                "end",
            )
    for k, (name, color) in enumerate(zip(labels, colors, strict=True)):
        y = 268 + k * 32
        rect(20, y - 14, 15, 15, color)
        text(46, y, name)
    rect(540, 215, 1, 191, "#CCDCE3")
    text(20, 235, "First obstacle or success", INK, 16, True)
    text(566, 235, "Verified by first change in the link set", INK, 17, True)
    text(913, 267, "Geometry", INK, 15, True, "end")
    text(1003, 267, "Program", INK, 15, True, "end")
    for i, t in enumerate(("Link count", "Edges used at equal count", "Partners only")):
        text(566, 302 + 40 * i, t)
    rect(20, 425, 1000, 1, "#CCDCE3")
    text(
        20,
        454,
        "Each generator attempted 500 designs. Bars exclude rejections and already complete drawings. The right table",
        SLATE,
        15,
    )
    text(
        20,
        477,
        "covers cases with every endpoint available on the initial geometric map. Verification requires stable correspondence.",
        SLATE,
        15,
    )
    return "\n".join(z + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/stitch_reach.svg").write_bytes(figure().encode("utf8"))
