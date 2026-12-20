"""Reference reachability and score exclusions for 32 new panel graphs."""

from html import escape

from plot_contact_swap import one
from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL


def figure():
    rows = [
        one("sourcebound_counts", support="novel", mode=k)
        for k in ("bank", "nearest", "shift")
    ]
    mean, flex = [
        one("borrowbound_counts", support="novel", measure=k) for k in ("mean", "flex")
    ]
    hits = one("borrow_missing", support="novel", group="reachable", method="one")
    n = rows[0]["need"]
    total = rows[1]["one"]
    if not (
        n == 32
        and total == mean["n"] == flex["n"] == hits["n"]
        and mean["excluded"] == total
        and not hits["oriented"]
    ):
        raise ValueError("Cohort or obstruction changed")
    z = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1056" height="389" viewBox="0 0 1056 389" role="img" aria-labelledby="title desc">',
        '<title id="title">Can one additional garment supply the missing choices?</title>',
        '<desc id="desc">Among 32 new sewing orders, a single nearest source permits nine. The blind method recovered none. All nine were excluded by the mean score, five even with group-specific weights.</desc>',
        '<rect width="1056" height="389" fill="#fff"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def text(x, y, t, size=16, c=INK, bold=False):
        z.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{700 if bold else 400}">{escape(str(t))}</text>'
        )

    def rect(x, y, w, h, c):
        z.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    text(
        24,
        35,
        "One extra training garment can supply the choices, yet lose on score",
        25,
        INK,
        True,
    )
    text(
        24,
        67,
        "42 new panel graphs   /   10 orders already attainable by recombination   /   32 still missing",
        17,
        SLATE,
    )
    rect(24, 87, 1008, 1, "#CCD9E1")
    text(24, 122, "A    Orders attainable with one source", 19, INK, True)
    text(24, 147, "Reference-assisted search across 32 misses", 16, SLATE)
    for i, (r, k) in enumerate(
        zip(rows, ("All 10,000", "Nearest 64", "Shifted 64"), strict=True)
    ):
        y = 174 + 45 * i
        text(24, y + 14, k, 16, INK, True)
        for j in range(n):
            rect(
                133 + 11 * j,
                y,
                9,
                18,
                (TEAL if i == 1 else BLUE) if j < r["one"] else "#DFE7EC",
            )
        text(497, y + 15, r["one"], 17, INK, True)
    rect(539, 110, 1, 202, "#CCD9E1")
    text(566, 122, "B    Can a correct order beat a free alternative?", 19, INK, True)
    text(566, 147, "Nine attainable orders using one of the nearest 64", 16, SLATE)
    for i, (r, k) in enumerate(
        zip((mean, flex), ("Fixed mean", "Per-group weights"), strict=True)
    ):
        y = 174 + 45 * i
        text(566, y + 14, k, 16, INK, True)
        for j in range(total):
            rect(735 + 31 * j, y, 27, 18, RUST if j < r["excluded"] else "#DFE7EC")
    for x, c, t in ((566, RUST, "Strictly excluded"), (784, "#DFE7EC", "Unresolved")):
        rect(x, 265, 15, 15, c)
        text(x + 23, 278, t)
    rect(24, 311, 1008, 1, "#CCD9E1")
    text(24, 343, "The blind selector recovered none of the nine.", 18, INK, True)
    text(
        24,
        370,
        "Even the best correct assembly lost to a plan using only the original proposals under the fixed mean score.",
        16,
        SLATE,
    )
    return "\n".join(z + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/option_sources.svg").write_bytes(figure().encode("utf8"))
