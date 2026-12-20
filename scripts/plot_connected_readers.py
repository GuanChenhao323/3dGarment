"""Show role coverage and the best possible source improvement at fixed contours."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    counts = {(x["subset"], x["scope"]): x for x in read("alternatives_counts")}
    readers = {
        x["method"]: x
        for x in read("reread_counts")
        if x["list"] == "distance" and x["subset"] == "unseen"
    }
    region = next(x for x in read("reread_regions") if x["subset"] == "unseen")
    raw = next(
        x
        for x in read("alternatives_flow")
        if x["subset"] == "unseen" and x["band"] == "retained"
    )
    assert counts["unseen", "base"]["exact"] == region["exact"] == raw["images"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1010 369" width="1010" height="369" role="img" aria-labelledby="title">',
        '<title id="title">Directed role recall and exhaustive alternative donor combinations on unseen contours</title>',
        '<rect width="1010" height="369" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, s, size=15, c=INK, w=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{c}" font-weight="{w}">{escape(str(s))}</text>'
        )

    def box(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(18, 29, "A   Can a new reader recover all roles?", 20, INK, 700)
    label(18, 54, "111 unseen contours  /  best of 64 entries", 15, SLATE)
    for x, t, c in [(18, "Sewn order", BLUE), (186, "Full boundary", TEAL)]:
        box(x, 76, 14, 12, c)
        label(x + 21, 87, t)
    for j, (name, k) in enumerate(
        [
            ("Copy", "copy"),
            ("Graph", "graph"),
            ("Shape", "shape"),
            ("Metric", "metric"),
            ("Shift image", "shift"),
        ]
    ):
        y = 110 + j * 43
        label(18, y + 19, name)
        for i, (metric, c) in enumerate([("roles", BLUE), ("exact_roles", TEAL)]):
            n = int(readers[k][metric])
            box(131, y + i * 15, n * 23, 11, c)
            label(138 + n * 23, y + 10 + i * 15, n, 14, c, 700)
    label(18, 349, "A single candidate must get every type and side right.", 14, SLATE)
    box(486, 15, 1, 337, "#D7E0E5")
    label(507, 29, "B   What did deduplication remove?", 20, INK, 700)
    label(507, 54, "Same eight targets with exact boundary matches", 15, SLATE)
    label(507, 102, raw["all_pairs"], 24, INK, 700)
    label(612, 100, "possible joins across 111 images")
    label(507, 136, raw["matches"], 24, INK, 700)
    label(612, 134, "joins with a matching boundary")
    label(507, 170, counts["unseen", "all"]["kind"], 24, RUST, 700)
    label(612, 168, "designs with all operation types correct")
    label(507, 214, "Minimum number of role edits across eight designs", 16, INK, 700)
    for i, (name, n, c) in enumerate(
        [
            ("Retained", int(region["wrong"]), SLATE),
            ("Best available", int(raw["best_errors"]), TEAL),
        ]
    ):
        y = 235 + 40 * i
        label(507, y + 16, name)
        box(627, y, n * 4.65, 20, c)
        label(635 + n * 4.65, y + 16, n, 15, c, 700)
    label(
        507,
        349,
        "Best available uses the reference to choose among all joins.",
        14,
        SLATE,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/connected_readers.svg").write_bytes(figure().encode("utf8"))
