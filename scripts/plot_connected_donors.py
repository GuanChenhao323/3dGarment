"""Summarize first mismatches and image-conditioned candidate recall."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    obs = {
        r["source"]: r for r in read("excision_obstacles") if r["subset"] == "unseen"
    }
    stats = {
        (r["subset"], r["input"], r["method"]): r for r in read("connected_counts")
    }
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 366" width="1000" height="366" role="img" aria-labelledby="title">',
        '<title id="title">First discrepancy of 8B drafts and coverage of lists from connected panel groups</title>',
        '<rect width="1000" height="366" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, s, size=15, col=INK, w=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{col}" font-weight="{w}">{escape(str(s))}</text>'
        )

    def box(x, y, w, h, col):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{col}"/>')

    label(18, 29, "A   Where do the 8B drafts first disagree?", 20, INK, 700)
    label(18, 55, "111 unfamiliar contours  /  one draft per image", 15, SLATE)
    for j, (arm, c) in enumerate([("geometry", BLUE), ("program", TEAL)]):
        x = 18 + j * 138
        box(x, 75, 16, 12, c)
        label(x + 24, 87, arm.title())
        row = obs[arm]
        total = 0
        for i, (name, fields) in enumerate(
            [
                ("Rejected", "rejected"),
                ("Panel count", "panels_less panels_more"),
                ("Stitch count", "stitches_less stitches_more"),
                ("Graph", "degree incidence"),
                ("Assignment", "panel_map within_panels"),
            ]
        ):
            v = sum(int(row[k]) for k in fields.split())
            total += v
            y = 113 + i * 43
            if j == 0:
                label(18, y + 17, name)
            box(135, y + j * 15, 4 * v, 11, c)
            label(143 + 4 * v, y + 10 + j * 15, v, 13, c, 700)
        assert total == 111
    box(473, 15, 1, 330, "#D5DFE4")
    label(495, 29, "B   What can two connected groups recover?", 20, INK, 700)
    label(495, 55, "Designs with a hit anywhere in 64 candidates", 15, SLATE)
    for j, (name, c) in enumerate(
        [("Intact", SLATE), ("Distance", BLUE), ("Compatible", TEAL)]
    ):
        x = 495 + j * 141
        box(x, 75, 16, 12, c)
        label(x + 23, 87, name)
        for i, (sub, k, title) in enumerate(
            [
                ("novel", "incidence", "Graph  /  42"),
                ("unseen", "oriented", "Sewn order  /  111"),
                ("unseen", "roles", "All roles  /  111"),
                ("unseen", "exact", "Full contour  /  111"),
            ]
        ):
            r = stats[sub, "image", name.lower()]
            v = int(r[k])
            y = 107 + i * 56
            if j == 0:
                label(495, y + 23, title)
            width = 270 * v / int(r["n"])
            box(645, y + 14 * j, width, 10, c)
            label(652 + width, y + 10 + 14 * j, v, 13, c, 700)
    label(18, 350, "No complete assignment on this subset.", 14, RUST, 600)
    label(
        495,
        350,
        "Reference used for scoring only. No coordinates evaluated.",
        14,
        SLATE,
    )
    return "\n".join(svg + ["</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/connected_donors.svg").write_bytes(figure().encode("utf-8"))
