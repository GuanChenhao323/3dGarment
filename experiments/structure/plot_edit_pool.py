"""Render candidate support separately from the selected answers."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    scores = {
        r["method"]: r for r in read("residual_counts") if r["support"] == "novel"
    }
    scores.update(
        {r["pool"]: r for r in read("residual_pools") if r["support"] == "novel"}
    )
    scores.update(
        {r["method"]: r for r in read("editchoice_counts") if r["support"] == "novel"}
    )
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1020" height="360" viewBox="0 0 1020 360" role="img" aria-labelledby="title desc">',
        '<title id="title">Feasible edits and selected outputs on 42 novel panel graphs</title>',
        '<desc id="desc">The first two rows let the target choose a different candidate per test. The lower three rows use one actual prediction per input. All bars share a scale of 42 designs.</desc>',
        '<rect width="1020" height="360" fill="white"/>',
    ]

    def label(x, y, s, size=15, c=INK, b=400):
        svg.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" font-weight="{b}" fill="{c}">{escape(str(s))}</text>'
        )

    label(
        20,
        32,
        "Correct options enter the pool but rarely become the chosen pattern",
        23,
        INK,
        700,
    )
    label(
        20,
        58,
        "42 development images with novel panel graphs. Bars show designs out of 42.",
        16,
        SLATE,
    )
    cols = [
        ("both", "Both counts"),
        ("incidence", "Panel graph"),
        ("oriented", "Signed order"),
        ("direction", "All roles"),
    ]
    label(20, 95, "Target-assisted coverage", 15, SLATE, 700)
    for j, (_, title) in enumerate(cols):
        label(246 + j * 195, 95, title, 16, INK, 700)
    for labeltext, key, y, color in (
        ("Up to one edit", "one", 112, BLUE),
        ("Up to two edits", "two", 145, BLUE),
        ("Original", "typed", 218, SLATE),
        ("Fixed joint score", "joint", 251, TEAL),
        ("Learned choice", "fullscore", 284, RUST),
    ):
        label(20, y + 14, labeltext, 16)
        for j, (field, _) in enumerate(cols):
            x = 246 + j * 195
            n = int(scores[key][field])
            for width, fill in ((140, "#e9eef1"), (140 * n / 42, color)):
                svg.append(
                    f'<rect x="{x}" y="{y}" width="{width:.3f}" height="16" fill="{fill}"/>'
                )
            label(x + 148, y + 14, n, 16, color, 700)
    label(20, 201, "One blind prediction", 15, SLATE, 700)
    label(
        20,
        338,
        "Target-assisted coverage can select a different plan for each test. Roles require a common signed match.",
        15,
        SLATE,
    )
    return "\n".join(svg + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "edit_pool.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
