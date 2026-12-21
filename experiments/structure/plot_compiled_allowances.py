"""Relate errors on fixed edits to verification of the initial drawing."""

from html import escape

from scripts.plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    edit = {r["method"]: r for r in read("compiled_scores") if r["parent"] == "mode"}
    draw = {
        r["method"]: r for r in read("allowance_projection") if r["support"] == "all"
    }
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="952" height="538" viewBox="0 0 952 538" role="img" aria-labelledby="title desc">',
        '<title id="title">Stored permissions help with edits but do not improve initial verification</title>',
        '<desc id="desc">An anonymous support check reduces missed valid edits from ten to four without new false approvals. On the same 500 generated drawings, it verifies 79 full programs whether attached to the mode solution or used during projection. Both the mode and anonymous solutions verify the same 90 geometries.</desc>',
        '<rect width="952" height="538" fill="#fff"/>',
    ]

    def label(x, y, t, size=16, c=INK, w=400):
        out.append(
            f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" fill="{c}" font-weight="{w}">{escape(str(t))}</text>'
        )

    def bar(x, y, v, scale, c):
        for h, color in ((1, "#e9eef1"), (int(v) / scale, c)):
            out.append(
                f'<rect x="{x}" y="{y - 13}" width="{h * 170:.2f}" height="14" fill="{color}"/>'
            )
        label(x + 180, y, v, 16, c, 700)

    rows = [
        ("mode", "Training mode", BLUE),
        ("program", "Original predictions", SLATE),
        ("open", "All proposed relaxations", RUST),
        ("anonymous", "Anonymous support", TEAL),
    ]
    label(23, 36, "Stored permissions and initial geometry", 25, INK, 700)
    label(23, 73, "A    Errors on 1,812 edits of 90 verified drawings", 18, INK, 700)
    label(
        23,
        99,
        "Each bar spans 10 decisions. The independent check allowed 250 edits.",
        15,
        SLATE,
    )
    for x, t in [
        (292, "Missed valid edits"),
        (520, "False approvals"),
        (750, "Total errors"),
    ]:
        label(x, 132, t, 16, INK, 700)
    for j, (k, name, c) in enumerate(rows):
        y = 163 + 29 * j
        label(23, y, name, 16, c, 700)
        bar(292, y, edit[k]["miss"], 10, c)
        bar(520, y, edit[k]["false"], 10, c)
        label(750, y, edit[k]["error"], 16, c, 700)
    out.append('<path d="M23 273H925" stroke="#b8c8d2"/>')
    label(23, 306, "B    Verification on all 500 generated drawings", 18, INK, 700)
    label(
        23,
        332,
        "Each bar spans 100 designs. Attachment keeps the mode coordinates. Execution solves from the raw drawing.",
        15,
        SLATE,
    )
    for x, t in [
        (247, "Verified after solve"),
        (475, "Full after attachment"),
        (706, "Full after execution"),
    ]:
        label(x, 367, t, 16, INK, 700)
    for j, (k, name, c) in enumerate(rows):
        y = 399 + 29 * j
        label(23, y, name, 16, c, 700)
        for x, key in [(247, "verified"), (475, "attached"), (706, "joint")]:
            bar(x, y, draw[k][key], 100, c)
    label(
        23,
        520,
        "Full verification adds independent command recovery and satisfaction of the stored instructions.",
        15,
        SLATE,
    )
    return "\n".join(out + ["</svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper" / "compiled_allowances.svg").write_text(
        figure(), encoding="utf8", newline="\n"
    )
