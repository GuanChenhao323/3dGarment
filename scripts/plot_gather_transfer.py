"""Generate the scale exchange and gather intervention comparison from released aggregates."""

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

from plot_projection_outcomes import BROWN, INK, MUTED, SKY, TEAL, read

OUTPUT = Path(__file__).resolve().parents[1] / "paper/gather_transfer.svg"


def render():
    p = read("scale_permutation")
    gate = read("scale_exchange_gate")[0]
    freq = {r["success"]: r["count"] for r in p}
    total = sum(freq.values())
    obs = gate["observed"]
    rows = {r["arm"]: r for r in read("gather_menu_scores") if r["group"] == "changed"}
    allrows = {r["arm"]: r for r in read("gather_menu_scores") if r["group"] == "all"}
    count = rows["center"]["n"]
    assert 0 < count <= 100 and set(freq) == set(range(118, 130))
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="638" viewBox="0 0 1440 638" role="img" aria-labelledby="title desc">',
        '<title id="title">Swapping scale predictions and correcting gathers</title>',
        '<desc id="desc">Left, the original count compared with all within-group permutations. Right, projection of reference-assisted gather corrections on a different frozen reader.</desc>',
        '<rect width="1440" height="638" fill="white"/><g font-family="Arial, DejaVu Sans, sans-serif">',
    ]

    def label(x, y, v, size=21, c=INK, w=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{escape(str(v))}</text>'
        )

    def rect(x, y, w, h, c):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(36, 48, "A   Who gets the predicted amounts?", 28, INK, 700)
    label(36, 91, "Joint reader, 500 designs, before projection", 21, MUTED)
    label(36, 143, "Probability under within-group exchange", 20, INK, 600)
    y0 = 437
    for j, k in enumerate(sorted(freq)):
        x = 66 + j * 53
        h = 240 * freq[k] / max(freq.values())
        rect(x - 18, round(y0 - h, 2), 36, round(h, 2), BROWN if k == obs else SKY)
        label(x, y0 + 30, k, 19, INK, 600 if k == obs else 400, "middle")
        if h > 40:
            label(
                x,
                y0 - h - 10,
                f"{100 * freq[k] / total:.0f}%",
                17,
                BROWN if k == obs else INK,
                500,
                "middle",
            )
    rect(37, y0, 642, 2, MUTED)
    label(357, 504, "Complete programs out of 500", 20, INK, 500, "middle")
    label(
        36,
        562,
        f"Original {obs}     Exchange mean {gate['mean_million'] / 1e6:.2f}",
        22,
        BROWN,
        700,
    )
    label(
        36,
        600,
        f"Fraction with at least {obs} passes   {gate['tail_million'] / 1e6:.3f}",
        20,
        MUTED,
    )
    rect(718, 23, 2, 582, "#D3DEE3")
    label(756, 48, "B   What survives projection?", 28, INK, 700)
    label(
        756, 91, f"Aligned reader, {count} designs with correctable gathers", 21, MUTED
    )
    for j, (k, name, c) in enumerate(
        [("near", "Near", SKY), ("center", "Center", TEAL)]
    ):
        rect(756 + 160 * j, 126, 18, 16, c)
        label(786 + 160 * j, 141, name, 20, INK, 600)
    for i, (field, name) in enumerate(
        [
            ("full_rule", "Instructions"),
            ("self_pass", "Own constraints"),
            ("verified", "Verified geometry"),
            ("joint", "Joint success"),
        ]
    ):
        y = 198 + i * 83
        label(756, y + 8, name, 20, INK, 500)
        for j, (k, c) in enumerate([("near", SKY), ("center", TEAL)]):
            n = rows[k][field]
            rect(976, y - 17 + j * 26, 336, 17, "#E9EFF2")
            rect(976, y - 17 + j * 26, 336 * n / count, 17, c)
            label(1370, y - 1 + j * 26, n, 20, INK, 700, "end")
    label(756, 562, "Joint passes on all 500 designs", 22, INK, 700)
    label(
        756,
        600,
        "     ".join(
            f"{k.title()} {allrows[k]['joint']}" for k in ("aligned", "near", "center")
        ),
        21,
        MUTED,
    )
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    content = render()
    if p.parse_args().check:
        if OUTPUT.read_text(encoding="utf8") != content:
            raise SystemExit("Changed plot")
    else:
        OUTPUT.write_text(content, encoding="utf8", newline="\n")
