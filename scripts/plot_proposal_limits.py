"""Generate the topology and command support comparison from released aggregates."""

import argparse
from pathlib import Path
from xml.sax.saxutils import escape

from plot_projection_outcomes import BROWN, INK, MUTED, SKY, TEAL, read

OUTPUT = Path(__file__).resolve().parents[1] / "paper/proposal_limits.svg"


def render():
    d = next(
        r
        for r in read("contact_dictionary")
        if r["group"] == "external_new" and r["mode"] == "sewn"
    )
    j = {
        r["arm"]: r for r in read("layout_scale_lists") if r["group"] == "external_new"
    }
    a = {
        r["arm"]: r for r in read("connectivity_lists") if r["group"] == "novel_missing"
    }
    b = {
        r["arm"]: r
        for r in read("linked_layout_scores")
        if r["group"] == "novel_missing"
    }
    assert all(
        a[k]["oriented"] == b[k]["oriented"]
        for k in ("ranked", "linked", "permuted", "joint")
    )
    assert all(
        j[k]["selected_median"] == j[k]["selected_shared"] == 0
        for k in ("emitted", "ranked", "linked", "permuted")
    )
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="692" viewBox="0 0 1440 692" role="img" aria-labelledby="title desc">',
        '<title id="title">Layout coverage and numerical support</title>',
        '<desc id="desc">Ranked and Linked lists lose most unfamiliar misses at the external contact stage. No median-valued program in the dictionary fits any new external graph. Continuous scales can fit eleven with access to reference roles and layouts.</desc>',
        '<rect width="1440" height="692" fill="white"/><g font-family="Arial, DejaVu Sans, sans-serif">',
    ]

    def label(x, y, v, size=21, c=INK, w=400, anchor="start"):
        out.append(
            f'<text x="{x}" y="{y}" fill="{c}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{escape(str(v))}</text>'
        )

    def rect(x, y, w, h, c):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    def pair(x, y, values, limit, unit, colors):
        for i, (v, c) in enumerate(zip(values, colors, strict=True)):
            t = y + 26 * i
            rect(x, t - 14, limit * unit, 14, "#EBF0F3")
            rect(x, t - 14, v * unit, 14, c)
            label(x + v * unit + 10, t + 1, v, 19, c, 700)

    def key(x, y, t, c):
        rect(x, y - 15, 18, 15, c)
        label(x + 27, y, t, 20, c, 700)

    label(
        35, 51, "Where does a complete sewing program become unavailable?", 35, INK, 700
    )
    rect(35, 78, 1370, 2, INK)
    rect(711, 105, 1, 466, "#B5C5CD")
    label(35, 126, "A   |   Proposal coverage", 26, INK, 700)
    label(35, 164, "30 unfamiliar graphs missed by the five earlier readers", 21, MUTED)
    label(750, 126, "B   |   Command capacity", 26, INK, 700)
    label(750, 164, "14 designs with previously unseen external connections", 21, MUTED)
    key(35, 211, "Ranked", SKY)
    key(220, 211, "Linked", TEAL)
    key(750, 211, "All legal layouts", SKY)
    key(1005, 211, "Linked proposals", BROWN)
    for i, (field, title) in enumerate(
        [
            ("panels", "Panel count"),
            ("external_count", "Also contact count"),
            ("external", "External adjacency"),
            ("incidence", "Stitch multigraph"),
            ("oriented", "Signed order"),
        ]
    ):
        y = 264 + i * 65
        label(36, y + 12, title)
        pair(272, y, [a[k][field] for k in ("ranked", "linked")], 30, 12, (SKY, TEAL))
    for i, (m, t, title) in enumerate(
        [
            ("order", "signed", "Signed order"),
            ("donor", "donor", "Directed operations"),
            ("shared", "shared", "Continuous scales"),
            ("median", "median", "Fixed medians"),
        ]
    ):
        y = 264 + i * 65
        label(750, y + 12, title)
        pair(985, y, [d[m], j["linked"]["available_" + t]], 14, 26, (SKY, BROWN))
    label(750, 532, "With the model’s own operation choices, even", 20, MUTED)
    label(750, 559, "continuous scales cover 0 of 14.", 20, MUTED)
    rect(35, 593, 1370, 1, INK)
    label(
        35,
        631,
        "Each bar counts designs with at least one valid witness. Each image list contains the original plan and three alternatives.",
        21,
        MUTED,
    )
    label(
        35,
        665,
        "Both panels use the reference for selection. The subsets overlap and the tests precede coordinate projection.",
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
