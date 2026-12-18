"""Summarize paired changes and the edit survival counts without mixing denominators."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def one(name, **filters):
    (row,) = [r for r in read(name) if all(r[k] == v for k, v in filters.items())]
    return {k: int(v) for k, v in row.items() if v.isdigit()}


def figure():
    base = one("contact_graphs", support="all", arm="program", mode="host")
    mixed = one("contact_graphs", support="all", arm="program", mode="free")
    turnover = one("contact_turnover", baseline="host", metric="compatible", change="1")
    failure = one("contact_outcomes", baseline="host", metric="verified", change="-1")
    x = one("contact_limits", mode="free", support="gained_graph", origin="all")
    assert turnover["n"] == x["n"]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" aria-labelledby="title desc" width="1080" height="676" viewBox="0 0 1080 676">',
        '<title id="title">Local panel replacement on 500 development images</title>',
        '<desc id="desc">Matched gains and losses after editing. The incident graph improves, but geometric verification deteriorates. A retrospective gate limits the loss.</desc>',
        '<rect width="1080" height="676" fill="white"/><g font-family="Arial,sans-serif">',
    ]

    def label(x, y, t, size=16, c=INK, b=False, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-weight="{700 if b else 400}" font-size="{size}" fill="{c}">{escape(str(t))}</text>'
        )

    def rect(x, y, w, h, c):
        if w:
            svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(
        24,
        39,
        "Local replacements improve connections but lose verified drawings",
        26,
        INK,
        True,
    )
    label(
        24,
        72,
        f"Of 500 Program attempts, {mixed['changed']} used a replacement. The other drawings and rejections remain in the analysis.",
        17,
        SLATE,
    )
    rect(24, 96, 1032, 2, "#D2DEE8")
    label(
        24, 132, "A    Changes relative to the original Program output", 19, BLUE, True
    )
    label(24, 170, "Endpoint", 16, SLATE, True)
    label(364, 170, "Lost", 16, RUST, True, "end")
    label(440, 170, "Gained", 16, TEAL, True)
    label(902, 170, "Original", 16, SLATE, True, "middle")
    label(1010, 170, "Edited", 16, SLATE, True, "middle")
    metrics = [
        ("Incident graph", "compatible"),
        ("Complete match", "complete"),
        ("T2", "t2"),
        ("Verified", "verified"),
        ("Joint", "joint"),
    ]
    for i, (title, key) in enumerate(metrics):
        y = 205 + 41 * i
        source = "program" if not i else "mixed"
        v = one(
            "contact_pairs", source=source, method="free", baseline="host", metric=key
        )
        a, b = v["lower"], v["higher"]
        before = (
            base[key]
            if not i
            else one("contact_execution", support="all", mode="host", policy="emitted")[
                key
            ]
        )
        after = (
            mixed[key]
            if not i
            else one("contact_execution", support="all", mode="free", policy="emitted")[
                key
            ]
        )
        assert before + b - a == after
        label(24, y, title, 17)
        rect(402 - 8 * a, y - 14, 8 * a, 17, RUST)
        rect(402, y - 14, 8 * b, 17, TEAL)
        label(392 - 8 * a, y, a, 16, RUST, True, "end")
        label(412 + 8 * b, y, b, 16, TEAL, True)
        label(902, y, before, 18, SLATE, False, "middle")
        label(1010, y, after, 18, INK, True, "middle")
    rect(401, 181, 2, 201, "#ABBBC7")
    label(
        24,
        413,
        f"Among {turnover['n']} new graph matches, {turnover['complete']} matched every stitch and {turnover['verified']} verified. Of {failure['n']} verification losses, {failure['t2']} failed T2 despite a full match.",
        16,
        INK,
    )
    rect(24, 438, 1032, 2, "#D2DEE8")
    label(
        24,
        475,
        "B    After inspecting failures, when should the system take the edit?",
        19,
        BLUE,
        True,
    )
    for x0, t in zip(
        [24, 560, 700, 845, 995],
        ["Retrospective rule", "Edits", "T2", "Verified", "Joint"],
        strict=True,
    ):
        label(x0, 508, t, 16, SLATE, True, "start" if x0 == 24 else "middle")
    for i, (gate, title) in enumerate(
        [
            ("keep", "Keep the original"),
            ("count", "Only if the stitch count changes"),
            ("graph", "Only if the incident graph changes"),
        ]
    ):
        d = one(
            "replacement_gates", support="all", mode="free", gate=gate, policy="emitted"
        )
        y = 540 + i * 32
        label(24, y, title, 17)
        for x0, k in zip(
            [560, 700, 845, 995], ("edits", "t2", "verified", "joint"), strict=True
        ):
            label(x0, y, d[k], 17, INK, False, "middle")
    label(
        24,
        650,
        "The two filters select different edits but agree on every T2, verification and Joint outcome on this development set.",
        16,
        SLATE,
    )
    return "\n".join([*svg, "</g></svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/contact_swap.svg").write_bytes(figure().encode())
