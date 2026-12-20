"""Compare structural diversity to paired order recovery under a fixed list budget."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    rows = {(r["support"], r["method"]): r for r in read("optratio_counts")}
    pairs = {
        (r["support"], r["metric"]): r
        for r in read("optratio_pairs")
        if r["control"] == "sum"
    }
    data = [
        ("all", "All", 500),
        ("unseen", "Unseen contours", 111),
        ("novel", "New graphs", 42),
    ]
    methods = [("sum", "Sum"), ("base", "Base"), ("new", "New")]
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="590" viewBox="0 0 1110 590" role="img" aria-labelledby="title desc">',
        '<title id="title">Alternative choices and attainable sewing orders</title>',
        '<desc id="desc">For each set of images, bars show additional panel and link choices per design. Counts show the best outcome with reference access, before drawing. Gains and losses compare New to Sum.</desc>',
        '<rect width="1110" height="590" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def box(x, y, w, h, c):
        out.append(
            f'<rect x="{x:.3f}" y="{y}" width="{w:.3f}" height="{h}" fill="{c}"/>'
        )

    def t(x, y, s, size=16, color=INK, bold=False, end=False):
        anchor = "end" if end else "start"
        out.append(
            f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    t(22, 34, "Up to four proposals per image", 26, INK, True)
    t(
        22,
        60,
        "Additional local choices are measured against the first proposal. Order recovery uses the reference.",
        17,
        SLATE,
    )
    box(22, 76, 1066, 1, "#CCD9E1")
    t(22, 109, "Design set", 17, INK, True)
    t(192, 109, "Rule", 17, INK, True)
    t(274, 109, "Mean new choices", 17, INK, True)
    box(274, 124, 13, 13, TEAL)
    t(294, 136, "Panel masks", 15, SLATE)
    box(410, 124, 13, 13, BLUE)
    t(430, 136, "Link bundles", 15, SLATE)
    t(715, 109, "Ordered", 17, INK, True, True)
    t(715, 136, "Whole plan", 15, SLATE, False, True)
    t(832, 109, "Ordered", 17, INK, True, True)
    t(832, 136, "Recombined", 15, SLATE, False, True)
    t(867, 109, "New versus Sum", 17, INK, True)
    t(867, 136, "Paired gains and losses", 15, SLATE)
    scale = 288 / max(int(r["new_options"]) / int(r["n"]) for r in rows.values())
    for i, (tag, label, n) in enumerate(data):
        y = 174 + i * 123
        box(22, y - 24, 1066, 1, "#CCD9E1")
        t(22, y, label, 17, INK, True)
        t(22, y + 28, f"{n} images", 16, SLATE)
        for j, (name, title) in enumerate(methods):
            r = rows[tag, name]
            a, b = (int(r[k]) / n for k in ("new_panels", "new_options"))
            if (
                int(r["n"]) != n
                or not 0 <= a <= b
                or int(r["pooled"]) < int(r["oriented"])
            ):
                raise ValueError("Denominator or nesting")
            z = y + j * 34
            t(192, z, title, 16, INK, name == "new")
            box(274, z - 13, a * scale, 15, TEAL)
            box(274 + a * scale, z - 13, (b - a) * scale, 15, BLUE)
            t(283 + b * scale, z, f"{b:.1f}", 15, SLATE)
            t(715, z, r["oriented"], 17, INK, name == "new", True)
            t(832, z, r["pooled"], 17, INK, name == "new", True)
        for j, (k, caption) in enumerate(
            (("oriented", "Whole"), ("pooled", "Recombined"))
        ):
            p = pairs[tag, k]
            gain, loss = int(p["gain"]), int(p["loss"])
            if int(rows[tag, "new"][k]) - int(rows[tag, "sum"][k]) != gain - loss:
                raise ValueError("Wrong paired changes")
            t(867, y + 12 + 36 * j, caption, 15, SLATE)
            t(1028, y + 12 + 36 * j, f"+{gain}", 17, TEAL, True, True)
            t(1082, y + 12 + 36 * j, f"−{loss}", 17, RUST, True, True)
    box(22, 519, 1066, 1, "#CCD9E1")
    t(
        22,
        547,
        "Sum ranks by total cost. Base divides the excess cost by changes from the first plan. New counts choices absent",
        16,
        SLATE,
    )
    t(
        22,
        570,
        "from all earlier plans. Sets overlap. These upper bounds do not require successful drawing or sewing.",
        16,
        SLATE,
    )
    return "\n".join(out + ["</g></svg>"]) + "\n"


if __name__ == "__main__":
    (ROOT / "paper/option_ratio.svg").write_bytes(figure().encode("utf8"))
