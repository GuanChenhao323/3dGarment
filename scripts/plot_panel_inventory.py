"""Compare reference coverage with fixed-plan prediction, using public counts only."""

from html import escape

from plot_contour_audit import BLUE, INK, ROOT, RUST, SLATE, TEAL, read


def figure():
    capacities = {
        r["level"]: r for r in read("inventory_capacity") if r["subset"] == "novel"
    }
    scores = {(r["subset"], r["source"], r["method"]): r for r in read("cycle_scores")}

    def get(a, k="oriented", s="base"):
        return int(scores["novel", s, a][k])

    left = [
        ("Local orders in training", int(capacities["sewn_order"]["two"]), SLATE),
        ("Correct order in menu", get("original", s="any"), SLATE),
        ("Order chosen by Typed", get("original"), TEAL),
        ("Order chosen by inventory", get("original", s="anonymous"), BLUE),
        ("Full program in menu¹", get("original", "full", "any"), RUST),
    ]
    right = [
        ("Original", "original"),
        ("Graph", "graph"),
        ("Local only", "local"),
        ("No image", "dark"),
        ("Shifted image", "shift"),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="360" viewBox="0 0 1000 360" role="img" aria-labelledby="title">',
        '<title id="title">Local order coverage, generated orders and complete commands</title>',
        '<rect width="1000" height="360" fill="white"/>',
        '<g font-family="Arial, sans-serif">',
    ]

    def label(x, y, s, size=15, col=INK, w=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" fill="{col}" font-size="{size}" font-weight="{w}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def bar(x, y, w, c, h=12):
        if w > 0:
            svg.append(
                f'<rect x="{x}" y="{y}" width="{w:.2f}" height="{h}" rx="2" fill="{c}"/>'
            )

    bar(500, 16, 1, "#D1DEE4", 326)
    label(20, 32, "A   Unseen panel graphs", 21, INK, 700)
    label(20, 60, "Designs out of 42   /   3,944 candidate plans", 15, SLATE)
    label(527, 32, "B   Commands on identical plans", 21, INK, 700)
    label(527, 60, "Designs out of 500   /   296 with correct sewing order", 15, SLATE)
    label(527, 91, "Reader", 14, SLATE)
    label(693, 91, "Through donor", 14, TEAL, 700)
    label(855, 91, "Through 3 mm", 14, BLUE, 700)
    label(20, 91, "Condition", 14, SLATE)
    label(463, 91, "Count", 14, SLATE, 400, "end")
    for i, (a, n, c) in enumerate(left):
        y = 122 + 37 * i
        label(20, y, a)
        bar(232, y - 11, 196, "#EAF0F3")
        bar(232, y - 11, 196 * n / 42, c)
        label(463, y, n, 16, c, 700, "end")
        name, key = right[i]
        label(527, y, name, 15, INK, 700 if i < 2 else 400)
        for k, x, color in [("donor", 693, TEAL), ("full", 855, BLUE)]:
            v = int(scores["all", "base", key][k])
            bar(x, y - 11, 79, "#EAF0F3")
            bar(x, y - 11, v * 79 / 296, color)
            label(x + 118, y, v, 16, color, 700, "end")
    label(20, 309, "Training coverage allows up to two source designs.", 14, SLATE)
    label(20, 332, "¹ Best of all candidates with the original commands.", 14, SLATE)
    label(527, 309, "Bars span the 296 eligible plans. Counts require every", 14, SLATE)
    label(527, 332, "stitch to pass under one consistent panel alignment.", 14, SLATE)
    return "\n".join([*svg, "</g></svg>", ""])


if __name__ == "__main__":
    (ROOT / "paper/panel_inventory.svg").write_bytes(figure().encode())
