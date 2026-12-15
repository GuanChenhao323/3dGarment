"""Show anonymous graph coverage with and without a reference at selection time."""

from matplotlib.patches import Rectangle
from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    data = {(r["support"], r["method"]): r for r in rows("bundles_graph_search_scores")}
    plt.rcParams.update(
        {
            "svg.hashsalt": "bundle-graph-search",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
        }
    )
    fig = plt.figure(figsize=(11, 5.95), facecolor="white")

    def text(x, y, label, **kw):
        fig.text(x, y, label, va="center", **kw)

    def bar(x, y, w, h, c):
        fig.add_artist(
            Rectangle((x, y), w, h, transform=fig.transFigure, color=c, linewidth=0)
        )

    text(
        0.035,
        0.938,
        "Can the image select the correct sewing graph?",
        weight="bold",
        size=17,
    )
    text(
        0.035,
        0.871,
        "Number of designs recovered    /    Frozen proposal model    /    Up to four plans per image",
        color=SLATE,
    )
    for x, label, tag in [
        (0.308, "Development", "all"),
        (0.664, "New panel graphs", "new_graph"),
    ]:
        n = int(data[tag, "joint"]["n"])
        text(x, 0.775, f"{label}  ·  {n}", weight="bold", size=12)
        for offset, key, k in [
            (0, "Connections", "incidence"),
            (0.173, "Exact order", "exact"),
        ]:
            left = x + offset
            text(left, 0.715, key, color=SLATE)
            for j, (method, label) in enumerate(
                [
                    ("joint", "First proposal"),
                    ("graphs_mass", "Local mass"),
                    ("graphs_geometry_contrast", "Geometry contrast"),
                    ("graphs_program_contrast", "Program contrast"),
                    ("ordinary_top4", "Ordinary pool"),
                    ("graphs_top4", "Diverse pool"),
                ]
            ):
                y = 0.642 - 0.076 * j - (0.062 if j >= 4 else 0.0)
                c = RUST if j >= 4 else TEAL if j else INK
                if x == 0.308 and offset == 0:
                    text(0.035, y, label, color=c, weight="bold")
                v = int(data[tag, method][k])
                bar(left, y - 0.014, 0.115, 0.028, LIGHT)
                if v:
                    bar(left, y - 0.014, 0.115 * v / n, 0.028, c)
                text(left + 0.154, y, str(v), ha="right", weight="bold", color=c)
    bar(0.035, 0.343, 0.93, 0.002, LIGHT)
    text(
        0.035,
        0.11,
        "The last two rows use the reference to accept any correct candidate in each pool.",
        color=RUST,
    )
    text(
        0.035,
        0.057,
        "The three image selectors above them each choose one plan from the diverse pool.",
        color=SLATE,
    )
    return fig


if __name__ == "__main__":
    f = figure()
    dest = ROOT / "paper/bundle_graph_search.svg"
    f.savefig(dest, metadata={"Date": None})
    data = dest.read_text(encoding="utf8")
    dest.write_bytes(
        ("\n".join(x.rstrip() for x in data.splitlines()) + "\n").encode("utf8")
    )
    plt.close(f)
