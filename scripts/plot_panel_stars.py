"""Panel delivery and the paired difference with training-mode instructions."""

from matplotlib.colors import LinearSegmentedColormap
from plot_structural_results import INK, LIGHT, ROOT, RUST, SLATE, TEAL, plt, rows


def figure():
    plt.rcParams.update(
        {
            "svg.hashsalt": "panel-stages",
            "svg.fonttype": "none",
            "font.family": "DejaVu Sans",
        }
    )
    cases = [
        r
        for r in rows("panelstar_scores")
        if r["reader"] == "original" and r["subset"] == "directed"
    ]
    effects = {
        (r["support"], r["metric"]): r
        for r in rows("panelstar_effects")
        if r["control"] == "mode" and r["subset"] == "directed"
    }
    tags = ["all", "unseen", "novel"]
    labels = ["All 500", "Unseen contour (111)", "Novel graph (42)"]
    stages = ["initial", "stable", "requests", "self_ok", "passed"]
    matrix = []
    for t in tags:
        records = [r for r in cases if r["support"] == t]
        assert len(records) == 3 and len({r["target"] for r in records}) == 1
        n = sum(int(r["target"]) for r in records)
        matrix.append([100 * sum(int(r[k]) for r in records) / n for k in stages])
    f = plt.figure(figsize=(12.8, 4.1))
    x = f.add_axes([0.164, 0.285, 0.391, 0.435])
    y = f.add_axes([0.636, 0.285, 0.319, 0.435])
    f.text(
        0.017,
        0.906,
        "A    How many panels pass each check?",
        weight="bold",
        color=INK,
        size=13,
    )
    f.text(
        0.597,
        0.906,
        "B    Predicted minus training mode",
        weight="bold",
        color=INK,
        size=13,
    )
    cmap = LinearSegmentedColormap.from_list("joint", ["#f1f7f6", TEAL])
    top = max(max(a) for a in matrix)
    x.imshow(matrix, cmap=cmap, aspect="auto", vmin=0, vmax=top)
    x.set_xticks(range(5), ["All joins", "Retained", "Requests", "Lengths", "Cutting"])
    x.set_yticks(range(3), labels)
    x.tick_params(length=0, labelsize=9.3, colors=INK, pad=6)
    for i, line in enumerate(matrix):
        for j, pct in enumerate(line):
            x.text(
                j,
                i,
                f"{pct:.1f}%",
                ha="center",
                va="center",
                fontsize=11,
                weight="bold",
                color="white" if pct > top * 0.69 else INK,
            )
    for j in range(4):
        x.axvline(j + 0.5, color="white", lw=2)
    for i in range(2):
        x.axhline(i + 0.5, color="white", lw=2)
    f.text(
        0.017,
        0.790,
        "Share of target panels with at least one ease or gather instruction",
        size=10,
        color=SLATE,
    )
    y.axvline(0, color=SLATE, lw=1, zorder=1)
    for i, t in enumerate(tags):
        for metric, color, shift, marker in [
            ("passed", TEAL, -0.13, "o"),
            ("geometry", RUST, 0.13, "s"),
        ]:
            r = effects[t, metric]
            avg, lo, hi = [
                int(r[k]) / 1e4 for k in ("delta_ppm", "group_lo", "group_hi")
            ]
            y.plot([lo, hi], [i + shift] * 2, lw=2, color=color)
            y.plot(avg, i + shift, marker=marker, ms=6, color=color)
    y.set_ylim(2.5, -0.5)
    y.set_yticks(range(3), ["All", "Unseen", "Novel"])
    y.tick_params(length=0, colors=SLATE, labelsize=9.3, pad=5)
    y.margins(x=0.09)
    y.grid(axis="x", color=LIGHT, lw=0.6)
    y.set_axisbelow(True)
    y.set_xlabel("Paired difference in percentage points", color=SLATE, size=9.4)
    for ax in (x, y):
        for spine in ax.spines.values():
            spine.set_visible(False)
    f.text(0.597, 0.790, "●   All checks", color=TEAL, size=10)
    f.text(0.730, 0.790, "■   Geometry and cutting only", color=RUST, size=10)
    f.text(
        0.017,
        0.095,
        "A pools panel counts over three fits. Each column also requires all preceding checks. Cohorts overlap.",
        color=SLATE,
        size=9.2,
    )
    f.text(
        0.017,
        0.042,
        "B weights designs equally after averaging the fits. Bars show 95% bootstrap intervals by structural group.",
        color=SLATE,
        size=9.2,
    )
    return f


if __name__ == "__main__":
    f = figure()
    path = ROOT / "paper/panel_stars.svg"
    f.savefig(path, metadata={"Date": None})
    path.write_bytes(
        (
            "\n".join(s.rstrip() for s in path.read_text("utf8").splitlines()) + "\n"
        ).encode()
    )
    plt.close(f)
