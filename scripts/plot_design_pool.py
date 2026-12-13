"""Summarize the frozen design pooling experiment from aggregate CSVs only."""

import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
LABELS = {
    "paired": "Coordinates only",
    "direct": "Direct residual",
    "seam": "Bounded, seam mean",
    "design": "Bounded, design mean",
    "worst": "Bounded, worst seam",
    "scaled": "Worst seam, 0.1× weight",
}


def rows(folder, study):
    with (folder / f"design_pool_{study}.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def selection(items, tag, n):
    chosen = [
        r for r in items if r["support"] == tag and r.get("subset", "all") == "all"
    ]
    if (
        len(chosen) != len(LABELS)
        or any(int(r["n"]) != n or int(r.get("cases", n)) != n for r in chosen)
        or {r["method"] for r in chosen} != set(LABELS)
    ):
        raise ValueError("Missing coordinate arm or wrong group")
    return {r["method"]: r for r in chosen}


def results(folder):
    blind = selection(rows(folder, "500") + rows(folder, "scale_500"), "total", 500)
    supplied = selection(rows(folder, "given_111"), "unseen", 111)
    table = {}
    for m in LABELS:
        r = blind[m]
        d = supplied[m]
        value = (
            int(r["t2"]),
            int(r["verified"]),
            int(r["iou_ppm"]) / 1e6,
            int(d["feasible"]),
        )
        if not (
            0 <= value[1] <= value[0] <= int(r["valid"]) <= 500
            and 0 <= value[2] <= 1
            and 0 <= value[3] <= int(d["valid"]) <= 111
        ):
            raise ValueError("Invalid metric range")
        table[m] = value
    return table


def figure(data, plt):
    import math

    ink = "#203646"
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 4.4), sharey=True)
    fig.subplots_adjust(left=0.20, right=0.978, top=0.71, bottom=0.20, wspace=0.20)
    headers = ("T2 passes", "Verified designs", "Panel IoU", "Feasible designs")
    fig.text(
        0.020,
        0.925,
        "Coordinate training and seam feasibility",
        fontsize=15,
        color=ink,
        weight="bold",
    )
    fig.text(
        0.20,
        0.816,
        "A    Image only    /    500 designs",
        color="#076766",
        weight="bold",
        fontsize=10.5,
    )
    fig.text(
        0.784,
        0.816,
        "B    Given actions    /    111",
        color="#844627",
        weight="bold",
        fontsize=10.5,
    )
    fig.text(
        0.02,
        0.045,
        "A   All designs count, including rejected paths.     B   Reference feasibility on unseen graphs with supplied actions and addresses.",
        fontsize=9,
        color=ink,
    )
    for j, (ax, title) in enumerate(zip(axes, headers, strict=True)):
        values = [v[j] for v in data.values()]
        lo, hi = min(values), max(values)
        step = 0.01 if j == 2 else 5
        while (hi - lo) / step > 4.5:
            step *= 2
        left = step * math.floor(lo / step)
        right = max(left + step * 2, step * math.ceil(hi / step))
        ticks = [left + i * step for i in range(round((right - left) / step) + 1)]
        ax.set_xticks(ticks, [f"{x:.2f}" if j == 2 else str(round(x)) for x in ticks])
        width = right - left
        ax.set_xlim(left - width * 0.09, right + width * (0.51 if j == 2 else 0.36))
        ax.set_ylim(-0.5, len(data) - 0.5)
        ax.set_yticks(range(len(data)), list(reversed(list(LABELS.values()))))
        ax.set_title(title, loc="left", color=ink, fontsize=10.5, weight="bold", pad=8)
        ax.tick_params(axis="x", length=0, pad=6, labelsize=8, colors="#566773")
        ax.tick_params(axis="y", length=0, pad=10, labelsize=10, colors=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dfe5e8", lw=0.8)
        for s in ax.spines.values():
            s.set_visible(False)
        for i, (m, row) in enumerate(data.items()):
            y = len(data) - i - 1
            if i % 2 == 1:
                ax.axhspan(y - 0.5, y + 0.5, facecolor="#f4f7f8", zorder=-2)
            x = row[j]
            c = "#076766" if j != 3 else "#98451f"
            ax.plot(x, y, "o", color=c, ms=6)
            label = f"{x:.4f}" if j == 2 else str(x)
            ax.annotate(
                label,
                (x, y),
                xytext=(7, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                weight="bold",
                color=c,
            )
    return fig


def main():
    with TemporaryDirectory(dir=Path.home()) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.rcParams.update({"svg.hashsalt": "pool-1212", "svg.fonttype": "none"})
        fig = figure(results(ROOT / "reports"), plt)
        out = ROOT / "paper/design_pool.svg"
        fig.savefig(out, metadata={"Date": None})
        plt.close(fig)
        out.write_bytes(
            (
                "\n".join(
                    z.rstrip() for z in out.read_text(encoding="utf8").splitlines()
                )
                + "\n"
            ).encode("utf8")
        )


if __name__ == "__main__":
    main()
