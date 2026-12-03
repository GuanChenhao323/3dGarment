"""Plot design-level direct archival replay on validation and disjoint official test cuts."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def tally(path, n):
    aliases = {"released": "archived", "native_intact": "redraft", "excess": "received"}
    keys = ("archived", "redraft", "received", "equalized")
    groups = defaultdict(dict)
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            k = (r["method"], int(r["bits"]), aliases.get(r["view"], r["view"]))
            garment = (r.get("block", "official"), r["rank"])
            if garment in groups[k]:
                raise ValueError("Duplicate design within condition")
            groups[k][garment] = (int(r["joint"]), int(r["kept"]))

    def counts(method, bits):
        views = [groups[method, bits, v] for v in keys]
        if len(views[0]) != n or any(set(v) != set(views[0]) for v in views):
            raise ValueError("Incomplete paired design roster")
        passes = [{g for g, (joint, kept) in view.items() if joint} for view in views]
        return [len(s) for s in passes] + [len(set.intersection(*passes))]

    return counts


def plot(dev, test, out):
    dev, test = tally(dev, 43), tally(test, 24)
    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(7.15, 2.75),
        layout="constrained",
        gridspec_kw={"width_ratios": [0.95, 1.35]},
    )
    for fn, n, color, mark, name in [
        (dev, 43, "#20696e", "o", "Validation (43)"),
        (test, 24, "#ad511e", "s", "Official test (24)"),
    ]:
        y = np.array([fn("compatible_center", b)[-1] for b in range(5)])
        ax.plot(range(5), 100 * y / n, marker=mark, c=color, label=name, lw=1.6, ms=4)
        ax.plot(
            [5],
            [100 * fn("exact_archive", -1)[-1] / n],
            marker=mark,
            color=color,
            fillstyle="none",
            ms=5,
        )
    ax.set(
        title="All four receipts",
        ylabel="Designs passing both CAD tasks (%)",
        xlabel="Stored fullness bits",
        ylim=(-4, 105),
        xticks=range(6),
        xticklabels=["0", "1", "2", "3", "4", "Exact"],
    )
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    x = np.arange(5)
    for shift, tag, bits, color, label in [
        (-0.24, "keep", -1, "#b9c1bf", "Keep"),
        (0, "compatible_center", 3, "#20696e", "3 bits"),
        (0.24, "exact_archive", -1, "#ad511e", "Exact"),
    ]:
        y = test(tag, bits)
        bars = bx.bar(x + shift, y, 0.23, color=color, label=label)
        bx.bar_label(bars, fmt="%d", fontsize=6.3, padding=1)
    bx.set(
        title="Official test by incoming paper",
        ylabel="Designs (out of 24)",
        ylim=(0, 27),
        xticks=x,
        xticklabels=["Released", "Intact\nredraft", "Excess", "Equalized", "All four"],
    )
    bx.legend(fontsize=7, loc="upper center", ncols=3, frameon=False)
    for a in (ax, bx):
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=7.5)
        a.set_axisbelow(True)
        a.grid(axis="y", color="#e8ebe9", lw=0.6)
        a.title.set_fontsize(10)
        a.xaxis.label.set_fontsize(8)
        a.yaxis.label.set_fontsize(8)
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("dev", "test", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    plot(a.dev, a.test, a.out)
